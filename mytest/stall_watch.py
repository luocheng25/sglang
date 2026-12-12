"""Catch scheduler stalls of a running sglang server and record what every scheduler process is doing.

A stall: no new "Prefill batch" / "Decode batch" line in the server log for --stall seconds after one (requests in
flight). Each scheduler process then gets a py-spy dump (Python stack; with --native also the native frames), and
the GPUs' use is recorded; again every --every seconds while the stall lasts (at most --max-dumps per stall).
The end of a workload looks the same (the last batch line, then silence): those dumps show the scheduler idle in its
event loop and are labelled "idle?" in the index.
Usage: python3 mytest/stall_watch.py --log mytest/logs/server.log [--root PID] [--port 30001] [--stall 3] [--out DIR]
       python3 mytest/stall_watch.py --continuous 120 --every 1.5 [--root PID] [--out DIR]   (snapshots on a timer)
Index of the dumps: <out>/index.txt (one line per stall: start time, last batch line, dump files).
"""

import argparse
import json
import os
import re
import subprocess
import time
import urllib.request

BATCH = re.compile(r"(Prefill|Decode) batch")
PYSPY = "/opt/venv/bin/py-spy"
IDLE = re.compile(r"recv_requests|on_idle")
SCHEDULER_COMM = "sglang::scheduler"[:15]  # /proc/<pid>/comm keeps 15 characters


def in_flight(port):
    """Running + waiting requests from the server's /v1/loads; None when it does not answer within 2 s."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/loads", timeout=2) as r:
            loads = json.load(r)["loads"]
        return sum(x["num_running_reqs"] + x["num_waiting_reqs"] for x in loads)
    except Exception:
        return None


def descendants(root):
    kids = {}
    for p in os.listdir("/proc"):
        if not p.isdigit():
            continue
        try:
            ppid = int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
        except OSError:
            continue
        kids.setdefault(ppid, []).append(int(p))
    out, todo = [], [root]
    while todo:
        p = todo.pop()
        out.append(p)
        todo.extend(kids.get(p, []))
    return out


def schedulers(root):
    pids = descendants(root) if root else [int(p) for p in os.listdir("/proc") if p.isdigit()]
    out = []
    for p in pids:
        try:
            if open(f"/proc/{p}/comm").read().startswith(SCHEDULER_COMM):
                out.append(p)
        except OSError:
            pass
    return sorted(out)


def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"timeout after {timeout} s: {' '.join(cmd)}\n"


def dump(out, tag, pids, native):
    files = []
    gpu = run(["rocm-smi", "--showuse"], timeout=30)
    for p in pids:
        text = run([PYSPY, "dump", "--pid", str(p)] + (["--native"] if native else []))
        f = os.path.join(out, f"{tag}_{p}.txt")
        with open(f, "w") as fh:
            fh.write(text)
        files.append((f, text))
    with open(os.path.join(out, f"{tag}_gpu.txt"), "w") as fh:
        fh.write(gpu)
    return files


def continuous(args):
    """Dump every scheduler every --every seconds for --continuous seconds (a stall before any batch line, e.g. while
    the first requests of a workload wait to be scheduled, never trips the log-gap trigger)."""
    index = open(os.path.join(args.out, "index.txt"), "a", buffering=1)
    end, n = time.time() + args.continuous, 0
    while time.time() < end:
        t0 = time.time()
        tag = f"c{n:04d}_{time.strftime('%H%M%S')}"
        files = dump(args.out, tag, schedulers(args.root), args.native)
        tops = []
        for f, text in files:
            main_thread = text.split("Thread ", 2)[1] if "Thread " in text else text
            frames = [x.strip() for x in main_thread.splitlines()[1:3]]
            tops.append(f"{os.path.basename(f)}: {' <- '.join(frames)}")
        index.write(f"{tag} ({time.time() - t0:.1f} s)\n" + "".join(f"   {x}\n" for x in tops))
        n += 1
        time.sleep(max(0.0, args.every - (time.time() - t0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--log", default="", help="the server log (log-gap trigger)")
    ap.add_argument("--root", type=int, default=0, help="the server's launch PID (default: every scheduler)")
    ap.add_argument("--port", type=int, default=0, help="the server's port: skip gaps with no request in flight")
    ap.add_argument("--stall", type=float, default=3.0)
    ap.add_argument("--every", type=float, default=4.0)
    ap.add_argument("--max-dumps", type=int, default=3)
    ap.add_argument("--continuous", type=float, default=0, help="instead: dump every --every s for this many s")
    ap.add_argument("--native", action="store_true")
    ap.add_argument("--out", default="stalls")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.continuous:
        continuous(args)
        return
    index = open(os.path.join(args.out, "index.txt"), "a", buffering=1)
    fh = open(args.log, errors="replace")
    fh.seek(0, os.SEEK_END)
    last_t, last_line, dumps, stall_no = None, "", 0, 0
    while True:
        line = fh.readline()
        if line:
            if BATCH.search(line):
                if dumps:
                    index.write(f"   ended after {time.time() - last_t:.1f} s; next: {line.strip()[:160]}\n")
                last_t, last_line, dumps = time.time(), line.strip(), 0
            continue
        time.sleep(0.2)
        if last_t is None or dumps >= args.max_dumps:
            continue
        gap = time.time() - last_t
        if gap < args.stall + dumps * args.every:
            continue
        load = in_flight(args.port) if args.port else -1
        if load == 0:
            if dumps:
                index.write("   ended: no request in flight\n")
            last_t, dumps = None, 0  # the workload ended: wait for the next batch line
            continue
        if dumps == 0:
            stall_no += 1
            index.write(
                f"stall {stall_no} at {time.strftime('%T')} (gap {gap:.1f} s, in flight {load}) after: {last_line[:200]}\n"
            )
        tag = f"s{stall_no:03d}_d{dumps}_{time.strftime('%H%M%S')}"
        files = dump(args.out, tag, schedulers(args.root), args.native)
        idle = all(IDLE.search(t.split("Thread ", 2)[1] if "Thread " in t else t) for _, t in files) if files else False
        index.write(f"   dump {dumps} at gap {gap:.1f} s{' (idle?)' if idle else ''}: {tag}_*.txt ({len(files)} pids)\n")
        dumps += 1


if __name__ == "__main__":
    main()
