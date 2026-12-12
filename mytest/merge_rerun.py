"""Replace cases of a results file with their re-runs on a warmed server (first-shape JIT compiles inflated them).

Usage: python3 mytest/merge_rerun.py <results.jsonl> <rerun.jsonl>
The original file is kept as <results>.orig.jsonl (first time only); replaced tags are printed.
"""
import json
import os
import shutil
import sys

main, rerun = sys.argv[1], sys.argv[2]
orig = main[: -len(".jsonl")] + ".orig.jsonl"
if not os.path.exists(orig):
    shutil.copyfile(main, orig)
new = {json.loads(line)["tag"]: line for line in open(rerun)}
lines = []
for line in open(main):
    tag = json.loads(line)["tag"]
    if tag in new:
        print("replaced:", tag)
        line = new.pop(tag)
    lines.append(line if line.endswith("\n") else line + "\n")
assert not new, f"re-run tags missing from {main}: {list(new)}"
with open(main, "w") as f:
    f.writelines(lines)
