# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""MegaMoE on gfx942 for DeepSeek-V4.1 behind the ``megamoe`` a2a backend.

``SGLANG_GFX942_MEGA_MOE`` (with ``--moe-a2a-backend megamoe`` and ``SGLANG_AMD_USE_FLYDSL_MEGA_MOE=1``):

* ``tp``: aiter ``MegaMoeTPGfx942`` (``comm_mode="ag_rs"``): every rank holds every expert and 1/W of the
  intermediate dim (``--ep-size 1``, kept by ``_a2a_ep_size``); the shared expert runs inside the layer as the last
  routing column (id E, weight 1). Every rank passes the same number of rows, padding rows routed to -1.
* ``ep``: aiter ``MegaMoEGfx942``: every rank holds E/W experts at the full intermediate dim (``--ep-size`` = TP);
  the (replicated) shared expert runs beside it on the rank's rows. One instance serves every layer
  (``bind_weights``).

The MoE input is this rank's own rows under prefill context parallelism (each CP rank an equal, padded interleave
shard) and under DP attention; with attention TP 1 and no DP (decode and non-CP extends under prefill CP) every
rank holds all rows: each rank runs its contiguous share and the outputs are all-gathered back. With
``SGLANG_GFX942_MEGA_TP_DECODE_AR`` (tp) those replicated rows instead go whole into a second instance of the layer
in ``comm_mode="ar"`` (every rank the same rows, every rank the whole output), which reads the ag_rs instance's
converted weights. ``SGLANG_GFX942_MEGA_TP_W2H_ONLY`` builds both instances ``w2h_only`` (w2 only in the H-split
layout: ~0.6 GB less per layer per rank, some tiers slower).

FlyDSL traces each kernel specialization on its first use in a process; the TP layer has a few per batch-size tier
and, on its H-splits (_PER_SIZE_ROWS), one per batch size. Those ag_rs batches are therefore padded to eight buckets
an octave (_bucket_rows), and ``SGLANG_GFX942_MEGA_TP_WARMUP`` runs the first layer's ``prepare()`` over every tier
and bucket at load time, the ar batches CUDA graph capture moves to the stream tier included
(``SGLANG_GFX942_MEGA_EP_WARMUP`` the EP layer over the same batch sizes). ``SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=0``
turns the stream tier's H-split off.
Both layers take their routing from the split-K router of the base MoE path and one Triton launch (_build_routes).

The kernels come from two other aiter trees, ``$SGLANG_MEGA_TP_AITER_SRC`` and ``$SGLANG_MEGA_EP_AITER_SRC``, whose
``aiter/ops/flydsl`` packages are imported next to the installed aiter as ``_sgl_mega_tp`` / ``_sgl_mega_ep``
(``aiter.ops.flydsl.`` in their sources renamed; modules byte-identical to the installed ones shared). Both need
FlyDSL 0.5.3.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import logging
import os
import re
import sys
import weakref
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

logger = logging.getLogger(__name__)

MODES = ("", "tp", "ep")
TP_PACKAGE, EP_PACKAGE = "_sgl_mega_tp", "_sgl_mega_ep"
# Modules each tree contributes even where the installed aiter has a byte-identical file.
_TP_OWN = re.compile(r"mega_moe_tp(_gfx942)?|kernels\.mega_moe_tp(_gfx942)?(\.[\w.]+)?")
_EP_OWN = re.compile(r"kernels\.mega_moe_gfx942(\.[\w.]+)?")
# Rows per rank of one forward (TP: max_local_tokens, EP: max_tok_per_rank) when the env leaves it 0.
_DEFAULT_LOCAL_TOKENS = 8192
# The ar instance's max_local_tokens (replicated rows / world): decode batches up to 4x this take it.
_AR_LOCAL_TOKENS = 256
# Rows per rank of the ag_rs batches whose kernels specialize per batch size (each new size a FlyDSL trace of
# ~0.1-0.3 s on its first use; mytest/megatp_compile_sweep.py on aiter M25): the stream tier's H-split (TUNE
# dp_stream_hsplit, M_r 256-864; a w2h_only layer's whole stream tier, 5-1120) and the prefill H-split (dp_hsplit from
# M_r 1409; a w2h_only layer's from 1121), by how the layer is built. _bucket_rows pads them within their range.
_PER_SIZE_ROWS = {
    "stream_hsplit": ((256, 864), (1409, None)),
    "no_stream_hsplit": ((1409, None),),
    "w2h_only": ((5, 1120), (1121, None)),
}

_LOADED: dict = {}
_EP_STATE: dict = {}
_TP_AR_LOGGED = False
_TP_WARMED = False
_TP_TUNED = False
_PER_SIZE: tuple = ()  # the built TP layer's _PER_SIZE_ROWS entry


def mode() -> str:
    value = envs.SGLANG_GFX942_MEGA_MOE.get().lower()
    if value not in MODES:
        raise ValueError(f"SGLANG_GFX942_MEGA_MOE={value!r}: expected one of {MODES}")
    return value


def enabled() -> bool:
    return mode() != ""


class _TreeLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Imports ``<package>.<name>`` from another aiter tree's ``aiter/ops/flydsl`` (``src``): its modules with
    ``aiter.ops.flydsl.`` renamed to ``<package>.``, except those byte-identical to the installed tree's (``tree``)
    and not ``own``, which are aliases of the installed modules (sharing their state). The package itself is empty:
    the tree's ``aiter/ops/flydsl/__init__.py`` (MoE registration) does not run. ``stubs``: modules (relative names)
    replaced by placeholders whose names raise when called, for paths the layer never takes (gfx950 only) whose
    imports reach outside ``aiter/ops/flydsl``."""

    def __init__(
        self, package: str, src: Path, tree: Path, own: re.Pattern, stubs=None, extra=()
    ):
        self.package, self.src, self.tree, self.own = package, src, tree, own
        self.stubs = dict(stubs or {})
        # Modules outside aiter/ops/flydsl the tree needs newer than the installed aiter's: served from the tree as
        # <package>._ext_<dotted name> (absolute imports of them renamed in every module this loader runs).
        self.extra = {
            "_ext_" + name.replace(".", "_"): (
                name,
                src.parents[2].joinpath(*name.split(".")).with_suffix(".py"),
            )
            for name in extra
        }
        self.aliases: dict = {}
        self.specs: dict = {}

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.package and not fullname.startswith(self.package + "."):
            return None
        rel = fullname[len(self.package) + 1 :]
        if rel in self.stubs:
            return importlib.util.spec_from_loader(fullname, self)
        if rel in self.extra:
            return importlib.util.spec_from_file_location(
                fullname, self.extra[rel][1], loader=self
            )
        base = self.src.joinpath(*rel.split(".")) if rel else self.src
        make = importlib.util.spec_from_file_location
        if (base / "__init__.py").is_file():
            return make(
                fullname,
                base / "__init__.py",
                loader=self,
                submodule_search_locations=[str(base)],
            )
        file = base.with_suffix(".py")
        if not file.is_file():
            return None
        mine = self.tree.joinpath(*rel.split(".")).with_suffix(".py")
        if (
            mine.is_file()
            and mine.read_bytes() == file.read_bytes()
            and not self.own.fullmatch(rel)
        ):
            self.aliases[fullname] = "aiter.ops.flydsl." + rel
        return make(fullname, file, loader=self)

    def create_module(self, spec):
        if spec.name not in self.aliases:
            return None
        module = importlib.import_module(self.aliases[spec.name])
        self.specs[spec.name] = module.__spec__
        return module

    def exec_module(self, module):
        name = module.__spec__.name
        rel = name[len(self.package) + 1 :]
        if rel in self.stubs:
            for attr in self.stubs[rel]:
                setattr(module, attr, _unavailable(f"{name}.{attr}"))
        elif name in self.aliases:
            module.__spec__ = self.specs[name]
        elif name != self.package:
            file = module.__spec__.origin
            text = Path(file).read_text(encoding="utf-8")
            for rel_name, (dotted, _) in self.extra.items():
                text = re.sub(
                    rf"\b{re.escape(dotted)}\b", f"{self.package}.{rel_name}", text
                )
            source = re.sub(r"\baiter\.ops\.flydsl\.", self.package + ".", text)
            # dont_inherit: this file's `from __future__ import annotations` must not turn the tree's annotations
            # (FlyDSL struct fields) into strings.
            code = compile(source, file, "exec", dont_inherit=True)
            exec(code, module.__dict__)  # noqa: S102 (that tree's file)


def _unavailable(name: str):
    def fail(*args, **kwargs):
        raise RuntimeError(
            f"{name}: not available in SGLang's gfx942 MegaMoE import (a gfx950-only path)"
        )

    return fail


def _import_from_tree(
    package: str, env: str, own: re.Pattern, module: str, stubs=None, extra=()
):
    if package not in _LOADED:
        src = os.environ.get(env, "")
        if not src or not (Path(src) / "aiter" / "ops" / "flydsl").is_dir():
            raise RuntimeError(
                f"SGLANG_GFX942_MEGA_MOE={mode()} needs {env} to point at an aiter tree with the kernels "
                f"(got {src!r})"
            )
        import aiter.ops.flydsl as installed

        loader = _TreeLoader(
            package,
            Path(src) / "aiter" / "ops" / "flydsl",
            Path(installed.__file__).parent,
            own,
            stubs,
            extra,
        )
        sys.meta_path.insert(0, loader)
        _LOADED[package] = loader
        logger.info("MegaMoE gfx942: %s imported from %s", package, src)
    return importlib.import_module(f"{package}.{module}")


def load_tp():
    """``MegaMoeTPGfx942`` / ``MegaMoeTPConfig`` of ``$SGLANG_MEGA_TP_AITER_SRC``."""
    _patch_custom_all_gatherv()
    # mega_moe_tp.py (gfx950, imported for MegaMoeTPConfig) takes its big-M engine from aiter.ops.communication.
    stubs = {"kernels.mega_moe_tp.bigm_compute": ("MegaMoeTPBigM", "_kcopy")}
    # gemm_kernels.py (the shared expert's FP8 GEMM) needs these newer than the installed aiter's.
    extra = ("aiter.utility.graph_alloc", "aiter.jit.utils.hip_runtime")
    return _import_from_tree(
        TP_PACKAGE,
        "SGLANG_MEGA_TP_AITER_SRC",
        _TP_OWN,
        "mega_moe_tp_gfx942",
        stubs,
        extra,
    )


def load_ep():
    """``MegaMoEGfx942`` of ``$SGLANG_MEGA_EP_AITER_SRC``."""
    return _import_from_tree(
        EP_PACKAGE,
        "SGLANG_MEGA_EP_AITER_SRC",
        _EP_OWN,
        "kernels.mega_moe_gfx942.mega_moe",
    )


def _patch_custom_all_gatherv() -> None:
    # The TP layer's fallback all-gather tries aiter's CustomAllreduce.custom_all_gatherv first and takes RCCL where
    # it returns None; older aiter trees (the installed one) have no such method.
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    if not hasattr(CustomAllreduce, "custom_all_gatherv"):
        CustomAllreduce.custom_all_gatherv = lambda self, tensors: None


def _tp_group():
    from sglang.srt.distributed import get_tp_group

    return get_tp_group()


def _max_local_tokens() -> int:
    return envs.SGLANG_GFX942_MEGA_MOE_MAX_LOCAL_TOKENS.get() or _DEFAULT_LOCAL_TOKENS


def bind_parent(moe: DeepseekV2MoE) -> None:
    """Let the experts' weight building reach the layer's shared expert (TP runs it inside the kernel)."""
    moe.experts._gfx942_mega_parent = weakref.ref(moe)


def _view(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return t if t.dtype == dtype else t.view(dtype)


def _scale_param(layer, name: str) -> torch.Tensor:
    scale = getattr(layer, name, None)
    if scale is None:
        scale = getattr(layer, name + "_inv", None)
    if scale is None:
        raise AttributeError(f"MegaMoE gfx942: expert weight scale {name} is missing")
    return scale.data


def _e8m0(scale: torch.Tensor) -> torch.Tensor:
    """E8M0 codes of a power-of-two scale tensor (E8M0 / uint8 as is, floats by their exponent)."""
    if scale.dtype in (torch.uint8, torch.float8_e8m0fnu):
        return _view(scale, torch.float8_e8m0fnu)
    mant, exp = torch.frexp(scale.float())
    if not bool(((mant == 0.5) | (scale == 0)).all()):
        raise ValueError(
            "MegaMoE gfx942: a shared-expert block scale is not a power of two"
        )
    codes = (exp.to(torch.int32) - 1 + 127).clamp(0, 254).to(torch.uint8)
    return codes.view(torch.float8_e8m0fnu)


def _release(*params) -> None:
    for p in params:
        if p is not None:
            p.data = p.data.new_empty((0,))


def _shared_slices(moe, rank: int, world: int):
    """This rank's 1/W of the replicated shared expert for the TP layer: FP8 ``shared_w1`` [2I/W, H] (gate rows, then
    up rows), ``shared_w2`` [H, I/W] and their 32x32 E8M0 block scales (the checkpoint's)."""
    mlp = moe.shared_experts
    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    w1, w2 = gate_up.weight.data, down.weight.data
    s1 = _scale_param(gate_up, "weight_scale")
    s2 = _scale_param(down, "weight_scale")
    if w1.dim() != 2 or w1.stride(1) != 1 or w2.stride(1) != 1:
        raise ValueError(
            "MegaMoE gfx942 tp: the shared expert must still be in the checkpoint's row-major FP8 layout "
            f"when the routed experts are built (gate_up {tuple(w1.shape)} strides {w1.stride()})"
        )
    n2, hidden = w1.shape
    inter = n2 // 2
    if inter % world or (inter // world) % 32:
        raise ValueError(
            f"MegaMoE gfx942 tp: shared intermediate {inter} does not split into 32-row blocks / {world}"
        )
    part, blk = inter // world, (inter // world) // 32
    rows = torch.cat(
        [
            w1[rank * part : (rank + 1) * part],
            w1[inter + rank * part : inter + (rank + 1) * part],
        ]
    )
    srows = torch.cat(
        [
            s1[rank * blk : (rank + 1) * blk],
            s1[inter // 32 + rank * blk : inter // 32 + (rank + 1) * blk],
        ]
    )
    cols = w2[:, rank * part : (rank + 1) * part]
    scols = s2[:, rank * blk : (rank + 1) * blk]
    return {
        "shared_w1": rows.contiguous(),
        "shared_w1_scale": _e8m0(srows.contiguous()),
        "shared_w2": cols.contiguous(),
        "shared_w2_scale": _e8m0(scols.contiguous()),
    }


def build_experts_weights(layer) -> None:
    """Convert one MoE layer's packed MXFP4 experts (``fp8.py`` hands them unshuffled) into the selected kernel's
    form and release the originals; collective in layer order on every rank."""
    if getattr(layer, "_mega_moe_weights_built", False):
        return
    if mode() == "tp":
        _build_tp(layer)
    else:
        _build_ep(layer)
    layer._mega_moe_weights_built = True


def _build_tp(layer) -> None:
    from aiter.ops.shuffle import shuffle_weight
    from aiter.utility.fp4_utils import e8m0_shuffle

    tp = load_tp()
    _tune_overrides(tp)
    parent = getattr(layer, "_gfx942_mega_parent", None)
    moe = parent() if parent is not None else None
    if moe is None or moe.shared_experts is None:
        raise RuntimeError(
            "MegaMoE gfx942 tp: the DeepSeek-V4.1 layer's shared expert is required"
        )
    group = _tp_group()
    rank, world = group.rank_in_group, group.world_size
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    experts, n13, half_h = w13.shape
    inter, hidden = n13 // 2, half_h * 2
    s13 = _view(_scale_param(layer, "w13_weight_scale"), torch.float8_e8m0fnu)
    s2 = _view(_scale_param(layer, "w2_weight_scale"), torch.float8_e8m0fnu)
    weights = {
        "w1": shuffle_weight(_view(w13, torch.uint8), layout=(16, 16)),
        "w1_scale": e8m0_shuffle(s13.reshape(experts * n13, -1)),
        "w2": shuffle_weight(_view(w2, torch.uint8), layout=(16, 16)),
        "w2_scale": e8m0_shuffle(s2.reshape(experts * hidden, -1)),
    }
    weights.update(_shared_slices(moe, rank, world))
    cfg = tp.MegaMoeTPConfig(
        rank=rank,
        world_size=world,
        model_dim=hidden,
        inter_dim=inter,
        experts=experts,
        topk=moe.top_k,
        swiglu_limit=float(getattr(moe.config, "swiglu_limit", 0.0) or 0.0) or None,
        comm_mode="ag_rs",
        max_local_tokens=_max_local_tokens(),
    )
    w2h_only = envs.SGLANG_GFX942_MEGA_TP_W2H_ONLY.get()
    layer._gfx942_mega_tp = tp.MegaMoeTPGfx942(
        cfg,
        **weights,
        group=group.device_group,
        cpu_group=group.cpu_group,
        device=w13.device,
        **({"w2h_only": True} if w2h_only else {}),
    )
    if envs.SGLANG_GFX942_MEGA_TP_DECODE_AR.get():
        layer._gfx942_mega_tp_ar = _build_tp_ar(
            tp, cfg, weights, layer._gfx942_mega_tp, group, w13.device, w2h_only
        )
    del weights
    _release(
        layer.w13_weight, layer.w2_weight, getattr(layer, "w13_weight_scale_inv", None)
    )
    _release(
        getattr(layer, "w13_weight_scale", None),
        getattr(layer, "w2_weight_scale", None),
    )
    _release(getattr(layer, "w2_weight_scale_inv", None))
    global _TP_WARMED, _PER_SIZE
    if w2h_only:
        _PER_SIZE = _PER_SIZE_ROWS["w2h_only"]
    elif getattr(layer._gfx942_mega_tp, "_stream_hsplits", lambda: False)():
        _PER_SIZE = _PER_SIZE_ROWS["stream_hsplit"]
    else:
        _PER_SIZE = _PER_SIZE_ROWS["no_stream_hsplit"]
    if not _TP_WARMED and envs.SGLANG_GFX942_MEGA_TP_WARMUP.get():
        _TP_WARMED = True
        _warmup_tp(layer)


def _tune_overrides(tp) -> None:
    """SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT=0: turn TUNE's dp_stream_hsplit off before any layer is built (trees
    without it are left alone)."""
    global _TP_TUNED
    if _TP_TUNED or envs.SGLANG_GFX942_MEGA_TP_STREAM_HSPLIT.get():
        return
    import dataclasses

    _TP_TUNED = True
    for key, tune in list(tp.TUNE.items()):
        if getattr(tune, "dp_stream_hsplit", False):
            tp.TUNE[key] = dataclasses.replace(tune, dp_stream_hsplit=False)
            logger.info(
                "MegaMoE gfx942 tp: TUNE%s dp_stream_hsplit off (stream-tier H-split)",
                key,
            )


def _bucket_rows(n: int, per_size=None) -> int:
    """Rows per rank of a TP batch of n: in a range of ``per_size`` (default the built layer's _PER_SIZE), the next of
    eight buckets an octave (padding < 12.5%; the padding rows route nowhere), at most the range's last row and
    max_local_tokens; else n."""
    for lo, hi in _PER_SIZE if per_size is None else per_size:
        if lo <= n and (hi is None or n <= hi):
            step = 1 << max(0, (n - 1).bit_length() - 4)
            cap = _max_local_tokens() if hi is None else min(hi, _max_local_tokens())
            return max(n, min(-(-n // step) * step, cap))
    return n


def _warmup_sizes(top: int, per_size=()) -> list:
    """Batch sizes up to top that reach every tier of a layer: all up to 32, then ~8% apart, 2^k and 2^k + 1; with
    ``per_size`` (the TP ag_rs layer's ranges) every bucket of those ranges, else (EP, the ar instance) every multiple of
    256 from 1024 in place of the larger ones."""
    sizes, m, k = set(range(1, 33)), 32.0, 32
    while m < top:
        m *= 1.08
        sizes.add(int(m))
    while k <= top:
        sizes.update((k, k + 1))
        k *= 2
    sizes = {s for s in sizes if s <= top}
    if not per_size:
        return sorted({s for s in sizes if s < 1024} | set(range(1024, top + 1, 256)))
    for lo, hi in per_size:
        sizes.update(range(lo, min(top, hi or top) + 1))
    return sorted({_bucket_rows(s, per_size) for s in sizes})


def _warmup_tp(layer) -> None:
    """Compile and run once every kernel of the first TP layer's batches at load time (collective, every rank in
    step): ``prepare()`` of the ag_rs instance over _warmup_sizes and of the ar one over its batches' rows per rank,
    which also runs the batches CUDA graph capture moves to another tier (aiter M19 / M25: ar M 10-16) on that tier,
    else they would trace inside the capture. FlyDSL 0.5.3 traces a kernel's Python body on its first use in a
    process, before any cache lookup: seconds per tier, which otherwise stall the first prefill that reaches a tier
    (~10 s on every rank of the instance). The compiled kernels are shared by every layer."""
    import time

    t0, n = time.perf_counter(), 0
    for inst in (layer._gfx942_mega_tp, getattr(layer, "_gfx942_mega_tp_ar", None)):
        if inst is None:
            continue
        cfg = inst.cfg
        if cfg.comm_mode == "ar":
            w = cfg.world_size
            sizes = _warmup_sizes(cfg.max_local_tokens * w)
            local = sorted({-(-m // w) for m in sizes})
            n += len({m for t in local for m in range((t - 1) * w + 1, t * w + 1)})
        else:
            local = _warmup_sizes(cfg.max_local_tokens, _PER_SIZE)
            n += len(local)
        inst.prepare(local)
    torch.cuda.empty_cache()
    logger.info(
        "MegaMoE gfx942 tp: warmed up %d batch sizes in %.1f s",
        n,
        time.perf_counter() - t0,
    )


def _build_tp_ar(tp, cfg, weights, dp_layer, group, device, w2h_only=False):
    """The layer again in comm_mode "ar" for replicated rows: every rank passes all rows and gets the whole output.
    It reads the ag_rs instance's converted weights (aiter M24's ``weights_from``: nothing converted or copied).
    Trees before it convert the routed weights the same in both modes (ar only appends the shared expert's tail to
    w2_scale), so the ar instance takes the ag_rs instance's tensors and the copy it converted is dropped."""
    import dataclasses
    import inspect

    ar_cfg = dataclasses.replace(cfg, comm_mode="ar", max_local_tokens=_AR_LOCAL_TOKENS)
    common = dict(group=group.device_group, cpu_group=group.cpu_group, device=device)
    if "weights_from" in inspect.signature(tp.MegaMoeTPGfx942).parameters:
        ar = tp.MegaMoeTPGfx942(
            ar_cfg,
            weights_from=dp_layer,
            **({"w2h_only": True} if w2h_only else {}),
            **common,
        )
    else:
        ar = _build_tp_ar_copy(tp, ar_cfg, weights, dp_layer, common)
    global _TP_AR_LOGGED
    if not _TP_AR_LOGGED:
        _TP_AR_LOGGED = True
        logger.info(
            "MegaMoE gfx942 tp: replicated rows (decode) up to %d go whole into a comm_mode ar instance",
            _AR_LOCAL_TOKENS * cfg.world_size,
        )
    return ar


def _build_tp_ar_copy(tp, ar_cfg, weights, dp_layer, common):
    import dataclasses

    ar = tp.MegaMoeTPGfx942(ar_cfg, **weights, **common)
    mine, theirs = ar._weights, dp_layer._weights
    shared = {}
    for name in ("w1", "w1_delta", "w1_scale", "w2", "w2_delta"):
        a, b = getattr(mine, name), getattr(theirs, name)
        same = (a is None and b is None) or (
            a is not None
            and b is not None
            and a.shape == b.shape
            and a.dtype == b.dtype
            and torch.equal(a, b)
        )
        if not same:
            raise RuntimeError(
                f"MegaMoE gfx942 tp: the ar layer's {name} differs from the ag_rs layer's"
            )
        shared[name] = b
    ar._weights = dataclasses.replace(mine, **shared)
    return ar


def _build_ep(layer) -> None:
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    from sglang.srt.layers.moe.mega_moe_flydsl import _ensure_mori_shmem

    ep = load_ep()
    w13, w2 = layer.w13_weight.data, layer.w2_weight.data
    local = w13.shape[0]
    s13 = _scale_param(layer, "w13_weight_scale")
    s2 = _scale_param(layer, "w2_weight_scale")
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    prepared = ep.MegaMoEGfx942.prepare_weights(
        shuffle_weight_a16w4(_view(w13, fp4), 16, False),
        shuffle_scale_a16w4(_view(s13, e8m0).reshape(-1, s13.shape[-1]), local, False),
        shuffle_weight_a16w4(_view(w2, fp4), 16, False),
        shuffle_scale_a16w4(_view(s2, e8m0).reshape(-1, s2.shape[-1]), local, False),
    )
    layer._gfx942_mega_ep_weights = tuple(t.contiguous() for t in prepared)
    _release(
        layer.w13_weight, layer.w2_weight, getattr(layer, "w13_weight_scale_inv", None)
    )
    _release(
        getattr(layer, "w13_weight_scale", None),
        getattr(layer, "w2_weight_scale", None),
    )
    _release(getattr(layer, "w2_weight_scale_inv", None))
    if "layer" not in _EP_STATE:
        # One instance for every layer, built (collective) on the first layer's weights.
        parallel = get_parallel()
        _ensure_mori_shmem()
        parent = getattr(layer, "_gfx942_mega_parent", None)
        moe = parent() if parent is not None else None
        config = moe.config if moe is not None else None
        small = envs.SGLANG_GFX942_MEGA_EP_SMALL_M.get()
        _EP_STATE["layer"] = ep.MegaMoEGfx942(
            rank=parallel.moe_ep_rank,
            world_size=parallel.moe_ep_size,
            model_dim=w13.shape[2] * 2,
            inter_dim=w13.shape[1] // 2,
            experts=local * parallel.moe_ep_size,
            topk=config.num_experts_per_tok if config is not None else 6,
            w1=layer._gfx942_mega_ep_weights[0],
            w1_scale=layer._gfx942_mega_ep_weights[1],
            w2=layer._gfx942_mega_ep_weights[2],
            w2_scale=layer._gfx942_mega_ep_weights[3],
            max_tok_per_rank=_max_local_tokens(),
            swiglu_limit=float(getattr(config, "swiglu_limit", 0.0) or 0.0)
            if config is not None
            else 0.0,
            small_m_mtprs=(small,) if small > 0 else (),
            x_quant=envs.SGLANG_GFX942_MEGA_EP_X_QUANT.get(),
        )
        logger.info(
            "MegaMoE gfx942 ep: EP%d instance, max_tok_per_rank=%d, small_M up to %d rows",
            parallel.moe_ep_size,
            _max_local_tokens(),
            small,
        )
        if envs.SGLANG_GFX942_MEGA_EP_WARMUP.get():
            topk = config.num_experts_per_tok if config is not None else 6
            _warmup_ep(layer, w13.shape[2] * 2, local * parallel.moe_ep_size, topk)


def _warmup_ep(layer, hidden: int, experts: int, topk: int) -> None:
    """Run the EP layer (on the first layer's weights) once per batch size of _warmup_sizes at load time, as
    _warmup_tp (collective, every rank in step): FlyDSL traces each kernel specialization on its first use."""
    import time

    t0 = time.perf_counter()
    inst = _EP_STATE["layer"]
    inst.bind_weights(*layer._gfx942_mega_ep_weights)
    dev = layer._gfx942_mega_ep_weights[0].device
    sizes = _warmup_sizes(_max_local_tokens())
    for m in sizes:
        x = torch.zeros((m, hidden), dtype=torch.bfloat16, device=dev)
        rows = torch.arange(m, dtype=torch.int32, device=dev).unsqueeze(1)
        cols = torch.arange(topk, dtype=torch.int32, device=dev).unsqueeze(0)
        ids = (rows * 7 + cols * 61) % experts
        weights = torch.full((m, topk), 1.0 / topk, dtype=torch.float32, device=dev)
        inst.forward(x, weights, ids, max_tokens=m)
    torch.cuda.synchronize(dev)
    torch.cuda.empty_cache()
    logger.info(
        "MegaMoE gfx942 ep: warmed up %d batch sizes in %.1f s",
        len(sizes),
        time.perf_counter() - t0,
    )


def should_use(moe: DeepseekV2MoE) -> bool:
    return getattr(moe.experts, "_mega_moe_weights_built", False)


def _rows_replicated(forward_batch: Optional[ForwardBatch]) -> bool:
    """Whether every rank of the TP group holds the same MoE rows (decode or a non-CP extend at attention TP 1)."""
    parallel = get_parallel()
    if parallel.tp_size == 1 or parallel.attn_dp_size > 1 or parallel.attn_tp_size > 1:
        return False
    if forward_batch is None:
        return True
    from sglang.srt.layers.cp.utils import is_cp_active

    return not is_cp_active(forward_batch)


def forward(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
) -> torch.Tensor:
    group = _tp_group()
    rank, world = group.rank_in_group, group.world_size
    total, hidden = hidden_states.shape
    split = _rows_replicated(forward_batch)
    ar = getattr(moe.experts, "_gfx942_mega_tp_ar", None)
    if split and ar is not None and 0 < total <= _AR_LOCAL_TOKENS * world:
        # Every rank passes the same rows and routing and gets the whole output, the same on every rank.
        route, wts = _tp_routes(moe, hidden_states, forward_batch, total, 0)
        return _run_tp(ar, hidden_states, route, wts, total)
    tp = mode() == "tp"
    if split:
        per = -(-total // world)
        per = _bucket_rows(per) if tp else per
        start = min(rank * per, total)
        x = hidden_states[start : min(start + per, total)]
    else:
        per, start, x = (_bucket_rows(total) if tp else total), 0, hidden_states
    if tp:
        route, wts = _tp_routes(moe, x, forward_batch, per, start)
        y = _run_tp(moe.experts._gfx942_mega_tp, x, route, wts, per)
    else:
        ids, weights = _ep_routes(moe, x, forward_batch, start)
        y = _forward_ep(moe, x, ids, weights, per)
    if not split:
        return y if per == total else y[:total]
    out = hidden_states.new_empty((world * per, hidden))
    group.all_gather_into_tensor(out, y)
    return out[:total]


@triton.jit(do_not_specialize=["n", "per", "start", "real_rows"])
def _routes_kernel(
    ids_ptr,
    w_ptr,
    real_ptr,
    route_ptr,
    wts_ptr,
    n,
    per,
    start,
    real_rows,
    scale,
    shared_id,
    ids_stride,
    w_stride,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_R: tl.constexpr,
    REAL: tl.constexpr,
    SHARED: tl.constexpr,
):
    # REAL 0: all n rows are tokens; 1: *real_ptr - start of them (the batch's non-padded count); 2: real_rows.
    # SHARED 1: a last column for the shared expert (TP), 0: the top-K only (EP).
    W = K + SHARED
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)[:, None]
    c = tl.arange(0, KP)[None, :]
    if REAL == 1:
        real = tl.minimum(tl.maximum(tl.load(real_ptr).to(tl.int64) - start, 0), n)
    elif REAL == 2:
        real = real_rows
    else:
        real = n
    in_row = r < n
    tok = r < real
    ids = tl.load(ids_ptr + r * ids_stride + c, mask=in_row & (c < K), other=-1).to(
        tl.int32
    )
    w = (
        tl.load(w_ptr + r * w_stride + c, mask=in_row & (c < K), other=0.0).to(
            tl.float32
        )
        * scale
    )
    ids = tl.where(tok, ids, -1)
    if SHARED:
        first = tl.load(ids_ptr + r * ids_stride, mask=in_row, other=-1).to(tl.int32)
        ids = tl.where(c == K, tl.where(tok & (first >= 0), shared_id, -1), ids)
        w = tl.where(c == K, tl.where(in_row, 1.0, 0.0), w)
    mask = (r < per) & (c < W)
    tl.store(route_ptr + r * W + c, ids, mask=mask)
    tl.store(wts_ptr + r * W + c, w, mask=mask)


def _build_routes(
    ids,
    weights,
    per: int,
    shared_id: int,
    scale=1.0,
    real_t=None,
    real_i=None,
    start=0,
    shared=True,
):
    """(route int32 [per, K + 1], weights f32 [per, K + 1]) of the TP layer in one launch: the top-K of the first
    n rows then the shared expert (id shared_id, weight 1); the rows past the real tokens (real_t: device count of
    the batch's non-padded tokens, less start; real_i: their count) and those past n route nowhere. shared=False:
    [per, K], the top-K only (the EP layer)."""
    n, k = ids.shape
    w = k + int(shared)
    route = torch.empty((per, w), dtype=torch.int32, device=ids.device)
    wts = torch.empty((per, w), dtype=torch.float32, device=ids.device)
    mode_ = 1 if real_t is not None else (2 if real_i is not None else 0)
    block = 64
    _routes_kernel[(triton.cdiv(per, block),)](
        ids,
        weights,
        real_t if real_t is not None else ids,
        route,
        wts,
        n,
        per,
        start,
        real_i or 0,
        float(scale),
        shared_id,
        ids.stride(0),
        weights.stride(0),
        K=k,
        KP=triton.next_power_of_2(w),
        BLOCK_R=block,
        REAL=mode_,
        SHARED=int(shared),
    )
    return route, wts


def _gate_topk(moe, x, forward_batch):
    """(topk ids, topk weights, routed scale, real_t, real_i) of these rows: the gate (the split-K decode router where
    it serves, as the base MoE path) and the top-K, then where the real tokens end (_build_routes)."""
    from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hip_moe

    logits, partials = hip_moe.forward_gate(moe, x, None, fused_gate=True)
    out = moe.topk(
        x, logits, **({} if partials is None else {"router_logits_partials": partials})
    )
    scale = (
        1.0 if moe.routed_scaling_factor_fused_in_topk else moe.routed_scaling_factor
    )
    meta = (
        getattr(forward_batch, "attn_cp_metadata", None)
        if forward_batch is not None
        else None
    )
    actual = getattr(meta, "per_rank_actual_token", None)
    if actual is not None and not _rows_replicated(forward_batch):
        # A host count: a device tensor made from it would be a synchronizing copy per layer.
        real_t, real_i = None, int(actual[get_parallel().attn_cp_rank])
    else:
        real_t, real_i = moe.topk.routing_inputs()[0], None
    return out.topk_ids, out.topk_weights, scale, real_t, real_i


def _tp_routes(moe, x, forward_batch, per: int, start: int):
    """The TP layer's routing of these rows (padded to per): _gate_topk, then _build_routes; three launches at
    decode."""
    if x.shape[0] == 0:
        ids = x.new_empty((0, moe.top_k), dtype=torch.int32)
        weights = x.new_empty((0, moe.top_k), dtype=torch.float32)
        return _build_routes(ids, weights, per, moe.experts.num_experts)
    ids, weights, scale, real_t, real_i = _gate_topk(moe, x, forward_batch)
    return _build_routes(
        ids, weights, per, moe.experts.num_experts, scale, real_t, real_i, start
    )


def _ep_routes(moe, x, forward_batch, start: int):
    """The EP layer's routing of these rows (ids int32 / weights f32 [n, K], padding rows' ids -1): as _tp_routes
    without the shared column (EP runs the shared expert beside the layer)."""
    n, k = x.shape[0], moe.top_k
    if n == 0:
        return x.new_empty((0, k), dtype=torch.int32), x.new_empty(
            (0, k), dtype=torch.float32
        )
    ids, weights, scale, real_t, real_i = _gate_topk(moe, x, forward_batch)
    return _build_routes(
        ids, weights, n, -1, scale, real_t, real_i, start, shared=False
    )


def _run_tp(layer, x, route, wts, per: int) -> torch.Tensor:
    """[per, H]: these rows (padded to ``per``) through a TP layer with their routing."""
    n = x.shape[0]
    if n == per:
        rows = x.contiguous()
    else:
        rows = x.new_zeros((per, x.shape[1]))
        rows[:n] = x
    # out=: without it the result can be a view of the layer's buffer, which the next layer's call overwrites.
    return layer.forward(rows, wts, route, out=torch.empty_like(rows))


def _forward_tp(moe, x, ids, weights, per: int, layer=None) -> torch.Tensor:
    """[per, H]: these rows with top-K ids / weights (padded to ``per``) through the TP layer (default the ag_rs one),
    the shared expert as column E."""
    route, wts = _build_routes(ids, weights, per, moe.experts.num_experts)
    return _run_tp(
        layer if layer is not None else moe.experts._gfx942_mega_tp, x, route, wts, per
    )


def _forward_ep(moe, x, ids, weights, per: int) -> torch.Tensor:
    """[per, H]: this rank's rows through the EP layer plus the replicated shared expert, padded to ``per``."""
    layer = _EP_STATE["layer"]
    layer.bind_weights(*moe.experts._gfx942_mega_ep_weights)
    n = x.shape[0]
    if n == 0:
        rows = x.new_zeros((1, x.shape[1]))
        ids = torch.full((1, ids.shape[1]), -1, dtype=torch.int32, device=x.device)
        weights = torch.zeros((1, ids.shape[1]), dtype=torch.float32, device=x.device)
    else:
        rows = x.contiguous()
    # y is a view of the layer's buffer, which the next layer's call overwrites: the sum below is its copy.
    y = layer.forward(rows, weights.contiguous(), ids.contiguous(), max_tokens=per)[:n]
    shared = moe._forward_shared_experts(x)
    y = y.clone() if shared is None else y + shared
    if n == per:
        return y
    out = x.new_zeros((per, x.shape[1]))
    out[:n] = y
    return out
