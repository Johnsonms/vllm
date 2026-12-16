# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grid-search the dense LoRA shrink / expand Triton configs and write them
in the format `get_lora_op_configs` reads
(`config_data[max_loras][num_slices][m][k][n]`).

For each shape and batch size:

1. Every candidate is timed once with CUDA graphs. A candidate counts only
   if its output matches the built-in default config.
2. The three fastest candidates are re-timed against the built-in default,
   alternating between the two, `--retime-rounds` times each.
3. The entry keeps the candidate with the best median ratio only if it beats
   the default by at least `--min-gain`. Otherwise the entry is the built-in
   default: a win inside the `--min-gain` margin is not shipped.

The result is the best config of the searched grid, re-timed; configs outside
the grid are not tried.

The kernels run as the LoRA linear layers call them: shrink with 16-bit
inputs and the atomic split-K reduction, expand with the fp32 shrink output
as input. On SM90, the expand kernel forces `num_stages = 1` for that input,
so only `num_stages = 1` is searched there.

The shipped H100 files (Qwen3-8B, rank 16) come from this command, run once
with `--num-loras 1` and once with `--num-loras 4` (max_loras keys 2 and 5);
each run merges into the files already in `--out-dir`:

    python benchmarks/kernels/benchmark_lora_tune.py \\
        --shapes shrink:3:4096:16 shrink:2:4096:16 shrink:1:4096:16 \\
                 shrink:1:12288:16 expand:3:16:4096 expand:2:16:12288 \\
                 expand:1:16:4096 \\
        --num-loras 1 \\
        --out-dir vllm/lora/ops/triton_ops/configs

Shapes are `op:num_slices:K:N` with K, N as `get_lora_op_configs` sees them
(shrink: K = hidden size, N = rank; expand: K = rank, N = max output size).
"""

import argparse
import itertools
import json
import statistics
from pathlib import Path

import torch
from triton.testing import do_bench_cudagraph

import vllm.lora.ops.triton_ops.lora_expand_op as expand_mod
import vllm.lora.ops.triton_ops.lora_shrink_op as shrink_mod
from vllm.lora.ops.triton_ops import LoRAKernelMeta, lora_expand, lora_shrink
from vllm.lora.ops.triton_ops.utils import (
    _LORA_A_PTR_DICT,
    _LORA_B_PTR_DICT,
    get_default_lora_op_config,
)
from vllm.platforms import current_platform

# Up to 256 only. Larger batches reuse the 256 entry. Triton specializes M on
# divisibility by 16; with the default CUDA graph sizes (multiples of 8 up to
# 256, of 16 above) capture compiles both variants of every entry up to 256,
# while an entry used only for m >= 384 would be JIT-compiled on the first live
# prefill batch whose M is not a multiple of 16.
DEFAULT_BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def shrink_space():
    for bm, bk, sk, w, st in itertools.product(
        [16, 32, 64], [32, 64, 128, 256], [8, 32, 64, 128], [2, 4], [1, 2]
    ):
        yield dict(
            block_m=bm,
            block_n=16,
            block_k=bk,
            split_k=sk,
            num_warps=w,
            num_ctas=1,
            group_size_m=8,
            num_stages=st,
            max_nreg=None,
        )


def expand_space():
    # The fp32-input expand kernel ignores num_stages on SM90 (forced to 1).
    stages = [1] if current_platform.is_device_capability(90) else [1, 2]
    for bm, bn, w, st in itertools.product(
        [16, 32, 64], [32, 64, 128, 256], [2, 4, 8], stages
    ):
        yield dict(
            block_m=bm,
            block_n=bn,
            block_k=16,
            num_warps=w,
            num_ctas=1,
            group_size_m=8,
            num_stages=st,
            max_nreg=None,
        )


def make_case(op, num_slices, k, n, m, num_loras, dtype):
    meta = LoRAKernelMeta.make(max_loras=num_loras, max_num_tokens=m, device="cuda")
    # Tokens are spread over the adapters, as in a mixed batch.
    mapping = torch.arange(m, dtype=torch.int32, device="cuda") % num_loras
    meta.prepare_tensors(mapping)
    args = meta.meta_args(token_nums=m, specialize_active_lora=False)
    max_loras_key = args[4].size(0)  # lora_ids, as the kernels compute it
    w = [
        torch.randn(num_loras, n, k, device="cuda", dtype=dtype) * 0.02
        for _ in range(num_slices)
    ]
    if op == "shrink":
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        y = torch.zeros(num_slices, m, n, device="cuda", dtype=torch.float32)

        def fn():
            y.zero_()
            lora_shrink(x, w, y, *args, 1.0)
    else:
        # The LoRA linear layers pass the fp32 shrink output to expand.
        x = torch.randn(num_slices, m, k, device="cuda", dtype=torch.float32)
        y0 = torch.randn(m, n * num_slices, device="cuda", dtype=dtype)
        y = y0.clone()

        def fn():
            y.copy_(y0)
            lora_expand(x, w, y, *args, offset_start=0, add_inputs=True)

    return fn, y, max_loras_key


def bench(mod, cfg, fn, rep=50):
    orig = mod.get_lora_op_configs
    mod.get_lora_op_configs = lambda *a, **kw: cfg
    try:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        fn()
        torch.accelerator.synchronize()
        return do_bench_cudagraph(fn, rep=rep)
    finally:
        mod.get_lora_op_configs = orig


def retime(mod, default, cfg, fn, rounds):
    """Median default time, median candidate time, median per-round ratio."""
    t_def, t_cfg, ratio = [], [], []
    for r in range(rounds):
        order = [(default, t_def), (cfg, t_cfg)]
        if r % 2:
            order.reverse()
        for c, out in order:
            out.append(bench(mod, c, fn, rep=100))
        ratio.append(t_cfg[-1] / t_def[-1])
    return statistics.median(t_def), statistics.median(t_cfg), statistics.median(ratio)


def tune_shape(op, num_slices, k, n, batches, num_loras, dtype, args, log):
    mod = shrink_mod if op == "shrink" else expand_mod
    space = list(shrink_space() if op == "shrink" else expand_space())
    tol = 1e-2 if op == "shrink" else 2e-2
    out = {}
    for m in batches:
        fn, y, ml_key = make_case(op, num_slices, k, n, m, num_loras, dtype)
        rank = n if op == "shrink" else k
        default = get_default_lora_op_config(op, m, rank, num_slices)
        t_def = bench(mod, default, fn)
        ref = y.clone()
        timed = []
        for cfg in space:
            try:
                t = bench(mod, cfg, fn)
            except Exception:  # config not valid for this shape
                continue
            if not torch.allclose(y.float(), ref.float(), atol=tol, rtol=tol):
                continue
            timed.append((t, cfg))
        timed.sort(key=lambda x: x[0])
        best, best_ratio, rt = dict(default), 1.0, None
        for t_first, cfg in timed[: args.retime_top]:
            d_med, c_med, ratio = retime(mod, default, cfg, fn, args.retime_rounds)
            if ratio < best_ratio:
                best, best_ratio, rt = cfg, ratio, (d_med, c_med, t_first)
        kept = rt is not None and best_ratio <= 1.0 - args.min_gain
        if not kept:
            best = dict(default)
        out[m] = (ml_key, best)
        log(
            json.dumps(
                dict(
                    op=op,
                    slices=num_slices,
                    k=k,
                    n=n,
                    m=m,
                    num_loras=num_loras,
                    first_pass_default_us=t_def * 1e3,
                    first_pass_best_us=(timed[0][0] * 1e3) if timed else None,
                    retimed_default_us=rt[0] * 1e3 if rt else None,
                    retimed_best_us=rt[1] * 1e3 if rt else None,
                    retimed_ratio=best_ratio,
                    kept=kept,
                    config=best,
                )
            )
        )
    return out


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--shapes", nargs="+", required=True)
    p.add_argument("--batches", nargs="+", type=int, default=DEFAULT_BATCHES)
    p.add_argument("--num-loras", type=int, default=1, help="active adapters")
    p.add_argument("--retime-top", type=int, default=3)
    p.add_argument("--retime-rounds", type=int, default=4)
    p.add_argument("--min-gain", type=float, default=0.02)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--log", default=None, help="append one JSON line per entry")
    args = p.parse_args()

    torch.manual_seed(0)
    gpu = current_platform.get_device_name().replace(" ", "_").replace("-", "_")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(line):
        print(line, flush=True)
        if args.log:
            with open(args.log, "a") as f:
                f.write(line + "\n")

    for spec in args.shapes:
        op, ns, k, n = spec.split(":")
        ns, k, n = int(ns), int(k), int(n)
        assert op in ("shrink", "expand"), spec
        fname = out_dir / (
            f"{gpu}_SHRINK.json" if op == "shrink" else f"{gpu}_EXPAND_TRUE.json"
        )
        res = tune_shape(
            op, ns, k, n, args.batches, args.num_loras, torch.bfloat16, args, log
        )
        data = json.loads(fname.read_text()) if fname.exists() else {}
        for m, (ml_key, cfg) in res.items():
            (
                data.setdefault(str(ml_key), {})
                .setdefault(str(ns), {})
                .setdefault(str(m), {})
                .setdefault(str(k), {})
            )[str(n)] = cfg
        fname.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
