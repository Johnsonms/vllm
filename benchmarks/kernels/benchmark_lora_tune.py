# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grid-search the dense LoRA shrink / expand Triton configs and write them
in the format `get_lora_op_configs` reads
(`config_data[max_loras][num_slices][m][k][n]`).

Each candidate is timed with CUDA graphs and kept only if its output matches
the built-in default config. The default config is always a candidate, so an
entry is never slower than the default on the tuning GPU.

Example (Qwen3-8B, rank 16, one adapter, H100):

    python benchmarks/kernels/benchmark_lora_tune.py \
        --shapes shrink:3:4096:16 shrink:2:4096:16 shrink:1:4096:16 \
                 shrink:1:12288:16 expand:3:16:4096 expand:2:16:12288 \
                 expand:1:16:4096 \
        --out-dir vllm/lora/ops/triton_ops/configs

Shapes are `op:num_slices:K:N` with K, N as `get_lora_op_configs` sees them
(shrink: K = hidden size, N = rank; expand: K = rank, N = max output size).
"""

import argparse
import itertools
import json
from pathlib import Path

import torch
from triton.testing import do_bench_cudagraph

import vllm.lora.ops.triton_ops.lora_expand_op as expand_mod
import vllm.lora.ops.triton_ops.lora_shrink_op as shrink_mod
from vllm.lora.ops.triton_ops import LoRAKernelMeta, lora_expand, lora_shrink
from vllm.lora.ops.triton_ops.utils import (
    _LORA_A_PTR_DICT,
    _LORA_B_PTR_DICT,
    get_lora_op_configs,
)
from vllm.platforms import current_platform

DEFAULT_BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 4096, 16384]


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
    for bm, bn, w, st in itertools.product(
        [16, 32, 64], [32, 64, 128, 256], [2, 4, 8], [1, 2]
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


def make_case(op, num_slices, k, n, m, dtype):
    meta = LoRAKernelMeta.make(max_loras=1, max_num_tokens=m, device="cuda")
    meta.prepare_tensors(torch.zeros(m, dtype=torch.int32, device="cuda"))
    args = meta.meta_args(token_nums=m, specialize_active_lora=False)
    max_loras_key = args[4].size(0)  # lora_ids, as the kernels compute it
    if op == "shrink":
        x = torch.randn(m, k, device="cuda", dtype=dtype)
        w = [
            torch.randn(1, n, k, device="cuda", dtype=dtype) * 0.02
            for _ in range(num_slices)
        ]
        y = torch.zeros(num_slices, m, n, device="cuda", dtype=torch.float32)

        def fn():
            y.zero_()
            lora_shrink(x, w, y, *args, 1.0)
    else:
        x = torch.randn(num_slices, m, k, device="cuda", dtype=dtype)
        w = [
            torch.randn(1, n, k, device="cuda", dtype=dtype) * 0.02
            for _ in range(num_slices)
        ]
        y0 = torch.randn(m, n * num_slices, device="cuda", dtype=dtype)
        y = y0.clone()

        def fn():
            y.copy_(y0)
            lora_expand(x, w, y, *args, offset_start=0, add_inputs=True)

    return fn, y, max_loras_key


def bench(mod, cfg, fn):
    orig = mod.get_lora_op_configs
    if cfg is not None:
        mod.get_lora_op_configs = lambda *a, **kw: cfg
    try:
        _LORA_A_PTR_DICT.clear()
        _LORA_B_PTR_DICT.clear()
        fn()
        torch.accelerator.synchronize()
        return do_bench_cudagraph(fn, rep=50)
    finally:
        mod.get_lora_op_configs = orig


def tune_shape(op, num_slices, k, n, batches, dtype, log):
    mod = shrink_mod if op == "shrink" else expand_mod
    space = list(shrink_space() if op == "shrink" else expand_space())
    tol = 1e-2 if op == "shrink" else 2e-2
    out = {}
    for m in batches:
        fn, y, ml_key = make_case(op, num_slices, k, n, m, dtype)
        hidden, rank = (k, n) if op == "shrink" else (n, k)
        default = get_lora_op_configs(
            op,
            max_loras=ml_key,
            batch=m,
            hidden_size=hidden,
            rank=rank,
            num_slices=num_slices,
            add_inputs=True,
        )
        t_def = bench(mod, default, fn)
        ref = y.clone()
        best_t, best = t_def, dict(default)
        for cfg in space:
            try:
                t = bench(mod, cfg, fn)
            except Exception:  # config not valid for this shape
                continue
            if not torch.allclose(y.float(), ref.float(), atol=tol, rtol=tol):
                continue
            if t < best_t:
                best_t, best = t, cfg
        out[m] = (ml_key, best)
        log(
            json.dumps(
                dict(
                    op=op,
                    slices=num_slices,
                    k=k,
                    n=n,
                    m=m,
                    default_us=t_def * 1e3,
                    best_us=best_t * 1e3,
                    best=best,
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
        res = tune_shape(op, ns, k, n, args.batches, torch.bfloat16, log)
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
