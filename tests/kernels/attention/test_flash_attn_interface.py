# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the FlashAttention wrapper: the arguments it hands FA4 (CPU, mocked)
and its FA4 paged forward on SM100 (real kernel)."""

import importlib.util
import sys
from importlib.metadata import distribution
from pathlib import Path
from types import ModuleType
from typing import NamedTuple
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def flash_attn_interface():
    # Load the wrapper without requiring the package's CUDA extensions.
    root = Path(__file__).resolve().parents[3]
    relative_path = Path("vllm/vllm_flash_attn/flash_attn_interface.py")
    path = root / relative_path
    if not path.is_file():
        # CI images move the source tree under src/ to test the installed wheel.
        path = root / "src" / relative_path
    if not path.is_file():
        # Native ROCm CI ships only the installed wheel and test workspace.
        path = Path(distribution("vllm").locate_file(relative_path))
    spec = importlib.util.spec_from_file_location("flash_attn_interface", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TensorwiseScales(NamedTuple):
    """Stand-in for FA4's TensorwiseScales (the cute interface is mocked)."""

    q: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
@pytest.mark.parametrize("layout", ["scalar", "per_head", "none"])
@pytest.mark.parametrize(
    "dtype", [torch.float8_e4m3fn, torch.float8_e5m2, torch.bfloat16]
)
def test_fa4_descale_layout(
    flash_attn_interface, monkeypatch, batch_size, num_kv_heads, layout, dtype
):
    """FA4 receives unit-stride descales, including scalar-expanded (1, 1)."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    shape = (batch_size, num_kv_heads)
    descales: dict[str, torch.Tensor | None] = {}
    for i, name in enumerate(("q_descale", "k_descale", "v_descale")):
        if layout == "none":
            descales[name] = None
        else:
            scale = torch.tensor(i + 0.5, device="cpu")
            if layout == "per_head":
                scale = scale + torch.arange(num_kv_heads, device="cpu")
            descales[name] = scale.expand(shape)

    q = torch.empty(batch_size, 4, 128, dtype=dtype, device="cpu")
    kv = torch.empty(batch_size, num_kv_heads, 128, dtype=dtype, device="cpu")
    out = torch.empty_like(q, dtype=torch.bfloat16)
    fwd = Mock(return_value=(out, None, None, None, None))
    cute_interface = ModuleType("vllm.vllm_flash_attn.cute.interface")
    monkeypatch.setattr(cute_interface, "_flash_attn_fwd", fwd, raising=False)
    monkeypatch.setattr(
        cute_interface, "TensorwiseScales", _TensorwiseScales, raising=False
    )
    monkeypatch.setitem(sys.modules, cute_interface.__name__, cute_interface)
    cu_seqlens = torch.arange(batch_size + 1, dtype=torch.int32, device="cpu")

    flash_attn_interface.flash_attn_varlen_func(
        q,
        kv,
        kv,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_k=1,
        cu_seqlens_k=cu_seqlens,
        fa_version=4,
        **descales,
    )

    fwd.assert_called_once()
    scales = fwd.call_args.kwargs["scales"]
    if dtype == torch.bfloat16 or layout == "none":
        # No descale reaches FA4: it gets scales=None, not an all-None object.
        assert scales is None
        return
    for name, original in descales.items():
        actual = getattr(scales, name.removesuffix("_descale"))
        if dtype == torch.bfloat16 or original is None:
            assert actual is None
        else:
            assert actual.stride(1) == 1
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            if original.stride(1) == 1:
                assert actual is original


@pytest.mark.parametrize(
    "window_size", [None, (-1, -1), (128, 0), (128, -1), (-1, 0), (-2, -3)]
)
def test_fa4_runtime_and_compile_only_send_the_same_window(
    flash_attn_interface, monkeypatch, window_size
):
    """Warm-up compiles through the compile-only wrapper and serving runs through
    the runtime one; both must hand FA4 the same window sides, or the warmed keys
    miss. vLLM's negative sides mean unbounded and reach FA4 as None."""
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    q = torch.empty(2, 4, 128, dtype=torch.bfloat16, device="cpu")
    kv = torch.empty(2, 2, 128, dtype=torch.bfloat16, device="cpu")
    fwd = Mock(return_value=(torch.empty_like(q), None, None, None, None))
    cute_interface = ModuleType("vllm.vllm_flash_attn.cute.interface")
    monkeypatch.setattr(cute_interface, "_flash_attn_fwd", fwd, raising=False)
    monkeypatch.setattr(
        cute_interface, "TensorwiseScales", _TensorwiseScales, raising=False
    )
    monkeypatch.setattr(
        cute_interface,
        "_make_compile_only_tensor_spec",
        lambda shape, *args, **kwargs: None if shape is None else Mock(shape=shape),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, cute_interface.__name__, cute_interface)
    cu_seqlens = torch.arange(3, dtype=torch.int32, device="cpu")

    flash_attn_interface.flash_attn_varlen_func(
        q,
        kv,
        kv,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens,
        max_seqlen_k=1,
        cu_seqlens_k=cu_seqlens,
        window_size=window_size,
        fa_version=4,
    )
    flash_attn_interface.compile_flash_attn_varlen_func_from_specs(
        q_shape=tuple(q.shape),
        k_shape=tuple(kv.shape),
        v_shape=tuple(kv.shape),
        q_dtype=q.dtype,
        cu_seqlens_q_shape=(3,),
        cu_seqlens_k_shape=(3,),
        max_seqlen_q=1,
        max_seqlen_k=1,
        window_size=window_size,
        fa_version=4,
    )

    assert fwd.call_count == 2
    runtime, compile_only = (call.kwargs for call in fwd.call_args_list)
    expected = tuple(None if side < 0 else side for side in (window_size or (-1, -1)))
    for kwargs in (runtime, compile_only):
        assert (kwargs["window_size_left"], kwargs["window_size_right"]) == expected


_PAGE, _HEADS, _KV_HEADS, _HEAD_DIM = 128, 8, 2, 128
_SEQ_LENS = [(1, 300), (37, 129)]  # (query_len, kv_len) per sequence


def _paged_reference(q, k_cache, v_cache, block_table, scale, descales):
    group = _HEADS // _KV_HEADS
    outs, start = [], 0
    for b, (q_len, kv_len) in enumerate(_SEQ_LENS):
        pages = block_table[b, : -(-kv_len // _PAGE)]
        qb = q[start : start + q_len].float()
        k = k_cache[pages].flatten(0, 1)[:kv_len].float()
        v = v_cache[pages].flatten(0, 1)[:kv_len].float()
        if descales is not None:
            q_ds, k_ds, v_ds = descales
            qb = qb * q_ds[b].repeat_interleave(group)[None, :, None]
            k, v = k * k_ds[b][None, :, None], v * v_ds[b][None, :, None]
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        s = torch.einsum("qhd,khd->hqk", qb, k) * scale
        rows = kv_len - q_len + torch.arange(q_len, device=q.device)
        cols = torch.arange(kv_len, device=q.device)
        s.masked_fill_(cols[None, :] > rows[:, None], -torch.inf)
        outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), v))
        start += q_len
    return torch.cat(outs)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="FA4 paged FP8 forward runs on SM100-family GPUs",
)
@pytest.mark.parametrize(
    "dtype, layout, shared_kv_descale",
    [
        (torch.bfloat16, None, False),
        (torch.float8_e4m3fn, "scalar", False),
        (torch.float8_e4m3fn, "per_head", False),
        (torch.float8_e4m3fn, "per_head", True),
    ],
)
@torch.inference_mode()
def test_fa4_paged_forward_into_out(dtype, layout, shared_kv_descale):
    """The real kernel behind the mocked contract above: a paged forward into a
    caller-owned `out`, over a BF16 cache (scales=None) and an FP8 cache with the
    descale layouts the backends pass (scalar-expanded with stride 0, per head, one
    tensor for K and V), matches the dequantized FP32 reference."""
    from vllm.vllm_flash_attn.flash_attn_interface import flash_attn_varlen_func

    torch.manual_seed(0)
    batch, pages_per_seq = len(_SEQ_LENS), -(-max(kv for _, kv in _SEQ_LENS) // _PAGE)
    num_pages = batch * pages_per_seq + 1
    block_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    block_table = block_table[: batch * pages_per_seq].view(batch, -1).contiguous()
    q = torch.randn(sum(q for q, _ in _SEQ_LENS), _HEADS, _HEAD_DIM, device="cuda")
    k_cache = torch.randn(num_pages, _PAGE, _KV_HEADS, _HEAD_DIM, device="cuda")
    v_cache = torch.randn_like(k_cache)
    q, k_cache, v_cache = (t.to(dtype) for t in (q, k_cache, v_cache))

    descales = None
    if dtype != torch.bfloat16:

        def descale(value):
            if layout == "scalar":
                return torch.tensor(value, device="cuda").expand(batch, _KV_HEADS)
            per_head = value * (1 + 0.25 * torch.arange(_KV_HEADS, device="cuda"))
            return per_head.repeat(batch, 1)

        k_ds = descale(0.75)
        descales = (descale(0.5), k_ds, k_ds if shared_kv_descale else descale(1.25))

    q_lens = torch.tensor([0] + [q for q, _ in _SEQ_LENS])
    out = torch.full(q.shape, float("nan"), device="cuda", dtype=torch.bfloat16)
    scale = _HEAD_DIM**-0.5
    result = flash_attn_varlen_func(
        q,
        k_cache,
        v_cache,
        max_seqlen_q=max(q for q, _ in _SEQ_LENS),
        cu_seqlens_q=q_lens.cumsum(0).to("cuda", torch.int32),
        max_seqlen_k=max(kv for _, kv in _SEQ_LENS),
        seqused_k=torch.tensor([kv for _, kv in _SEQ_LENS], device="cuda").int(),
        block_table=block_table,
        softmax_scale=scale,
        causal=True,
        out=out,
        q_descale=None if descales is None else descales[0],
        k_descale=None if descales is None else descales[1],
        v_descale=None if descales is None else descales[2],
        fa_version=4,
    )

    assert result.data_ptr() == out.data_ptr()
    ref = _paged_reference(q, k_cache, v_cache, block_table, scale, descales)
    err = ((out.float() - ref).norm() / ref.norm()).item()
    # Measured on B300: 0.0022 for BF16 (output rounding); 0.025-0.026 for FP8,
    # which also rounds P to FP8 before P@V.
    assert err < (0.004 if dtype == torch.bfloat16 else 0.035), err
