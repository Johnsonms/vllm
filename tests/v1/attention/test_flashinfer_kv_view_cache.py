# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the KV cache views that `FlashInferImpl.forward` caches.

All tensors are on CPU and the attention kernel is replaced by a recorder, so
no GPU is needed.
"""

import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.torch_utils import (
    canonicalize_singleton_dim_strides,
    nvfp4_kv_cache_full_dim,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import clear_layer_kv_caches

pytest.importorskip("flashinfer")

from vllm.v1.attention.backends import flashinfer as fi_backend  # noqa: E402
from vllm.v1.attention.backends.flashinfer import (  # noqa: E402
    FlashInferDecodeKernel,
    FlashInferImpl,
    FlashInferTrtllmAPIDecode,
)

pytestmark = pytest.mark.cpu_test

HEAD_SIZE = 128
NUM_BLOCKS = 8
BLOCK_SIZE = 16
LAYOUT = KVCacheLayout.LBHNC


@pytest.fixture(autouse=True)
def _cpu_only_impl(default_vllm_config, monkeypatch):
    """Let `FlashInferImpl` be built and run without a CUDA device.

    The constructor sizes and allocates its CUDA buffers only when it finds a
    current config, and the trtllm-gen decode path fetches a CUDA workspace.
    """
    monkeypatch.setattr(fi_backend, "get_current_vllm_config_or_none", lambda: None)
    monkeypatch.setattr(
        fi_backend,
        "_get_trtllm_workspace_buffer",
        lambda: torch.zeros(1, dtype=torch.uint8),
    )


def _make_impl(kv_cache_dtype: str = "auto", num_kv_heads: int = 4) -> FlashInferImpl:
    return FlashInferImpl(
        num_heads=num_kv_heads,
        head_size=HEAD_SIZE,
        scale=HEAD_SIZE**-0.5,
        num_kv_heads=num_kv_heads,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype=kv_cache_dtype,
    )


def _make_kv_cache(
    dtype: torch.dtype = torch.bfloat16, num_kv_heads: int = 4
) -> torch.Tensor:
    return torch.zeros(
        (NUM_BLOCKS, num_kv_heads, BLOCK_SIZE, 2 * HEAD_SIZE), dtype=dtype
    )


def _same_view(view: torch.Tensor, ref: torch.Tensor) -> bool:
    return (view.data_ptr(), view.shape, view.stride(), view.dtype) == (
        ref.data_ptr(),
        ref.shape,
        ref.stride(),
        ref.dtype,
    )


def _decode_once(
    impl: FlashInferImpl,
    kv_cache: torch.Tensor,
    monkeypatch,
    query_dtype: torch.dtype = torch.bfloat16,
) -> dict:
    """Run one trtllm-gen decode step through `forward`; return the kernel args."""
    calls: list[dict] = []
    monkeypatch.setattr(
        fi_backend,
        "trtllm_batch_decode_with_kv_cache",
        lambda **kwargs: calls.append(kwargs),
    )
    layer = SimpleNamespace(
        _q_scale=torch.ones(1),
        _q_scale_float=1.0,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    attn_metadata = SimpleNamespace(
        num_actual_tokens=1,
        num_decodes=1,
        num_decode_tokens=1,
        num_prefills=0,
        num_prefill_tokens=0,
        kv_cache_layout=LAYOUT,
        q_data_type_prefill=query_dtype,
        q_data_type_decode=query_dtype,
        prefill=None,
        decode=FlashInferTrtllmAPIDecode(
            kernel=FlashInferDecodeKernel.TRTLLM_GEN,
            block_tables=torch.zeros((1, 1), dtype=torch.int32),
            seq_lens=torch.ones(1, dtype=torch.int32),
            max_seq_len=1,
        ),
    )
    query = torch.zeros((1, impl.num_heads, HEAD_SIZE), dtype=query_dtype)
    output = torch.zeros_like(query)
    impl.forward(layer, query, None, None, kv_cache, attn_metadata, output)
    assert len(calls) == 1
    return calls[0]


@pytest.mark.parametrize(
    ("kv_cache_dtype", "storage_dtype", "kernel_dtype"),
    [
        ("auto", torch.bfloat16, torch.bfloat16),
        ("fp8", torch.uint8, torch.float8_e4m3fn),
        ("fp8_e5m2", torch.uint8, torch.float8_e5m2),
    ],
)
@pytest.mark.parametrize("num_kv_heads", [4, 1])
def test_read_views_match_uncached_views_and_are_reused(
    kv_cache_dtype, storage_dtype, kernel_dtype, num_kv_heads
):
    impl = _make_impl(kv_cache_dtype, num_kv_heads)
    kv_cache = _make_kv_cache(storage_dtype, num_kv_heads)

    # The views `forward` derived on every call before they were cached.
    ref_permuted = canonicalize_singleton_dim_strides(
        kv_cache.view(kernel_dtype).permute(*LAYOUT.layer_view_order)
    )
    ref_k, ref_v = ref_permuted.split(HEAD_SIZE, dim=-1)

    views = impl._get_kv_cache_read_views(kv_cache, LAYOUT)
    assert _same_view(views.permuted, ref_permuted)
    k, v = views.k_and_v
    assert _same_view(k, ref_k) and _same_view(v, ref_v)

    assert impl._get_kv_cache_read_views(kv_cache, LAYOUT) is views


def test_new_tensor_or_storage_rebuilds_read_views():
    impl = _make_impl()
    first, second = _make_kv_cache(), _make_kv_cache()
    views_first = impl._get_kv_cache_read_views(first, LAYOUT)
    views_second = impl._get_kv_cache_read_views(second, LAYOUT)
    assert views_second is not views_first
    assert views_second.permuted.data_ptr() == second.data_ptr()

    other = _make_kv_cache()
    second.set_(other.untyped_storage(), 0, second.shape, second.stride())
    views_moved = impl._get_kv_cache_read_views(second, LAYOUT)
    assert views_moved.permuted.data_ptr() == other.data_ptr()

    fewer = second[: NUM_BLOCKS // 2]
    views_fewer = impl._get_kv_cache_read_views(fewer, LAYOUT)
    assert views_fewer.permuted.shape[0] == NUM_BLOCKS // 2
    assert views_fewer.k_and_v[0].shape[0] == NUM_BLOCKS // 2


@pytest.mark.parametrize(
    ("kv_cache_dtype", "storage_dtype", "kernel_dtype"),
    [
        ("auto", torch.bfloat16, torch.bfloat16),
        ("fp8", torch.uint8, torch.float8_e4m3fn),
    ],
)
def test_forward_passes_cached_views_to_decode_kernel(
    monkeypatch, kv_cache_dtype, storage_dtype, kernel_dtype
):
    impl = _make_impl(kv_cache_dtype)
    kv_cache = _make_kv_cache(storage_dtype)
    ref_k, ref_v = (
        kv_cache.view(kernel_dtype)
        .permute(*LAYOUT.layer_view_order)
        .split(HEAD_SIZE, dim=-1)
    )

    first = _decode_once(impl, kv_cache, monkeypatch)["kv_cache"]
    second = _decode_once(impl, kv_cache, monkeypatch)["kv_cache"]

    assert _same_view(first[0], ref_k) and _same_view(first[1], ref_v)
    assert second[0] is first[0] and second[1] is first[1]


def test_forward_nvfp4_decode_does_not_use_the_view_cache(monkeypatch):
    num_kv_heads = 4
    impl = _make_impl("nvfp4", num_kv_heads)
    # (B, 2 * H, N, C): K head group, then V head group.
    kv_cache = torch.zeros(
        (
            NUM_BLOCKS,
            2 * num_kv_heads,
            BLOCK_SIZE,
            nvfp4_kv_cache_full_dim(HEAD_SIZE),
        ),
        dtype=torch.uint8,
    )

    args = _decode_once(impl, kv_cache, monkeypatch, query_dtype=torch.float8_e4m3fn)

    k_data, v_data = args["kv_cache"]
    assert k_data.dtype == v_data.dtype == torch.uint8
    assert args["kv_cache_sf"] is not None
    assert impl._kv_view_cache is None


def test_clear_layer_kv_caches_drops_view_cache():
    impl = _make_impl("fp8")
    kv_cache = _make_kv_cache(torch.uint8)
    impl._get_kv_cache_read_views(kv_cache, LAYOUT)
    layer = SimpleNamespace(kv_cache=kv_cache, impl=impl)
    kv_cache_ref = weakref.ref(kv_cache)
    del kv_cache

    clear_layer_kv_caches([layer])

    assert impl._kv_view_cache is None
    assert kv_cache_ref() is None
