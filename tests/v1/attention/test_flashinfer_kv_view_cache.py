# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for the FlashInfer K/V cache view cache."""

import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm.utils.torch_utils import canonicalize_singleton_dim_strides
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.utils import clear_layer_kv_caches

pytest.importorskip("flashinfer")

from vllm.v1.attention.backends.flashinfer import FlashInferImpl  # noqa: E402

pytestmark = pytest.mark.cpu_test

HEAD_SIZE = 128
NUM_BLOCKS = 8
BLOCK_SIZE = 16
LAYOUT = KVCacheLayout.LBHNC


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


@pytest.mark.parametrize(
    ("kv_cache_dtype", "storage_dtype", "kernel_dtype"),
    [
        ("auto", torch.bfloat16, torch.bfloat16),
        ("fp8", torch.uint8, torch.float8_e4m3fn),
        ("fp8_e5m2", torch.uint8, torch.float8_e5m2),
    ],
)
@pytest.mark.parametrize("num_kv_heads", [4, 1])
def test_views_match_uncached_views_and_are_reused(
    default_vllm_config, kv_cache_dtype, storage_dtype, kernel_dtype, num_kv_heads
):
    impl = _make_impl(kv_cache_dtype, num_kv_heads)
    kv_cache = _make_kv_cache(storage_dtype, num_kv_heads)

    # The views the attention kernels and the cache write op took before the
    # views were cached.
    typed = kv_cache.view(kernel_dtype)
    ref_hnd = canonicalize_singleton_dim_strides(
        typed.permute(*LAYOUT.layer_view_order)
    )
    ref_k, ref_v = ref_hnd.split(HEAD_SIZE, dim=-1)
    ref_k_nhd, ref_v_nhd = kv_cache.transpose(1, 2).split(HEAD_SIZE, dim=-1)

    (kv_hnd, (k_hnd, v_hnd)), (k_nhd, v_nhd) = impl._get_kv_cache_views(
        kv_cache, LAYOUT
    )
    assert _same_view(kv_hnd, ref_hnd)
    assert _same_view(k_hnd, ref_k) and _same_view(v_hnd, ref_v)
    assert _same_view(k_nhd, ref_k_nhd) and _same_view(v_nhd, ref_v_nhd)

    attn_views, update_views = impl._get_kv_cache_views(kv_cache, LAYOUT)
    assert attn_views[0] is kv_hnd
    assert attn_views[1][0] is k_hnd and attn_views[1][1] is v_hnd
    assert update_views[0] is k_nhd and update_views[1] is v_nhd


def test_new_tensor_or_storage_rebuilds_views(default_vllm_config):
    impl = _make_impl()
    first, second = _make_kv_cache(), _make_kv_cache()
    _, (k_first, _) = impl._get_kv_cache_views(first, LAYOUT)
    _, (k_second, _) = impl._get_kv_cache_views(second, LAYOUT)
    assert k_second is not k_first
    assert k_second.data_ptr() == second.data_ptr()

    other = _make_kv_cache()
    second.set_(other.untyped_storage(), 0, second.shape, second.stride())
    _, (k_moved, _) = impl._get_kv_cache_views(second, LAYOUT)
    assert k_moved.data_ptr() == other.data_ptr()

    fewer = second[: NUM_BLOCKS // 2]
    (kv_hnd, _), (k_fewer, _) = impl._get_kv_cache_views(fewer, LAYOUT)
    assert kv_hnd.shape[0] == k_fewer.shape[0] == NUM_BLOCKS // 2


def test_clear_layer_kv_caches_drops_view_cache(default_vllm_config):
    impl = _make_impl("fp8")
    kv_cache = _make_kv_cache(torch.uint8)
    impl._get_kv_cache_views(kv_cache, LAYOUT)
    layer = SimpleNamespace(kv_cache=kv_cache, impl=impl)
    kv_cache_ref = weakref.ref(kv_cache)
    del kv_cache

    clear_layer_kv_caches([layer])

    assert impl._kv_view_cache is None
    assert kv_cache_ref() is None
