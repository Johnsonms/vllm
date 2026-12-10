# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm.utils.flashinfer as vllm_flashinfer
from vllm.model_executor.kernels.linear import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
    Mxfp8LinearKernel,
    Mxfp8LinearLayerConfig,
    init_mxfp8_linear_kernel,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer, has_flashinfer_cutedsl

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability_family(100)
    and has_flashinfer()
):
    pytest.skip(
        reason="FlashInfer MXFP8 linear kernels require an SM100-family GPU",
        allow_module_level=True,
    )


def _make_layer(weight: torch.Tensor) -> tuple[torch.nn.Module, torch.Tensor]:
    n, k = weight.shape
    weight_mxfp8, weight_scale = mxfp8_e4m3_quantize(
        weight, is_sf_swizzled_layout=False
    )
    weight_scale = weight_scale.view(n, k // MXFP8_BLOCK_SIZE)
    layer = torch.nn.Module()
    # The kernels take the output dtype and N from the layer, as for a real linear
    # layer.
    layer.params_dtype = weight.dtype
    layer.output_size_per_partition = n
    layer.weight = torch.nn.Parameter(weight_mxfp8, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(weight_scale, requires_grad=False)
    return layer, dequant_mxfp8_to_bf16(weight_mxfp8, weight_scale)


def _check_linear_numerics(kernel: Mxfp8LinearKernel, m: int) -> None:
    torch.manual_seed(0)
    n, k = kernel.config.weight_shape
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    layer, weight_dequant = _make_layer(weight)
    kernel.process_weights_after_loading(layer)

    output = kernel.apply_weights(layer, x)
    assert output.shape == (m, n)
    assert output.is_contiguous()

    x_mxfp8, x_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    x_dequant = dequant_mxfp8_to_bf16(x_mxfp8, x_scale.view(m, k // MXFP8_BLOCK_SIZE))
    reference = x_dequant.float() @ weight_dequant.float().t()
    error = (output.float() - reference).pow(2).mean().sqrt()
    assert error / reference.pow(2).mean().sqrt() < 1e-2


@pytest.mark.parametrize(
    "kernel_cls",
    [
        FlashInferCutlassMxfp8LinearKernel,
        pytest.param(
            FlashInferCutedslMxfp8LinearKernel,
            marks=pytest.mark.skipif(
                not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL"
            ),
        ),
    ],
)
@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("n", [130, 1036, 1048, 2064, 4608])
@torch.inference_mode()
def test_flashinfer_mxfp8_linear_numerics(
    kernel_cls: type[Mxfp8LinearKernel], m: int, n: int
) -> None:
    config = Mxfp8LinearLayerConfig(weight_shape=(n, 256))
    _check_linear_numerics(kernel_cls(config), m)


@pytest.mark.parametrize("m", [1, 64])
@pytest.mark.parametrize("n", [1036, 2072])
@torch.inference_mode()
def test_selected_mxfp8_linear_numerics(m: int, n: int) -> None:
    _check_linear_numerics(init_mxfp8_linear_kernel(weight_shape=(n, 256)), m)


@pytest.fixture
def autotuner(tmp_path):
    """FlashInfer's autotuner, empty during the test and restored after it."""
    from flashinfer.autotuner import AutoTuner

    tuner = AutoTuner.get()
    tuner.save_configs(str(tmp_path / "saved.json"))
    tuner.clear_cache()
    yield tuner
    tuner.clear_cache()
    tuner.load_configs(str(tmp_path / "saved.json"))


def _record_mm_mxfp8_backends(monkeypatch) -> list[tuple[str, int]]:
    """Patch flashinfer.mm_mxfp8 to record (backend, M) of each call."""
    import flashinfer

    monkeypatch.setattr(vllm_flashinfer, "_mxfp8_low_latency_entries", set())
    calls: list[tuple[str, int]] = []
    mm_mxfp8 = flashinfer.mm_mxfp8

    def recording_mm_mxfp8(a, *args, backend, **kwargs):
        calls.append((backend, a.shape[0]))
        return mm_mxfp8(a, *args, backend=backend, **kwargs)

    monkeypatch.setattr(flashinfer, "mm_mxfp8", recording_mm_mxfp8)
    return calls


def _mxfp8_operands(m: int, n: int, k: int):
    torch.manual_seed(0)
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.05
    a, a_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
    b, b_scale = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=True)
    a_ref, a_ref_scale = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=False)
    b_ref, b_ref_scale = mxfp8_e4m3_quantize(w, is_sf_swizzled_layout=False)
    reference = (
        dequant_mxfp8_to_bf16(a_ref, a_ref_scale.view(m, k // MXFP8_BLOCK_SIZE)).float()
        @ dequant_mxfp8_to_bf16(b_ref, b_ref_scale.view(n, k // MXFP8_BLOCK_SIZE))
        .float()
        .t()
    )
    return (a, b.t(), a_scale, b_scale), reference


def _mm_mxfp8_op(operands, out_dtype=torch.bfloat16, low_latency_small_m=True):
    return torch.ops.vllm.mm_mxfp8(
        *operands,
        out_dtype,
        backend="cute-dsl",
        low_latency_small_m=low_latency_small_m,
    )


def _check_close(output: torch.Tensor, reference: torch.Tensor) -> None:
    error = (output.float() - reference).pow(2).mean().sqrt()
    assert error / reference.pow(2).mean().sqrt() < 1e-2


def _warmup_tune(k: int, out_dtype: torch.dtype, m: int = 16) -> torch.Tensor:
    """Autotune the op at M = m, as vLLM's warm-up does."""
    operands, _ = _mxfp8_operands(m, 1024, k)
    with vllm_flashinfer.autotune(True, tuning_buckets=(m,)):
        return _mm_mxfp8_op(operands, out_dtype)


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@pytest.mark.parametrize(
    "m,k,backend",
    [
        (1, 2048, "cutedsl_low_latency"),
        (8, 4096, "cutedsl_low_latency"),
        (1, 512, "cute-dsl"),
    ],
)
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_mm_mxfp8_low_latency_small_m(
    m: int, k: int, backend: str, out_dtype: torch.dtype, autotuner, monkeypatch
) -> None:
    """M <= 8, K >= 2048 runs the low-latency GEMM only once the tuner has it."""
    calls = _record_mm_mxfp8_backends(monkeypatch)
    operands, reference = _mxfp8_operands(m, 1024, k)
    untuned = _mm_mxfp8_op(operands, out_dtype)
    torch.testing.assert_close(
        untuned, _mm_mxfp8_op(operands, out_dtype, False), rtol=0, atol=0
    )
    _warmup_tune(k, out_dtype)
    calls.clear()
    _check_close(_mm_mxfp8_op(operands, out_dtype), reference)
    assert calls == [(backend, m)]
    # Tuned for this out dtype only.
    calls.clear()
    other = torch.float16 if out_dtype == torch.bfloat16 else torch.bfloat16
    _mm_mxfp8_op(operands, other)
    assert calls == [("cute-dsl", m)]


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@pytest.mark.parametrize("m", [16, 256])
@torch.inference_mode()
def test_mm_mxfp8_low_latency_warmup_tuning(m: int, autotuner, monkeypatch) -> None:
    """Autotuning at M > 8 also tunes the low-latency GEMM for M = 1, 2, 4, 8,
    and returns what the op returns without the low-latency option."""
    calls = _record_mm_mxfp8_backends(monkeypatch)
    output = _warmup_tune(2048, torch.bfloat16, m)
    assert calls == [("cutedsl_low_latency", 8), ("cute-dsl", m)]
    operands, reference = _mxfp8_operands(m, 1024, 2048)
    _check_close(output, reference)
    torch.testing.assert_close(
        _mm_mxfp8_op(operands, low_latency_small_m=False), output, rtol=0, atol=0
    )
    calls.clear()
    for small_m in (1, 2, 4, 8):
        _mm_mxfp8_op(_mxfp8_operands(small_m, 1024, 2048)[0])
    assert calls == [("cutedsl_low_latency", s) for s in (1, 2, 4, 8)]


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@torch.inference_mode()
def test_mm_mxfp8_low_latency_warmup_partial_cache(autotuner, monkeypatch) -> None:
    """Warm-up tunes again when only some of the M = 1, 2, 4, 8 entries exist."""
    import flashinfer

    calls = _record_mm_mxfp8_backends(monkeypatch)
    operands, _ = _mxfp8_operands(8, 1024, 2048)
    with flashinfer.autotune(True, tuning_buckets=(8,)):
        flashinfer.mm_mxfp8(
            *operands, out_dtype=torch.bfloat16, backend="cutedsl_low_latency"
        )
    calls.clear()
    _warmup_tune(2048, torch.bfloat16)
    assert calls == [("cutedsl_low_latency", 8), ("cute-dsl", 16)]


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@torch.inference_mode()
def test_mm_mxfp8_low_latency_cache_reload(tmp_path, autotuner, monkeypatch) -> None:
    """A reloaded autotune cache file (vLLM's legacy cache hit, no warm-up
    forward) selects the low-latency GEMM, also when the op's first lookup
    happens inside a CUDA graph capture."""
    import flashinfer

    calls = _record_mm_mxfp8_backends(monkeypatch)
    _warmup_tune(2048, torch.bfloat16)
    autotuner.save_configs(str(tmp_path / "cache.json"))
    # As in a new process.
    autotuner.clear_cache()
    vllm_flashinfer._mxfp8_low_latency_entries.clear()
    assert autotuner.load_configs(str(tmp_path / "cache.json"))
    operands, reference = _mxfp8_operands(1, 1024, 2048)
    # Compile the kernel outside the capture, without the op's lookup.
    flashinfer.mm_mxfp8(
        *operands, out_dtype=torch.bfloat16, backend="cutedsl_low_latency"
    )
    calls.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = _mm_mxfp8_op(operands)
    graph.replay()
    _check_close(output, reference)
    assert calls == [("cutedsl_low_latency", 1)]


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@torch.inference_mode()
def test_mm_mxfp8_low_latency_lookup_unavailable(autotuner, monkeypatch) -> None:
    """Without FlashInfer's private lookup names the op keeps cute-dsl."""
    from flashinfer.gemm import gemm_base

    calls = _record_mm_mxfp8_backends(monkeypatch)
    _warmup_tune(2048, torch.bfloat16)
    vllm_flashinfer._mxfp8_low_latency_lookup.cache_clear()
    monkeypatch.delattr(gemm_base, "_cutedsl_low_latency_blockscaled_gemm_runner")
    calls.clear()
    _mm_mxfp8_op(_mxfp8_operands(1, 1024, 2048)[0])
    assert calls == [("cute-dsl", 1)]
