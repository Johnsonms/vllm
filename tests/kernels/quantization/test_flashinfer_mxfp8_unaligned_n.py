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


def _record_mm_mxfp8_backends(monkeypatch) -> list[tuple[str, int]]:
    """Patch flashinfer.mm_mxfp8 to record (backend, M) of each call."""
    import flashinfer

    calls: list[tuple[str, int]] = []
    mm_mxfp8 = flashinfer.mm_mxfp8

    def recording_mm_mxfp8(a, *args, backend, **kwargs):
        calls.append((backend, a.shape[0]))
        return mm_mxfp8(a, *args, backend=backend, **kwargs)

    monkeypatch.setattr(flashinfer, "mm_mxfp8", recording_mm_mxfp8)
    monkeypatch.setattr(vllm_flashinfer, "_mxfp8_low_latency_tuned", set())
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


def _mm_mxfp8_op(operands) -> torch.Tensor:
    return torch.ops.vllm.mm_mxfp8(
        *operands, torch.bfloat16, backend="cute-dsl", low_latency_small_m=True
    )


def _check_close(output: torch.Tensor, reference: torch.Tensor) -> None:
    error = (output.float() - reference).pow(2).mean().sqrt()
    assert error / reference.pow(2).mean().sqrt() < 1e-2


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@pytest.mark.parametrize(
    "m,k,tuned,backend",
    [
        (1, 2048, True, "cutedsl_low_latency"),
        (8, 4096, True, "cutedsl_low_latency"),
        (16, 2048, True, "cute-dsl"),
        (1, 512, True, "cute-dsl"),
        (1, 2048, False, "cute-dsl"),  # never tuned: keep cute-dsl
    ],
)
@torch.inference_mode()
def test_mm_mxfp8_low_latency_small_m(
    m: int, k: int, tuned: bool, backend: str, monkeypatch
) -> None:
    """M <= 8, K >= 2048 runs the low-latency GEMM once it is tuned."""
    calls = _record_mm_mxfp8_backends(monkeypatch)
    if tuned:
        vllm_flashinfer._mxfp8_low_latency_tuned.add((k, 1024))
    operands, reference = _mxfp8_operands(m, 1024, k)
    _check_close(_mm_mxfp8_op(operands), reference)
    assert calls == [(backend, m)]


@pytest.mark.skipif(not has_flashinfer_cutedsl(), reason="requires FlashInfer CuTe-DSL")
@pytest.mark.parametrize("m", [16, 256])
@torch.inference_mode()
def test_mm_mxfp8_low_latency_warmup_tuning(m: int, monkeypatch) -> None:
    """Autotuning at M > 8 also tunes the low-latency GEMM on 8 rows."""
    calls = _record_mm_mxfp8_backends(monkeypatch)
    operands, reference = _mxfp8_operands(m, 1024, 2048)
    with vllm_flashinfer.autotune(True, tuning_buckets=(m,)):
        output = _mm_mxfp8_op(operands)
    assert calls == [("cutedsl_low_latency", 8), ("cute-dsl", m)]
    _check_close(output, reference)
    calls.clear()
    torch.testing.assert_close(_mm_mxfp8_op(operands), output, rtol=0, atol=0)
    small_operands, small_reference = _mxfp8_operands(1, 1024, 2048)
    _check_close(_mm_mxfp8_op(small_operands), small_reference)
    assert calls == [("cute-dsl", m), ("cutedsl_low_latency", 1)]
