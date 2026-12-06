# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda()
    and (
        current_platform.is_device_capability_family(100)
        or current_platform.is_device_capability_family(110)
    )
):
    pytest.skip(
        reason="GDN CuteDSL prefill requires CUDA SM10x or SM11x.",
        allow_module_level=True,
    )

from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (  # noqa: E402
    chunk_gated_delta_rule_cutedsl,
    prepare_metadata_cutedsl,
)
from vllm.third_party.flash_linear_attention.ops import (  # noqa: E402
    chunk_gated_delta_rule,
)
from vllm.third_party.flash_linear_attention.ops.index import (  # noqa: E402
    prepare_chunk_indices,
    prepare_chunk_offsets,
)


# 160 v-heads exceeds the SM count of current GPUs (B200: 148, Thor: 20).
@pytest.mark.parametrize("num_v_heads", [8, 160])
@pytest.mark.parametrize("num_seqs", [1, 5, 257])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_correctness(
    num_seqs: int, state_dtype: torch.dtype, num_v_heads: int
):
    rng_cpu = torch.Generator("cpu").manual_seed(1234)
    rng = torch.Generator("cuda").manual_seed(2345)

    seq_lens = torch.randint(1, 130, (num_seqs,), dtype=torch.int32, generator=rng_cpu)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = seq_lens.to(device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())

    num_k_heads = 4
    head_k_dim = 128
    head_v_dim = 128
    dtype = torch.bfloat16

    q = torch.randn(
        1,
        total_tokens,
        num_k_heads,
        head_k_dim,
        device="cuda",
        dtype=dtype,
        generator=rng,
    )
    k = torch.randn_like(q, generator=rng)
    v = torch.randn(
        1,
        total_tokens,
        num_v_heads,
        head_v_dim,
        device="cuda",
        dtype=dtype,
        generator=rng,
    )
    q = F.normalize(q.float(), p=2, dim=-1).to(dtype)
    k = F.normalize(k.float(), p=2, dim=-1).to(dtype)
    a = torch.randn(
        1, total_tokens, num_v_heads, device="cuda", dtype=dtype, generator=rng
    )
    b = torch.randn(
        1, total_tokens, num_v_heads, device="cuda", dtype=dtype, generator=rng
    )
    # Match upstream FLA GatedDeltaNet synthetic initialization:
    # https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltanet.py
    A = torch.empty(num_v_heads, device="cuda", dtype=torch.float32).uniform_(
        0, 16, generator=rng
    )
    A_log = torch.log(A)
    dt = torch.exp(
        torch.rand(num_v_heads, device="cuda", dtype=torch.float32, generator=rng)
        * (math.log(0.1) - math.log(0.001))
        + math.log(0.001)
    )
    dt = torch.clamp(dt, min=1e-4)
    dt_bias = dt + torch.log(-torch.expm1(-dt))
    g = -A_log.exp().view(1, 1, num_v_heads) * F.softplus(
        a.float() + dt_bias.view(1, 1, num_v_heads)
    )
    beta = torch.sigmoid(b.float())
    initial_state = (
        torch.randn(
            num_seqs,
            num_v_heads,
            head_v_dim,
            head_k_dim,
            device="cuda",
            dtype=state_dtype,
            generator=rng,
        )
        * 0.05
    )

    # check metadata kernel
    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    torch.accelerator.synchronize()

    expected_indices = prepare_chunk_indices(cu_seqlens, 64)
    expected_offsets = prepare_chunk_offsets(cu_seqlens, 64)
    total_chunks = int(expected_offsets[-1].item())

    torch.testing.assert_close(chunk_offsets, expected_offsets.to(torch.int32))
    torch.testing.assert_close(
        chunk_indices[:total_chunks],
        expected_indices,
    )

    ref_o, ref_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )
    actual_core_attn_out = torch.empty(
        total_tokens,
        num_v_heads,
        head_v_dim,
        device="cuda",
        dtype=dtype,
    )
    actual_o, actual_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        core_attn_out=actual_core_attn_out,
    )
    torch.accelerator.synchronize()

    # check main kernel
    o_error = (actual_o.float() - ref_o.float()).abs()
    state_error = (
        actual_state.float() - ref_state.to(actual_state.dtype).float()
    ).abs()
    assert o_error.max().item() < 2e-3
    assert o_error.mean().item() < 6e-5
    assert state_error.max().item() < 2e-2
    assert state_error.mean().item() < 6e-4
    core_attn_out_error = (
        actual_core_attn_out.float() - actual_o.squeeze(0).float()
    ).abs()
    assert core_attn_out_error.max().item() == 0

    # check main kernel when core_attn_out is not passed
    no_buffer_o, no_buffer_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    torch.accelerator.synchronize()

    no_buffer_o_error = (no_buffer_o.float() - ref_o.float()).abs()
    no_buffer_state_error = (
        no_buffer_state.float() - ref_state.to(no_buffer_state.dtype).float()
    ).abs()
    buffer_o_error = (no_buffer_o.float() - actual_o.float()).abs()
    buffer_state_error = (
        no_buffer_state.float() - actual_state.to(no_buffer_state.dtype).float()
    ).abs()
    assert no_buffer_o_error.max().item() < 2e-3
    assert no_buffer_o_error.mean().item() < 6e-5
    assert no_buffer_state_error.max().item() < 2e-2
    assert no_buffer_state_error.mean().item() < 6e-4
    assert buffer_o_error.max().item() == 0
    assert buffer_state_error.max().item() == 0


def test_gdn_chunk_cutedsl_correlated_keys_stability():
    """Cover a KKT block where three BF16 Newton rounds diverge."""
    total_tokens = 64
    num_k_heads = 4
    num_v_heads = 8
    head_dim = 128
    rng = torch.Generator("cuda").manual_seed(3456)

    q = torch.zeros(
        1,
        total_tokens,
        num_k_heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k = torch.zeros_like(q)
    q[..., 0] = 1
    k[..., 0] = 1
    v = torch.randn(
        1,
        total_tokens,
        num_v_heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
        generator=rng,
    )
    g = torch.zeros(
        1,
        total_tokens,
        num_v_heads,
        device="cuda",
        dtype=torch.float32,
    )
    beta = torch.full_like(g, 0.9)
    initial_state = torch.zeros(
        1,
        num_v_heads,
        head_dim,
        head_dim,
        device="cuda",
        dtype=torch.float32,
    )
    cu_seqlens = torch.tensor([0, total_tokens], device="cuda", dtype=torch.int32)
    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)

    ref_o, ref_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
    )
    actual_o, actual_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    torch.accelerator.synchronize()

    assert torch.isfinite(actual_o).all()
    assert torch.isfinite(actual_state).all()
    output_error = (actual_o.float() - ref_o.float()).abs()
    state_error = (
        actual_state.float() - ref_state.to(actual_state.dtype).float()
    ).abs()
    assert output_error.max().item() < 1e-1
    assert output_error.mean().item() < 2e-3
    assert state_error.max().item() < 2e-1
    assert state_error.mean().item() < 6e-4


@pytest.mark.parametrize("num_v_heads", [8, 32])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gdn_chunk_cutedsl_checkpoints(num_v_heads: int, state_dtype: torch.dtype):
    """Prefix-cache checkpoints match the Triton/FLA kernel's."""
    rng = torch.Generator("cuda").manual_seed(5678)
    # Varlen rows with offsets mid-sequence, on the first and last inner chunk
    # boundaries, at the end of the sequence or past it (not stored), off a
    # chunk boundary (not stored) and 0 (no checkpoint).
    seq_lens = [512, 1000, 64, 130, 700, 257, 65, 300, 1024]
    offsets = [256, 960, 64, 128, 64, 256, 0, 100, 1024]
    stored = [True, True, False, True, True, True, False, False, False]
    num_seqs = len(seq_lens)
    cu_seqlens = torch.zeros(num_seqs + 1, device="cuda", dtype=torch.int32)
    cu_seqlens[1:] = torch.tensor(seq_lens, device="cuda").cumsum(0)
    total_tokens = int(cu_seqlens[-1].item())
    num_k_heads, head_dim, dtype = 4, 128, torch.bfloat16

    def randn(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype, generator=rng)

    q = F.normalize(randn(1, total_tokens, num_k_heads, head_dim).float(), dim=-1)
    k = F.normalize(randn(1, total_tokens, num_k_heads, head_dim).float(), dim=-1)
    q, k = q.to(dtype), k.to(dtype)
    v = randn(1, total_tokens, num_v_heads, head_dim)
    g = -F.softplus(randn(1, total_tokens, num_v_heads).float()) * 0.2
    beta = torch.sigmoid(randn(1, total_tokens, num_v_heads).float())
    initial_state = (
        torch.randn(
            num_seqs,
            num_v_heads,
            head_dim,
            head_dim,
            device="cuda",
            dtype=state_dtype,
            generator=rng,
        )
        * 0.05
    )
    checkpoint_offsets = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    sentinel = torch.full(
        (num_seqs, num_v_heads, head_dim, head_dim),
        7.0,
        device="cuda",
        dtype=state_dtype,
    )

    ref_checkpoints = sentinel.clone()
    ref_o, ref_state = chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        checkpoint_state=ref_checkpoints,
        checkpoint_offsets=checkpoint_offsets,
    )

    chunk_indices, chunk_offsets = prepare_metadata_cutedsl(cu_seqlens, total_tokens)
    plain_o, plain_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    checkpoints = sentinel.clone()
    actual_o, actual_state = chunk_gated_delta_rule_cutedsl(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoints,
        checkpoint_offsets=checkpoint_offsets,
    )
    torch.accelerator.synchronize()

    # Storing checkpoints leaves the output and final state bit-identical.
    assert torch.equal(actual_o, plain_o)
    assert torch.equal(actual_state, plain_state)
    assert (actual_o.float() - ref_o.float()).abs().max().item() < 2e-3

    for n, is_stored in enumerate(stored):
        if not is_stored:
            # The row is left untouched, as by the Triton/FLA kernel.
            assert torch.equal(checkpoints[n], sentinel[n])
            assert torch.equal(ref_checkpoints[n], sentinel[n])
            continue
        # The checkpoint equals the final state of the truncated prefix.
        start = int(cu_seqlens[n].item())
        end = start + offsets[n]
        _, prefix_state = chunk_gated_delta_rule(
            q=q[:, start:end],
            k=k[:, start:end],
            v=v[:, start:end],
            g=g[:, start:end],
            beta=beta[:, start:end],
            initial_state=initial_state[n : n + 1],
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
        )
        for ref in (ref_checkpoints[n], prefix_state[0].to(state_dtype)):
            error = (checkpoints[n].float() - ref.float()).abs()
            assert error.max().item() < 2e-2
            assert error.mean().item() < 6e-4
