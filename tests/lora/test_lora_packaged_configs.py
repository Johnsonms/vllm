# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Packaged dense LoRA shrink / expand configs: lookup and fallbacks."""

import json

import pytest

import vllm.lora.ops.triton_ops.utils as lora_utils
from vllm import envs

GPU = "NVIDIA H100 80GB HBM3"
TUNED = {
    "block_m": 16,
    "block_n": 16,
    "block_k": 64,
    "split_k": 128,
    "num_warps": 2,
    "num_ctas": 1,
    "group_size_m": 8,
    "num_stages": 1,
    "max_nreg": None,
}


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    # Config lookup only: no GPU state to clean up.
    return False


def _clear():
    lora_utils.load_lora_op_config.cache_clear()
    lora_utils._load_packaged_lora_op_config.cache_clear()
    lora_utils.get_lora_op_configs.cache_clear()


@pytest.fixture
def packaged(monkeypatch, tmp_path):
    # config_data[max_loras][num_slices][m][k][n]
    data = {"2": {"3": {"1": {"4096": {"16": TUNED}}, "64": {"4096": {"16": TUNED}}}}}
    (tmp_path / "NVIDIA_H100_80GB_HBM3_SHRINK.json").write_text(json.dumps(data))
    monkeypatch.setattr(lora_utils, "_PACKAGED_LORA_CONFIG_DIR", tmp_path)
    monkeypatch.setattr(
        lora_utils.current_platform, "get_device_name", lambda *a, **k: GPU
    )
    monkeypatch.delenv("VLLM_TUNED_CONFIG_FOLDER", raising=False)
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", None, raising=False)
    monkeypatch.setattr(lora_utils, "is_batch_invariant", False)
    _clear()
    yield tmp_path
    _clear()


def _shrink(max_loras=2, batch=1, hidden_size=4096, rank=16, num_slices=3):
    return lora_utils.get_lora_op_configs(
        "shrink",
        max_loras=max_loras,
        batch=batch,
        hidden_size=hidden_size,
        rank=rank,
        num_slices=num_slices,
    )


def _default(**kw):
    # The built-in default: what the lookup returns with no packaged file.
    lora_utils._load_packaged_lora_op_config.cache_clear()
    lora_utils.get_lora_op_configs.cache_clear()
    saved = lora_utils._PACKAGED_LORA_CONFIG_DIR
    lora_utils._PACKAGED_LORA_CONFIG_DIR = saved / "missing"
    try:
        return _shrink(**kw)
    finally:
        lora_utils._PACKAGED_LORA_CONFIG_DIR = saved
        _clear()


def test_exact_shape_uses_packaged_config(packaged):
    assert _shrink() == TUNED
    # m and max_loras use the nearest tuned key, as user configs do.
    assert _shrink(batch=48, max_loras=3) == TUNED


@pytest.mark.parametrize(
    "kw",
    [dict(hidden_size=5120), dict(rank=32), dict(num_slices=2)],
    ids=["other-hidden-size", "other-rank", "other-num-slices"],
)
def test_untuned_shape_keeps_default(packaged, kw):
    got = _shrink(**kw)
    assert got != TUNED
    assert got == _default(**kw)


def test_batch_invariant_keeps_default(packaged, monkeypatch):
    monkeypatch.setattr(lora_utils, "is_batch_invariant", True)
    _clear()
    assert _shrink() != TUNED


def test_user_folder_takes_precedence(packaged, monkeypatch, tmp_path_factory):
    user = tmp_path_factory.mktemp("user")
    mine = dict(TUNED, block_k=256, split_k=8)
    data = {"2": {"3": {"1": {"4096": {"16": mine}}}}}
    (user / "NVIDIA_H100_80GB_HBM3_SHRINK.json").write_text(json.dumps(data))
    monkeypatch.setattr(envs, "VLLM_TUNED_CONFIG_FOLDER", str(user), raising=False)
    _clear()
    assert _shrink() == mine


def test_no_packaged_file_keeps_default(packaged, monkeypatch):
    monkeypatch.setattr(
        lora_utils.current_platform, "get_device_name", lambda *a, **k: "Other GPU"
    )
    _clear()
    assert _shrink() != TUNED


@pytest.mark.parametrize(
    "path",
    sorted(lora_utils._PACKAGED_LORA_CONFIG_DIR.glob("*.json")),
    ids=lambda p: p.name,
)
def test_shipped_files_are_well_formed(path):
    required = {"block_m", "block_n", "block_k", "num_warps", "num_ctas", "num_stages"}
    data = json.loads(path.read_text())
    n_entries = 0
    for by_slices in data.values():
        for by_m in by_slices.values():
            for by_k in by_m.values():
                for by_n in by_k.values():
                    for cfg in by_n.values():
                        assert required <= cfg.keys(), cfg
                        if "SHRINK" in path.name:
                            assert cfg["split_k"] >= 1
                        n_entries += 1
    assert n_entries > 0
