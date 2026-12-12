"""The analytical cost model must match hand-computed values."""
import pytest
import torch.nn as nn

from complexity import count_params, profile_model, theoretical_train_memory_mb
from models import MODEL_REGISTRY, build_model


def test_single_conv_macs_and_params():
    m = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1))
    p = profile_model(m)
    assert p["macs_per_sample"] == 32 * 32 * 8 * 3 * 9  # H*W*C_out*C_in*k^2
    assert p["params"] == 8 * 3 * 9 + 8
    assert p["macs_dwconv"] == 0


def test_depthwise_conv_is_cheaper_by_c_in():
    dense = profile_model(nn.Sequential(nn.Conv2d(3, 8, 1), nn.Conv2d(8, 8, 3, padding=1)))
    dw = profile_model(nn.Sequential(nn.Conv2d(3, 8, 1), nn.Conv2d(8, 8, 3, padding=1, groups=8)))
    first = 32 * 32 * 8 * 3
    assert dense["macs_per_sample"] - first == 32 * 32 * 8 * 8 * 9
    assert dw["macs_dwconv"] == 32 * 32 * 8 * 1 * 9
    assert (dense["macs_per_sample"] - first) / dw["macs_dwconv"] == 8  # factor C_in


def test_linear_macs():
    p = profile_model(nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10)))
    assert p["macs_per_sample"] == 3072 * 10
    assert p["macs_linear"] == 3072 * 10


# values reported in the paper (Table I / results/model_complexity.csv)
PAPER = {
    "MLP": (3_809_034, 3_803_648, 5_386, 4),
    "SmallCNN": (545_098, 6_128_896, 114_954, 4),
    "MediumCNN": (1_148_874, 152_766_976, 717_066, 7),
    "MobileNetV2": (2_296_922, 91_154_944, 3_520_522, 58),
    "ResNet18": (11_173_962, 555_422_720, 1_417_226, 21),
}


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_models_match_paper_table(name):
    p = profile_model(build_model(name))
    params, macs, acts, layers = PAPER[name]
    assert p["params"] == params == count_params(build_model(name))
    assert p["macs_per_sample"] == macs
    assert p["activations_per_sample"] == acts
    assert p["weight_layers"] == layers


def test_memory_model():
    # weights + grads + momentum in fp32 = 12 bytes per parameter
    assert theoretical_train_memory_mb(2**20, 0, 128) == pytest.approx(12.0)
    # activations: B * A * 2 bytes (bf16)
    assert theoretical_train_memory_mb(0, 2**19, 2) == pytest.approx(2.0)
