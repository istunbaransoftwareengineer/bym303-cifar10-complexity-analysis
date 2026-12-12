import torch

from data import MEAN, STD, augment, normalize, stratified_subset

Y = torch.arange(10).repeat_interleave(100)  # 10 balanced classes, 1000 labels


def test_stratified_subset_is_balanced_and_unique():
    idx = stratified_subset(Y, 0.25, seed=0)
    assert len(idx) == 250
    assert len(torch.unique(idx)) == 250
    counts = torch.bincount(Y[idx], minlength=10)
    assert (counts == 25).all()


def test_stratified_subset_depends_only_on_seed():
    a, b = stratified_subset(Y, 0.1, 1), stratified_subset(Y, 0.1, 1)
    c = stratified_subset(Y, 0.1, 2)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


def test_full_fraction_returns_everything():
    assert torch.equal(stratified_subset(Y, 1.0, 0), torch.arange(1000))


def test_augment_keeps_shape_and_pixels():
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(1, 256, (16, 3, 32, 32), dtype=torch.uint8)
    out = augment(x, gen)
    assert out.shape == x.shape and out.dtype == torch.uint8
    # crop with zero padding + flip: every output value is an input value or padding (0)
    allowed = set(torch.unique(x).tolist()) | {0}
    assert set(torch.unique(out).tolist()) <= allowed


def test_normalize_inverts_channel_statistics():
    mean = (MEAN.view(1, 3, 1, 1) * 255).round().to(torch.uint8).expand(1, 3, 8, 8).contiguous()
    out = normalize(mean)
    assert out.abs().max() < 0.01
    assert normalize(torch.full((1, 3, 1, 1), 255, dtype=torch.uint8)).squeeze().allclose(
        (1 - MEAN.flatten()) / STD.flatten())
