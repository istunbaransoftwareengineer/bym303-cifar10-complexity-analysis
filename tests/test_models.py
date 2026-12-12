import pytest
import torch

from models import MODEL_REGISTRY, build_model


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_forward_backward_shapes(name):
    torch.manual_seed(0)
    model = build_model(name)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)
    assert torch.isfinite(out).all()
    out.sum().backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_eval_is_deterministic(name):
    model = build_model(name).eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
