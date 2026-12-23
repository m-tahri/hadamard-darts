import torch

from hadamard_darts.lift import discretize, entropy, lift, retract, riemannian_grad, sphere_init


def test_sphere_init_is_unit_norm():
    z = sphere_init(num_edges=4, num_ops=7, generator=torch.Generator().manual_seed(0))
    norms = z.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_lift_is_on_simplex():
    z = sphere_init(num_edges=5, num_ops=4, generator=torch.Generator().manual_seed(1))
    p = lift(z)
    assert torch.all(p >= 0)
    assert torch.allclose(p.sum(dim=-1), torch.ones(5), atol=1e-6)


def test_riemannian_grad_is_tangent():
    z = sphere_init(num_edges=3, num_ops=5, generator=torch.Generator().manual_seed(2))
    grad_p = torch.randn(3, 5)
    rgrad = riemannian_grad(z, grad_p)
    radial_component = (rgrad * z).sum(dim=-1)
    assert torch.allclose(radial_component, torch.zeros(3), atol=1e-6)


def test_retract_stays_on_sphere():
    z = sphere_init(num_edges=6, num_ops=3, generator=torch.Generator().manual_seed(3))
    grad_p = torch.randn(6, 3)
    rgrad = riemannian_grad(z, grad_p)
    z_next = retract(z, rgrad, lr=0.1)
    norms = z_next.norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-6)


def test_discretize_picks_argmax_operation():
    z = torch.tensor([[0.1, 0.9, 0.1]])
    assert discretize(z).item() == 1


def test_entropy_zero_for_one_hot_distribution():
    p = torch.tensor([[1.0, 0.0, 0.0]])
    assert entropy(p).item() == 0.0


def test_entropy_matches_closed_form_for_uniform_distribution():
    k = 4
    p = torch.full((1, k), 1.0 / k)
    expected = torch.log(torch.tensor(float(k)))
    assert torch.allclose(entropy(p), expected, atol=1e-6)
