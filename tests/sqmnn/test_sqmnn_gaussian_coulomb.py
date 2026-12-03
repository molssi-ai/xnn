"""Coulomb integrals over one-center products of s and p Gaussians."""
import math

import numpy as np
import pytest
import torch

from xnn.sqmnn.models.gaussian_coulomb import (
    boys,
    hermite_integrals,
    one_center_products,
    point_charge_attraction,
    two_center_repulsion,
)

SHELL_A = ([2.5, 0.6, 0.18], [-0.19, 0.62, 0.55], [0.2, 0.56, 0.46])
SHELL_B = ([1.9, 0.5, 0.15], [-0.18, 0.6, 0.56], [0.21, 0.55, 0.44])


def _boys_quadrature(t, m):
    nodes, weights = np.polynomial.legendre.leggauss(400)
    u = 0.5 * (nodes + 1.0)
    return 0.5 * np.sum(weights * u ** (2 * m) * np.exp(-t * u * u))


@pytest.mark.parametrize("t", [0.0, 1e-9, 0.3, 2.0, 7.5, 11.999, 12.0, 12.001, 25.0, 60.0])
def test_boys_matches_quadrature(t):
    """Boys functions agree with Gauss-Legendre quadrature on both sides of the series limit."""
    got = boys(torch.tensor([t], dtype=torch.float64), 6)[0]
    for m in range(7):
        assert float(got[m]) == pytest.approx(_boys_quadrature(t, m), rel=2e-14)
    if t == 0.0:
        assert got.tolist() == pytest.approx([1.0 / (2 * m + 1) for m in range(7)], rel=1e-15)


def test_boys_derivatives():
    """Boys functions are differentiable twice (dF_m/dt = -F_(m+1))."""
    t = torch.tensor([0.05, 3.0, 11.5, 12.5, 40.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: boys(x, 4), (t,))
    assert torch.autograd.gradgradcheck(lambda x: boys(x, 4), (t,))


def _single_center(alpha, cs, cp, n_orb=4):
    def as_tensor(x):
        return torch.tensor([x], dtype=torch.float64)
    return one_center_products(as_tensor(alpha), as_tensor(cs), as_tensor(cp), n_orb)


def _moments(alpha, cs, cp):
    """<s|s> and <s|z|p_z> on one center from the primitive formulas."""
    a = np.asarray(alpha)
    ns = (2 * a / np.pi) ** 0.75 * np.asarray(cs)
    npz = (2 * a / np.pi) ** 0.75 * 2 * np.sqrt(a) * np.asarray(cp)
    p = a[:, None] + a[None, :]
    overlap = np.sum(np.outer(ns, ns) * (np.pi / p) ** 1.5)
    dipole = np.sum(np.outer(ns, npz) * (np.pi / p) ** 1.5 / (2 * p))
    return overlap, dipole


def test_s_attraction_and_repulsion_closed_forms():
    """Normalized s primitives give erf(sqrt(mu) R) / R for the attraction and repulsion."""
    a, b = 0.8, 0.35
    pa, Ea = _single_center([a], [1.0], [1.0], 1)
    pb, Eb = _single_center([b], [1.0], [1.0], 1)
    vec = torch.tensor([[0.3, -1.1, 2.0]], dtype=torch.float64)
    R = float(vec.norm())
    v = point_charge_attraction(pa, Ea, vec)[0, 0, 0]
    assert float(v) == pytest.approx(math.erf(math.sqrt(2 * a) * R) / R, rel=1e-13)
    w = two_center_repulsion(pa, Ea, pb, Eb, vec)[0, 0, 0, 0, 0]
    mu = (2 * a) * (2 * b) / (2 * a + 2 * b)
    assert float(w) == pytest.approx(math.erf(math.sqrt(mu) * R) / R, rel=1e-13)


def test_far_charge_sees_monopole_and_dipole():
    """Far from the center, (ss|1/r) is the overlap over R and (s p_z|1/r) the dipole field."""
    R = 60.0
    pa, Ea = _single_center(*SHELL_A)
    V = point_charge_attraction(pa, Ea, torch.tensor([[0.0, 0.0, R]], dtype=torch.float64))[0]
    overlap, dipole = _moments(*SHELL_A)
    assert float(V[0, 0]) == pytest.approx(overlap / R, rel=1e-13)
    assert float(V[0, 3]) == pytest.approx(-dipole / R ** 2, rel=1e-13)
    assert abs(float(V[0, 1])) < 1e-18 and abs(float(V[1, 2])) < 1e-18
    assert float(V[1, 1]) == pytest.approx(float(V[2, 2]), rel=1e-14)


def test_rotation_covariance():
    """Rotating the separation rotates the p indices of the integrals."""
    torch.manual_seed(0)
    pa, Ea = _single_center(*SHELL_A)
    pb, Eb = _single_center(*SHELL_B)
    vec = torch.tensor([[0.4, -0.9, 1.7]], dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    T = torch.eye(4, dtype=torch.float64)
    T[1:, 1:] = q
    W = two_center_repulsion(pa, Ea, pb, Eb, vec)[0]
    Wr = two_center_repulsion(pa, Ea, pb, Eb, vec @ q.T)[0]
    rotated = torch.einsum("ai,bj,ck,dl,ijkl->abcd", T, T, T, T, W)
    assert torch.allclose(Wr, rotated, rtol=0, atol=1e-13)
    V = point_charge_attraction(pa, Ea, vec)[0]
    Vr = point_charge_attraction(pa, Ea, vec @ q.T)[0]
    assert torch.allclose(Vr, T @ V @ T.T, rtol=0, atol=1e-13)


def test_symmetries_and_gradients():
    """Integrals are symmetric in each product and differentiable twice in the separation."""
    pa, Ea = _single_center(*SHELL_A)
    pb, Eb = _single_center(*SHELL_B)
    vec = torch.tensor([[0.4, -0.9, 1.7]], dtype=torch.float64, requires_grad=True)
    W = two_center_repulsion(pa, Ea, pb, Eb, vec)[0]
    assert torch.allclose(W, W.transpose(0, 1)) and torch.allclose(W, W.transpose(2, 3))
    swapped = two_center_repulsion(pb, Eb, pa, Ea, -vec)[0]
    assert torch.allclose(W, swapped.permute(2, 3, 0, 1), rtol=0, atol=1e-13)

    def fn(v):
        return two_center_repulsion(pa, Ea, pb, Eb, v), point_charge_attraction(pa, Ea, v)
    assert torch.autograd.gradcheck(fn, (vec,))
    assert torch.autograd.gradgradcheck(fn, (vec,))


def test_hermite_order_zero_is_boys():
    """R_000 equals F_0(alpha R^2) and R_100 equals -2 alpha x F_1."""
    alpha = torch.tensor([0.7], dtype=torch.float64)
    vec = torch.tensor([[1.0, 2.0, -0.5]], dtype=torch.float64)
    r = hermite_integrals(alpha, vec, 2)
    f = boys(alpha * 5.25, 1)
    assert r.shape == (1, 10)
    assert torch.allclose(r[..., 0], f[..., 0], rtol=1e-15, atol=0)
    assert torch.allclose(r[..., 1], -2 * alpha * f[..., 1], rtol=1e-15, atol=0)


def test_tabulated_boys_path_of_torchscript(monkeypatch):
    """The Boys values of the constants' table (the TorchScript path) give the integrals and nearly the
    derivatives of the differentiable Boys functions."""
    g = torch.Generator().manual_seed(3)
    alpha = 0.3 + torch.rand(4, 3, generator=g, dtype=torch.float64)
    cs, cp = torch.randn(4, 3, generator=g, dtype=torch.float64), torch.randn(4, 3, generator=g, dtype=torch.float64)
    p, C = one_center_products(alpha, cs, cp, 4)
    vec = (2.0 * torch.randn(4, 3, generator=g, dtype=torch.float64)).requires_grad_()

    def integrals():
        out = two_center_repulsion(p, C, p.flip(0), C.flip(0), vec).sum() + point_charge_attraction(p, C, vec).sum()
        return out, torch.autograd.grad(out, vec)[0]
    e_ref, g_ref = integrals()
    monkeypatch.setattr(torch.jit, "is_scripting", lambda: True)
    e_tab, g_tab = integrals()
    assert float(e_tab) == pytest.approx(float(e_ref), rel=1e-15)
    assert torch.allclose(g_tab, g_ref, rtol=1e-12, atol=1e-14)
