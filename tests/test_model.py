"""Tests for the dictionary: solver, canonical form, sklearn API."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.decomposition import PCA

from tdl import (IdentityBackbone, TransformerDictionaryLearning, fit_dictionary,
                 fit_dictionary_dual)


def _low_rank_data(n=300, p=24, rank=5, seed=0):
    rng = np.random.default_rng(seed)
    basis = rng.standard_normal((rank, p))
    coefficients = rng.standard_normal((n, rank))
    return coefficients @ basis + 0.05 * rng.standard_normal((n, p))


def test_identity_backbone_recovers_pca():
    X = _low_rank_data()
    model = TransformerDictionaryLearning(n_components=3, backbone=IdentityBackbone()).fit(X)
    pca = PCA(n_components=3).fit(X)

    # Same subspace (projection matrices agree).
    assert np.allclose(model.A_ @ model.A_.T, pca.components_ @ pca.components_.T, atol=1e-6)
    # Same per-component explained variance.
    assert np.allclose(model.explained_variance_ratio_, pca.explained_variance_ratio_, atol=1e-6)
    assert np.allclose(model.singular_values_, pca.singular_values_, atol=1e-6)
    # Same reconstruction error, for the training data.
    assert np.allclose(model.reconstruct(X), pca.inverse_transform(pca.transform(X)), atol=1e-6)


def test_canonical_form():
    X = _low_rank_data()
    model = TransformerDictionaryLearning(n_components=4, backbone=IdentityBackbone()).fit(X)
    r = model.n_components

    assert model.B_.shape == (X.shape[1], r)
    assert model.A_.shape == (r, X.shape[1])
    assert np.allclose(model.components_, model.A_)
    # rows of A are orthonormal
    assert np.allclose(model.A_ @ model.A_.T, np.eye(r), atol=1e-8)
    # the variance carried by the atoms is ordered
    assert np.all(np.diff(model.explained_variance_) <= 1e-8)
    assert np.all(model.explained_variance_ratio_ >= 0)


def test_transform_inverse_transform_roundtrip():
    X = _low_rank_data()
    model = TransformerDictionaryLearning(n_components=4, backbone=IdentityBackbone()).fit(X)
    F = model.transform(X)
    assert F.shape == (len(X), 4)
    Xhat = model.inverse_transform(F)
    assert Xhat.shape == X.shape
    assert np.allclose(model.reconstruct(X), Xhat)
    assert model.reconstruction_error(X) < 0.5


def test_solver_is_globally_optimal():
    """The closed-form solution beats any rank-r point found by local search."""
    from scipy.optimize import minimize

    X = _low_rank_data(n=200, p=12, seed=3)
    H = X + 0.4 * np.tanh(X)  # nonlinear "backbone" map
    Xc = X - X.mean(axis=0)
    Hc = H - H.mean(axis=0)
    M, C = Hc.T @ Hc, Hc.T @ Xc
    XtX = float(np.sum(Xc * Xc))
    r = 3
    B, A, eigenvalues = fit_dictionary(M, C, r)

    def loss(B, A):
        G = B @ A
        return XtX - 2.0 * np.sum(G * C) + np.sum(G * (M @ G))

    best = loss(B, A)
    # loss accounting: XtX - sum of captured variances
    assert np.isclose(best, XtX - eigenvalues.sum(), atol=1e-6)

    # no random rank-r map around the optimum is better
    rng = np.random.default_rng(0)
    for scale in (1e-3, 1e-1, 1.0):
        for _ in range(30):
            B2 = B + scale * rng.standard_normal(B.shape)
            A2 = A + scale * rng.standard_normal(A.shape)
            assert loss(B2, A2) >= best - 1e-8 * XtX

    # multi-start local optimisation over (B, A) cannot improve on it
    def objective(theta):
        return loss(theta[: 12 * r].reshape(12, r), theta[12 * r:].reshape(r, 12))

    for seed in range(10):
        theta0 = np.random.default_rng(seed).standard_normal(12 * r + r * 12) * 0.3
        result = minimize(objective, theta0, method="BFGS", options={"maxiter": 500})
        assert result.fun >= best - 1e-5 * XtX


def test_full_rank_is_least_squares():
    X = _low_rank_data(n=120, p=10, rank=4)
    model = TransformerDictionaryLearning(n_components=10, backbone=IdentityBackbone()).fit(X)
    # with r = p the model reproduces the least-squares fit of X on T(X)
    assert np.allclose(model.reconstruct(X), X, atol=1e-6)
    assert np.isclose(model.explained_variance_ratio_.sum(), 1.0, atol=1e-8)


def test_linear_backbone_matches_pca():
    """With a linear invertible backbone the model still covers the signal."""
    X = _low_rank_data(seed=4)

    class LinearBackbone(IdentityBackbone):
        def reconstruct(self, X):
            return 2.0 * np.asarray(X, dtype=np.float64)

    model = TransformerDictionaryLearning(n_components=4, backbone=LinearBackbone()).fit(X)
    pca = PCA(n_components=4).fit(X)
    err_model = np.sqrt(np.mean((X - model.reconstruct(X)) ** 2))
    err_pca = np.sqrt(np.mean((X - pca.inverse_transform(pca.transform(X))) ** 2))
    assert np.isclose(err_model, err_pca, rtol=1e-4)


def test_already_fitted_backbone_is_reused():
    calls = {"n": 0}

    class CountingBackbone(IdentityBackbone):
        def fit(self, X, **kwargs):
            calls["n"] += 1
            return super().fit(X, **kwargs)

    X = _low_rank_data(n=100, p=12)
    backbone = CountingBackbone().fit(X)
    model = TransformerDictionaryLearning(n_components=2, backbone=backbone).fit(X)
    assert calls["n"] == 1
    assert model.backbone_ is backbone


def test_code_strategy_generation():
    X = _low_rank_data()
    model = TransformerDictionaryLearning(n_components=3, backbone=IdentityBackbone()).fit(X)
    samples = model.generate(7, strategy="code", random_state=0)
    assert samples.shape == (7, X.shape[1])
    assert np.isfinite(samples).all()


def test_errors():
    X = _low_rank_data(n=50, p=8)
    with pytest.raises(ValueError):
        fit_dictionary(np.eye(8), np.eye(8), n_components=0)
    model = TransformerDictionaryLearning(n_components=2, backbone=IdentityBackbone()).fit(X)
    with pytest.raises(ValueError):
        model.generate(2, strategy="nope")
    with pytest.raises(TypeError):
        model.generate_from_latent(np.zeros((2, 3)))


def test_dual_solver_matches_moments_solver():
    X = _low_rank_data(n=120, p=16, rank=6, seed=7)
    H = X + 0.3 * np.tanh(X)
    Xc = X - X.mean(axis=0)
    Hc = H - H.mean(axis=0)
    r = 4
    B1, A1, lam1 = fit_dictionary(Hc.T @ Hc, Hc.T @ Xc, r)
    B2, A2, lam2 = fit_dictionary_dual(Hc, Xc, r)
    assert np.allclose(B1 @ A1, B2 @ A2, atol=1e-5)
    assert np.allclose(A1 @ A1.T, A2 @ A2.T, atol=1e-8)
    assert np.allclose(lam1, lam2, rtol=1e-6)


def test_dual_solver_used_when_n_lt_p_and_gives_pca():
    """n < p: the least-squares fit is exact, so the dictionary is PCA of X."""
    X = _low_rank_data(n=30, p=80, rank=10, seed=11)

    class TanhBackbone(IdentityBackbone):           # any full-row-rank T(X)
        def reconstruct(self, X):
            return np.asarray(X, dtype=np.float64) + 0.5 * np.tanh(X)

    model = TransformerDictionaryLearning(n_components=4, backbone=TanhBackbone()).fit(X)
    pca = PCA(n_components=4).fit(X)
    assert np.allclose(model.A_ @ model.A_.T, pca.components_ @ pca.components_.T, atol=1e-5)
    assert np.isclose(model.explained_variance_ratio_.sum(), pca.explained_variance_ratio_.sum(),
                      rtol=1e-6)
