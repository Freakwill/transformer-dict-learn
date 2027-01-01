"""Dictionary learning with an attention-based encoder.

Model
-----
A linear decoder is a dictionary: with ``r`` atoms ``a_1, ..., a_r`` in ``R^p``
(the rows of ``A``, i.e. the columns of the dictionary ``D = A^T``) a signal is
approximated by a linear combination of atoms,

    x  ~  sum_i z_i a_i = D z,            z in R^r,

and the codes are produced by a **nonlinear encoder built on an attention model**
``T`` (a Transformer autoencoder, trained by reconstruction error):

    z = f(T(x)) = (T(x) - mu_T) B,        B: p x r,  A: r x p,

so that

    x  ~  mu_x + (T(x) - mu_T) B A,       x ~ sum_i a_i f_i(T(x)).

``f_i(T(x)) = b_i . (T(x) - mu_T)`` is the coefficient of atom ``i``.  Compared
with PCA (orthogonal atoms) or NMF (nonnegative atoms) this dictionary is
decoded linearly from the reconstruction ``T(x)`` of a Transformer; with
``T = identity`` the model is exactly PCA.

Fitting (closed form)
---------------------
``T`` is fitted first (unsupervised reconstruction training).  With ``H = T(X)``
the dictionary and the codes solve the reduced-rank least-squares problem

    min_{B, A} ||X - H B A||_F^2,   rank(B A) <= r,

which has a global closed-form solution: (i) the least-squares map
``G = (H^T H)^{-1} H^T X`` and (ii) the rank-``r`` truncation of the fitted
values ``X_fit = H G``.  The right singular vectors of ``X_fit`` are the
eigenvectors of ``C^T M^{-1} C`` with ``M = H^T H`` and ``C = H^T X``, so for
``n >= p`` only ``p x p`` moments are needed, never an ``n x p`` eigenproblem;
for ``n < p`` the same solution is computed in the sample space
(:func:`fit_dictionary_dual`).

Note: when ``n < p`` the least-squares step interpolates ``X`` exactly
(``X_fit = X`` as long as ``H`` has full row rank), so the dictionary collapses
to PCA of ``X``.  ``T`` can only change the dictionary when ``n > p``.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from .backbone import IdentityBackbone, TransformerAutoencoder


def _as_2d(X) -> np.ndarray:
    """Coerce ``X`` (n, p) or (n, h, w) into a float64 matrix."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 3:
        X = X.reshape(len(X), -1)
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array or a batch of images, got shape {X.shape}")
    return X


def _solve_spd(M: np.ndarray, R: np.ndarray, ridge: float = 1e-8) -> np.ndarray:
    """Solve ``M X = R`` for a symmetric positive semi-definite ``M``."""
    p = M.shape[0]
    scale = max(float(np.trace(M)) / p, 1e-12)
    try:
        return np.linalg.solve(M + ridge * scale * np.eye(p), R)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(M) @ R


def fit_dictionary(M: np.ndarray, C: np.ndarray, n_components: int,
                   ridge: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form solver for ``min_{B, A} ||X - H B A||_F^2`` (squared loss).

    Arguments:
        M: (p, p) moment ``H^T H`` of the encoder representation ``H = T(X)``.
        C: (p, p) moment ``H^T X``.
        n_components: number of atoms ``r`` (the rank of ``B A``).
        ridge: relative ridge for the ``p x p`` linear system.

    Returns:
        ``(B, dictionary, eigenvalues)``: ``B`` (p, r), the dictionary atoms as
        the rows of ``A``, shape (r, p) and orthonormal, and ``eigenvalues`` (r,)
        in decreasing order, the squared singular values of the fitted values
        ``H B A`` (the variance carried by each atom).
    """
    p = M.shape[0]
    r = int(n_components)
    if not 1 <= r <= p:
        raise ValueError(f"n_components must be in [1, {p}], got {r}")

    # (i) least-squares regression of X on H, and the fitted-value Gram matrix
    #     X_fit^T X_fit = C^T M^{-1} C.
    G = _solve_spd(M, C, ridge)
    fitted_gram = C.T @ G
    fitted_gram = 0.5 * (fitted_gram + fitted_gram.T)

    # (ii) rank-r truncation of the fitted values: their right singular vectors
    #      are the leading eigenvectors of X_fit^T X_fit.
    eigenvalues, eigenvectors = np.linalg.eigh(fitted_gram)
    order = np.argsort(eigenvalues)[::-1][:r]
    V = eigenvectors[:, order]
    A = V.T.copy()
    B = G @ V
    return B, A, eigenvalues[order].copy()


def fit_dictionary_dual(H: np.ndarray, X: np.ndarray, n_components: int,
                        ridge: float = 1e-8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same solver as :func:`fit_dictionary`, for ``n < p`` (data matrices instead of moments).

    Inside the sample space: ``X_fit = H (H^T H)^+ X = H H^T (H H^T)^{-1} X`` and the
    least-squares map is ``H^+ = H^T (H H^T)^{-1}``, so no ``p x p`` matrix is formed.

    Arguments:
        H: (n, p) encoder representations ``T(X)``, centred.
        X: (n, p) data, centred.
        n_components: number of atoms ``r``.
        ridge: relative ridge for the ``n x n`` linear system.

    Returns:
        ``(B, A, eigenvalues)`` as in :func:`fit_dictionary`.
    """
    n, p = X.shape
    r = int(n_components)
    if not 1 <= r <= p:
        raise ValueError(f"n_components must be in [1, {p}], got {r}")
    Gram = H @ H.T                              # (n, n)
    Z = _solve_spd(Gram, H, ridge)              # (HH^T)^{-1} H, so H^+ = Z^T
    # X_fit = (H H^+) X: apply the n x n projector first, never form a p x p matrix
    X_fit = (H @ Z.T) @ X                       # (n, p), the least-squares fitted values
    U, s, Vt = np.linalg.svd(X_fit, full_matrices=False)
    A = Vt[:r].copy()                           # orthonormal atoms (rows)
    B = Z.T @ (X @ Vt[:r].T)                    # H^+ (X V_r), shape (p, r)
    eigenvalues = np.zeros(r)
    eigenvalues[: len(s[:r])] = s[:r] ** 2
    return B, A, eigenvalues


class TransformerDictionaryLearning(TransformerMixin, BaseEstimator):
    """Dictionary learning whose codes come from an attention model ``T``.

    ``transform`` maps ``x`` to the ``r`` atom coefficients
    ``z = (T(x) - mu_T) B`` and ``inverse_transform`` decodes them with the
    dictionary ``z A + mu_x``, so ``reconstruct(x) = z A ~ T(x) B A``,
    i.e. ``x ~ sum_i a_i z_i`` with the atoms ``a_i`` being the rows of ``A``.

    Arguments:
        n_components: number of atoms ``r`` (the rank of the decoder ``B A``).
        backbone: object implementing ``fit``/``reconstruct``/``encode``/
            ``decode``; defaults to a fresh :class:`TransformerAutoencoder`
            that is fitted on the training data.  Pass an already fitted
            backbone to reuse it, or ``IdentityBackbone()`` to obtain PCA.
        center: subtract the means of ``X`` and ``T(X)`` (recommended).
        ridge: relative ridge of the small ``p x p`` linear systems.

    Attributes:
        components_: (r, p) the dictionary, one row per atom (``A``).
        A_: alias of ``components_`` (notation of the paper).
        B_: (p, r) atom directions in the ``T(x)`` space (the code map).
        mean_x_, mean_h_: centring vectors of ``X`` and ``T(X)``.
        singular_values_: (r,) singular values of the fitted rank-``r`` values.
        explained_variance_: (r,) variance of ``X`` carried by each atom.
        explained_variance_ratio_: (r,) its ratio to the total variance of ``X``
            (sum it for the cumulative figure, as with PCA).
    """

    def __init__(self, n_components: int = 4, backbone=None, center: bool = True,
                 ridge: float = 1e-8) -> None:
        self.n_components = n_components
        self.backbone = backbone
        self.center = center
        self.ridge = ridge

    # -- helpers --------------------------------------------------------------
    def _fitted_backbone(self):
        check_is_fitted(self, "B_")
        return self.backbone_

    # -- sklearn API ----------------------------------------------------------
    def fit(self, X, y=None, **backbone_kwargs) -> "TransformerDictionaryLearning":
        """Fit ``T`` (if it is not fitted yet) and then the dictionary.

        Arguments:
            X: (n, p) data matrix or (n, h, w) batch of grayscale images.
            y: ignored, kept for sklearn compatibility.
            **backbone_kwargs: forwarded to ``backbone.fit`` (e.g. ``epochs``,
                ``batch_size``, ``lr``, ``device``) when the backbone still
                needs training.
        """
        X = _as_2d(X)
        n_samples, p = X.shape
        self.n_features_in_ = p

        backbone = self.backbone
        if backbone is None:
            side = int(round(p ** 0.5))
            if side * side != p:
                raise ValueError("a default backbone needs square images; pass `backbone=`")
            backbone = TransformerAutoencoder(image_size=side)
        if not getattr(backbone, "is_fitted_", False):
            backbone.fit(X, **backbone_kwargs)
        self.backbone_ = backbone

        H = np.asarray(backbone.reconstruct(X), dtype=np.float64)
        if self.center:
            self.mean_x_ = X.mean(axis=0)
            self.mean_h_ = H.mean(axis=0)
        else:
            self.mean_x_ = np.zeros(p)
            self.mean_h_ = np.zeros(p)
        Xc, Hc = X - self.mean_x_, H - self.mean_h_

        XtX = float(np.sum(Xc * Xc))
        if n_samples >= p:
            M = Hc.T @ Hc
            C = Hc.T @ Xc
            B, A, eigenvalues = fit_dictionary(M, C, self.n_components, ridge=self.ridge)
        else:  # n < p: work in the sample space, no p x p matrix is formed
            B, A, eigenvalues = fit_dictionary_dual(Hc, Xc, self.n_components, ridge=self.ridge)

        self.components_ = A
        self.A_ = A
        self.B_ = B
        self.singular_values_ = np.sqrt(np.maximum(eigenvalues, 0.0))
        self.explained_variance_ = eigenvalues / max(n_samples - 1, 1)
        self.explained_variance_ratio_ = eigenvalues / XtX if XtX > 0 else np.ones(len(eigenvalues))

        # Distribution of the codes, for purely linear generation.
        Z = Hc @ B
        self.code_mean_ = Z.mean(axis=0)
        centred = Z - self.code_mean_
        cov = centred.T @ centred / max(n_samples - 1, 1)
        scale = max(float(np.trace(cov)) / self.n_components, 1e-12)
        self.code_chol_ = np.linalg.cholesky(cov + 1e-3 * scale * np.eye(self.n_components))
        return self

    def transform(self, X) -> np.ndarray:
        """Atom coefficients ``z = (T(x) - mean_h) B``, shape (n, r)."""
        backbone = self._fitted_backbone()
        H = np.asarray(backbone.reconstruct(_as_2d(X)), dtype=np.float64)
        return (H - self.mean_h_) @ self.B_

    def inverse_transform(self, Z) -> np.ndarray:
        """Decode atom coefficients with the dictionary: ``Z A + mean_x``."""
        check_is_fitted(self, "B_")
        return np.asarray(Z, dtype=np.float64) @ self.components_ + self.mean_x_

    def fit_transform(self, X, y=None, **backbone_kwargs) -> np.ndarray:
        return self.fit(X, y=y, **backbone_kwargs).transform(X)

    # -- model specific API ---------------------------------------------------
    def codes(self, X) -> np.ndarray:
        """Alias of ``transform``: the atom coefficients of ``X``."""
        return self.transform(X)

    def project(self, H) -> np.ndarray:
        """Apply the decoder ``B A`` to backbone-space vectors ``H``."""
        check_is_fitted(self, "B_")
        H = np.asarray(H, dtype=np.float64)
        return (H - self.mean_h_) @ self.B_ @ self.components_ + self.mean_x_

    def reconstruct(self, X) -> np.ndarray:
        """Rank-``r`` reconstruction ``x_hat ~ T(x) B A`` of ``X``."""
        backbone = self._fitted_backbone()
        return self.project(backbone.reconstruct(_as_2d(X)))

    def reconstruction_error(self, X, per_sample: bool = False):
        """Root mean squared reconstruction error (or per-sample RMSE array)."""
        X = _as_2d(X)
        residual = X - self.reconstruct(X)
        return np.sqrt((residual ** 2).mean(axis=1)) if per_sample else float(
            np.sqrt((residual ** 2).mean()))

    def generate(self, n_samples: int = 1, strategy: str = "prior",
                 random_state: int | None = None) -> np.ndarray:
        """Generate new samples with the dictionary.

        The pipeline is: the backbone generates an image, ``h = T.decode(z)``,
        and the linear decoder is applied afterwards, ``h -> h B A``.

        Arguments:
            n_samples: number of samples.
            strategy: ``'prior'`` decodes codes drawn from the Gaussian prior of
                ``T`` (fitted at backbone training time); ``'code'`` draws a code
                vector from the fitted code distribution and decodes it with the
                dictionary alone.
            random_state: seed of the sampler.

        Returns:
            (n_samples, p) array in the model's pixel units.
        """
        backbone = self._fitted_backbone()
        if strategy == "prior":
            Z = backbone.sample_latent(n_samples, random_state=random_state)
            return self.generate_from_latent(Z)
        if strategy == "code":
            rng = np.random.default_rng(random_state)
            eps = rng.standard_normal((n_samples, self.n_components))
            return self.inverse_transform(self.code_mean_ + eps @ self.code_chol_.T)
        raise ValueError(f"unknown strategy {strategy!r}; use 'prior' or 'code'")

    def generate_from_latent(self, Z) -> np.ndarray:
        """``z -> x_hat = (T.decode(z)) B A``: generate with ``T``, then decode."""
        backbone = self._fitted_backbone()
        if isinstance(backbone, IdentityBackbone):
            raise TypeError("IdentityBackbone has no decoder; use strategy='code'")
        return self.project(backbone.decode(np.asarray(Z, dtype=np.float64)))

    def generate_mix(self, latents, weights) -> np.ndarray:
        """Generate a new class by mixing codes of ``T`` before decoding.

        Arguments:
            latents: (k, latent_dim) codes (e.g. class centroids of ``T``).
            weights: (k,) or (n, k) mixture weights; each row sums to one.
        """
        latents = np.atleast_2d(np.asarray(latents, dtype=np.float64))
        weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
        Z = weights @ latents
        return self.generate_from_latent(Z)
