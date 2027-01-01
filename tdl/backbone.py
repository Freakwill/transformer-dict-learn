"""Attention-based reconstruction backbones ``T``.

The dictionary of this package (the linear decoder) is fitted on the
reconstruction ``T(x)`` of a backbone network, ``x ~ T(x) B A``.  A backbone
is any object with the small protocol below; :class:`TransformerAutoencoder`
implements it with a patch Transformer autoencoder and
:class:`IdentityBackbone` implements it trivially (the resulting model is
ordinary PCA, which makes it a useful reference).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def default_device() -> torch.device:
    """Return the best available torch device (MPS, then CUDA, then CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _batched(fn, arrays, batch_size=1024):
    """Apply ``fn`` to batches of a numpy array."""
    arrays = [np.asarray(a) for a in arrays]
    n = len(arrays[0])
    outputs = []
    for i in range(0, n, batch_size):
        chunk = [a[i:i + batch_size] for a in arrays]
        outputs.append(fn(*chunk))
    if isinstance(outputs[0], (tuple, list)):
        return tuple(np.concatenate([o[j] for o in outputs]) for j in range(len(outputs[0])))
    return np.concatenate(outputs)


class TransformerAutoencoder(nn.Module):
    """Patch Transformer autoencoder, ``T(x) = decode(encode(x))``.

    An image (``in_channels * h * w`` flattened pixels) is split into
    ``patch_size x patch_size`` patches, each patch is linearly embedded, and a
    Transformer encoder with self-attention processes the token sequence.
    Mean pooling over tokens gives a global latent code ``z``; a small
    Transformer decoder expands ``z`` back to tokens and a linear patch head
    paints the pixels (sigmoid output, so ``T(x)`` lives in ``[0, 1]``).
    Images whose sides are not multiples of ``patch_size`` are padded with zeros
    on the right/bottom internally and cropped back after decoding, so the
    network works on arbitrary rectangular images at their native size.

    Arguments:
        image_size: side length of the (square) images, or a ``(h, w)`` tuple.
        patch_size: side length of one patch.
        d_model: token embedding width.
        n_heads: number of attention heads.
        n_encoder_layers: number of attention blocks in the encoder.
        n_decoder_layers: number of attention blocks in the decoder.
        d_ff: width of the feed-forward block inside every attention layer.
        latent_dim: dimension of the global latent code ``z``.
        dropout: dropout rate inside the attention blocks.
        in_channels: number of image channels (1 for grayscale, 3 for RGB).
    """

    def __init__(self, image_size: int | tuple[int, int] = 28, patch_size: int = 4,
                 d_model: int = 64, n_heads: int = 4, n_encoder_layers: int = 3,
                 n_decoder_layers: int = 1, d_ff: int = 256, latent_dim: int = 64,
                 dropout: float = 0.0, in_channels: int = 1) -> None:
        super().__init__()
        height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.image_height = int(height)
        self.image_width = int(width)
        self.image_size = (self.image_height, self.image_width)
        self.patch_size = int(patch_size)
        self.in_channels = int(in_channels)
        # zero padding on the right/bottom to fit a whole number of patches
        self.pad_h = (-self.image_height) % self.patch_size
        self.pad_w = (-self.image_width) % self.patch_size
        self.padded_height = self.image_height + self.pad_h
        self.padded_width = self.image_width + self.pad_w
        self.n_patches = (self.padded_height // self.patch_size) * (self.padded_width // self.patch_size)
        self.patch_dim = patch_size * patch_size * self.in_channels
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)

        self.patch_embed = nn.Linear(self.patch_dim, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = lambda: nn.TransformerEncoderLayer(
            d_model=self.d_model, nhead=n_heads, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(
            layer(), n_encoder_layers, norm=nn.LayerNorm(self.d_model), enable_nested_tensor=False)
        self.to_latent = nn.Linear(self.d_model, self.latent_dim)

        self.from_latent = nn.Linear(self.latent_dim, self.n_patches * self.d_model)
        self.decoder = nn.TransformerEncoder(
            layer(), n_decoder_layers, norm=nn.LayerNorm(self.d_model), enable_nested_tensor=False)
        self.patch_head = nn.Linear(self.d_model, self.patch_dim)

        # Gaussian prior on the latent code, fitted after training (see `fit`).
        self.register_buffer("latent_mean_", torch.zeros(self.latent_dim))
        self.register_buffer("latent_chol_", torch.eye(self.latent_dim))

        self.is_fitted_ = False
        self.loss_history_: list[float] = []

    # -- tensor level API ---------------------------------------------------
    @property
    def device_(self) -> torch.device:
        return next(self.parameters()).device

    def _to_patches(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.reshape(-1, self.in_channels, self.image_height, self.image_width)
        if self.pad_h or self.pad_w:
            x = F.pad(x, (0, self.pad_w, 0, self.pad_h))
        patches = F.unfold(x, kernel_size=self.patch_size, stride=self.patch_size)
        return patches.transpose(1, 2)

    def encode_t(self, x: torch.Tensor) -> torch.Tensor:
        """(B, p) or (B, C, H, W) pixels -> (B, latent_dim) codes."""
        tokens = self.patch_embed(self._to_patches(x)) + self.pos_embed
        tokens = self.encoder(tokens)
        return self.to_latent(tokens.mean(dim=1))

    def decode_t(self, z: torch.Tensor) -> torch.Tensor:
        """(B, latent_dim) codes -> (B, p) reconstructed pixels in [0, 1]."""
        tokens = self.from_latent(z).view(-1, self.n_patches, self.d_model) + self.pos_embed
        tokens = self.decoder(tokens)
        patches = self.patch_head(tokens).transpose(1, 2)
        image = F.fold(patches, output_size=(self.padded_height, self.padded_width),
                       kernel_size=self.patch_size, stride=self.patch_size)
        image = image[..., : self.image_height, : self.image_width]
        return torch.sigmoid(image).flatten(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode_t(x)
        return self.decode_t(z), z

    # -- numpy level API ----------------------------------------------------
    def _tensor(self, a: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.device_)

    def encode(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Encode vectors or images into latent codes ``z``."""
        self.eval()
        with torch.no_grad():
            def fn(x):
                return self.encode_t(self._tensor(x)).cpu().numpy()
            return _batched(fn, [np.asarray(X, dtype=np.float32)], batch_size).astype(np.float64)

    def decode(self, Z: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Decode latent codes back into vectors."""
        self.eval()
        with torch.no_grad():
            def fn(z):
                return self.decode_t(self._tensor(z)).cpu().numpy()
            return _batched(fn, [np.asarray(Z, dtype=np.float32)], batch_size).astype(np.float64)

    def reconstruct(self, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Return ``T(X)`` for a matrix of vectors or a batch of images."""
        self.eval()
        with torch.no_grad():
            def fn(x):
                x = self._tensor(x)
                return self.decode_t(self.encode_t(x)).cpu().numpy()
            X = np.asarray(X, dtype=np.float32)
            if X.ndim == 3:
                X = X.reshape(len(X), -1)
            return _batched(fn, [X], batch_size).astype(np.float64)

    def mse(self, X: np.ndarray, batch_size: int = 1024) -> float:
        """Mean squared reconstruction error of ``T`` on ``X``."""
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 3:
            X = X.reshape(len(X), -1)
        return float(((X - self.reconstruct(X, batch_size)) ** 2).mean())

    # -- fitting --------------------------------------------------------------
    def fit(self, X: np.ndarray, epochs: int = 10, batch_size: int = 256, lr: float = 1e-3,
            weight_decay: float = 1e-4, device: str | torch.device | None = None,
            seed: int = 0, verbose: bool = True) -> "TransformerAutoencoder":
        """Train ``T`` by reconstruction error (AdamW + cosine learning rate).

        Arguments:
            X: (n, in_channels * h * w) array of images in [0, 1].
            epochs: number of passes over ``X``.
            batch_size: mini-batch size.
            lr: peak learning rate.
            weight_decay: AdamW weight decay.
            device: torch device; defaults to the model's current device.
            seed: seed for shuffling and weight initialisation order.
            verbose: print the loss after every epoch.

        Returns:
            ``self``, with ``latent_mean_``/``latent_chol_`` fitted to the codes
            of ``X`` so that ``sample_latent`` can draw plausible codes.
        """
        if device is not None:
            self.to(torch.device(device))
        torch.manual_seed(seed)
        X = np.asarray(X, dtype=np.float32)
        data = self._tensor(X)
        n = len(data)
        steps = math.ceil(n / batch_size)
        optimiser = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs * steps)
        generator = torch.Generator().manual_seed(seed)

        self.train()
        self.loss_history_ = []
        for epoch in range(epochs):
            total = 0.0
            for i in range(0, n, batch_size):
                index = torch.randperm(n, generator=generator)[i:i + batch_size].to(self.device_)
                batch = data[index]
                recon, _ = self(batch)
                loss = F.mse_loss(recon, batch)
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                scheduler.step()
                total += loss.item() * len(index)
            self.loss_history_.append(total / n)
            if verbose:
                print(f"  T epoch {epoch + 1:3d}/{epochs}  mse={self.loss_history_[-1]:.6f}")

        self.eval()
        Z = self.encode(X, batch_size)
        mean = Z.mean(axis=0)
        centred = Z - mean
        cov = centred.T @ centred / max(len(Z) - 1, 1)
        scale = max(float(np.trace(cov)) / self.latent_dim, 1e-12)
        chol = np.linalg.cholesky(cov + 1e-4 * scale * np.eye(self.latent_dim))
        with torch.no_grad():
            self.latent_mean_.copy_(self._tensor(mean))
            self.latent_chol_.copy_(self._tensor(chol))
        self.is_fitted_ = True
        return self

    def sample_latent(self, n_samples: int = 1, random_state: int | None = None) -> np.ndarray:
        """Draw latent codes from the fitted Gaussian prior ``N(mean, chol chol^T)``."""
        rng = np.random.default_rng(random_state)
        mean = self.latent_mean_.cpu().numpy().astype(np.float64)
        chol = self.latent_chol_.cpu().numpy().astype(np.float64)
        eps = rng.standard_normal((n_samples, self.latent_dim))
        return mean + eps @ chol.T


class IdentityBackbone:
    """The trivial backbone ``T(x) = x``; the model then reduces to PCA."""

    def __init__(self) -> None:
        self.is_fitted_ = False

    def fit(self, X: np.ndarray, **kwargs) -> "IdentityBackbone":
        self.n_features_in_ = np.asarray(X).shape[1]
        self.is_fitted_ = True
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def encode(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)

    def decode(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(Z, dtype=np.float64)

    def mse(self, X: np.ndarray) -> float:
        return 0.0

    def sample_latent(self, n_samples: int = 1, random_state: int | None = None) -> np.ndarray:
        raise NotImplementedError("IdentityBackbone has no latent space to sample from")
