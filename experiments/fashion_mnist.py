#!/usr/bin/env python3
"""Fashion-MNIST experiments for Transformer Dictionary Learning.

Two stages, run either together (`main`) or separately (`fit` then `plot`):

    python experiments/fashion_mnist.py --epochs=25

`fit` trains the attention backbone ``T``, fits the rank-r dictionary
``x ~ T(x) B A`` and stores everything in ``results/``.  `plot` reloads
``results/model.pkl`` and draws the figures:

    feature_maps.png       the r rows of A as images (the dictionary atoms)
    reconstructions.png    x, T(x), the rank-r reconstruction and PCA(4)
    generated_prior.png    new samples from the global T prior: z -> T.decode -> B A
    samples.png            new samples from per-class T priors: z -> T.decode -> B A
    new_classes.png        new classes: mixing two class codes of T, then B A
    noise_robustness.png   PCA(4) vs T(x) B A vs T(x) on noisy inputs
    backbone_training.png  reconstruction MSE of T per epoch
"""

from __future__ import annotations

import json
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA

from tdl import TransformerAutoencoder, TransformerDictionaryLearning, TransformerDictionaryImageEncoder
from tdl.image_encoding import ImageEncoder

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
           "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
IMAGE_SIZE = 28


# --------------------------------------------------------------------------- data
def load_data(root: str = "data"):
    """Fashion-MNIST as float32 arrays in [0, 1]: (X_train, y_train, X_test, y_test)."""
    from torchvision.datasets import FashionMNIST

    train = FashionMNIST(root, train=True, download=True)
    test = FashionMNIST(root, train=False, download=True)
    Xtr = train.data.numpy().reshape(len(train), -1).astype(np.float32) / 255.0
    Xte = test.data.numpy().reshape(len(test), -1).astype(np.float32) / 255.0
    return Xtr, train.targets.numpy(), Xte, test.targets.numpy()


def rmse(X: np.ndarray, Xhat: np.ndarray) -> float:
    """Root mean squared reconstruction error."""
    return float(np.sqrt(np.mean((X - Xhat.astype(np.float64)) ** 2)))


def _save(fig, path: pathlib.Path) -> None:
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- fit
def fit(epochs: int = 25, batch_size: int = 256, lr: float = 1e-3, d_model: int = 64,
        n_layers: int = 3, latent_dim: int = 64, patch_size: int = 4, n_components: int = 4,
        train_size: int | None = None, seed: int = 0, root: str = "data",
        results: str = "results", device: str | None = None) -> dict:
    """Train the backbone ``T`` and the dictionary, then store the artifacts."""
    results = pathlib.Path(results)
    results.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)

    Xtr, ytr, Xte, yte = load_data(root)
    if train_size:
        Xtr, ytr = Xtr[:train_size], ytr[:train_size]

    print(f"[1/2] training the attention backbone T on {len(Xtr)} images")
    backbone = TransformerAutoencoder(image_size=IMAGE_SIZE, patch_size=patch_size, d_model=d_model,
                                      n_heads=4, n_encoder_layers=n_layers, n_decoder_layers=1,
                                      d_ff=4 * d_model, latent_dim=latent_dim)
    start = time.time()
    backbone.fit(Xtr, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed, device=device)
    train_seconds = time.time() - start

    Htr = backbone.reconstruct(Xtr)
    Hte = backbone.reconstruct(Xte)
    print(f"[2/2] fitting the dictionary x ~ T(x) B A, r={n_components}")
    model = TransformerDictionaryLearning(n_components=n_components, backbone=backbone).fit(Xtr)

    # reference models: PCA on the raw pixels, PCA on the reconstructions T(x)
    pca = PCA(n_components=n_components).fit(Xtr)
    pca_on_T = PCA(n_components=n_components).fit(Htr)
    pca_curve = {}
    for r in (2, 4, 8, 16, 32):
        p = PCA(n_components=r).fit(Xtr)
        pca_curve[str(r)] = rmse(Xte, p.inverse_transform(p.transform(Xte)))

    metrics = {
        "backbone": {
            "parameters": int(sum(p.numel() for p in backbone.parameters())),
            "epochs": epochs, "train_seconds": round(train_seconds, 1),
            "train_rmse": rmse(Xtr, Htr), "test_rmse": rmse(Xte, Hte),
        },
        "dictionary": {
            "n_components": n_components,
            "train_rmse": rmse(Xtr, model.reconstruct(Xtr)),
            "test_rmse": rmse(Xte, model.reconstruct(Xte)),
            "explained_variance_ratio": [float(v) for v in model.explained_variance_ratio_],
            "total_explained_variance_ratio": float(model.explained_variance_ratio_.sum()),
        },
        "baselines": {
            "pca_test_rmse": rmse(Xte, pca.inverse_transform(pca.transform(Xte))),
            "pca_on_T_test_rmse": rmse(Xte, pca_on_T.inverse_transform(pca_on_T.transform(Hte))),
            "pca_total_explained_variance_ratio": float(pca.explained_variance_ratio_.sum()),
            "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "pca_test_rmse_by_r": pca_curve,
        },
    }

    torch.save({"backbone": backbone.cpu(), "model": model, "metrics": metrics,
                "train_size": None if not train_size else int(train_size)},
               results / "model.pkl")
    np.savez_compressed(results / "labels.npz", ytr=ytr, yte=yte)
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


# --------------------------------------------------------------------------- plot
def plot(results: str = "results", root: str = "data", n_show: int = 8,
         seed: int = 0, device: str | None = None) -> None:
    """Load ``results/model.pkl`` and draw the four figures of the report."""
    results = pathlib.Path(results)
    checkpoint = torch.load(results / "model.pkl", map_location="cpu", weights_only=False)
    backbone, model = checkpoint["backbone"], checkpoint["model"]
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    backbone.to(device)

    Xtr, ytr, Xte, yte = load_data(root)
    train_size = checkpoint["train_size"]
    if train_size:
        Xtr, ytr = Xtr[:train_size], ytr[:train_size]
    # the image front end of the original `image_encoding.py` script
    encoder = TransformerDictionaryImageEncoder(model, size=(IMAGE_SIZE, IMAGE_SIZE), mode="L", scale=1.0)
    rng = np.random.default_rng(seed)

    plot_feature_maps(model, encoder, results)
    plot_reconstructions(model, encoder, Xtr, Xte, results, n_show=n_show, seed=seed)
    plot_generated_prior(model, backbone, results, seed=seed)
    plot_samples(model, backbone, Xtr, ytr, results, seed=seed)
    plot_new_classes(model, backbone, Xtr, ytr, results, seed=seed)
    plot_noise(model, backbone, Xtr, Xte, results, seed=seed)
    plot_training_curve(backbone, results)


def _imshow_row(axes, images, titles=None, cmap="gray", vmin=0.0, vmax=1.0):
    for j, ax in enumerate(axes):
        if j < len(images):
            ax.imshow(images[j].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap=cmap, vmin=vmin, vmax=vmax)
            if titles is not None:
                ax.set_title(titles[j], fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])


def plot_feature_maps(model: TransformerDictionaryLearning, encoder: TransformerDictionaryImageEncoder,
                      results: pathlib.Path) -> None:
    """The r dictionary atoms: the rows of A, one image per atom."""
    A = model.A_
    r = len(A)
    vmax = float(np.abs(A).max())
    fig, axes = plt.subplots(1, r, figsize=(2.1 * r, 2.6))
    for i, ax in enumerate(axes):
        image = ax.imshow(A[i].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_title(f"atom {i + 1}: row {i} of A\nvar {model.explained_variance_ratio_[i] * 100:.2f}%",
                     fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=list(axes), fraction=0.012, pad=0.01)
    fig.suptitle(f"Dictionary atoms (rows of A), r={r}", y=1.02)
    _save(fig, results / "feature_maps.png")

    # the same four images through the original ImageEncoder interface
    atoms = results / "atoms"
    atoms.mkdir(exist_ok=True)
    for k, im in enumerate(encoder.eigen_images):   # rows of A as PIL images
        im.save(atoms / f"{k}.jpg")


def plot_reconstructions(model: TransformerDictionaryLearning, encoder: TransformerDictionaryImageEncoder,
                         Xtr: np.ndarray, Xte: np.ndarray, results: pathlib.Path,
                         n_show: int = 8, seed: int = 0) -> None:
    index = np.random.default_rng(seed).choice(len(Xte), n_show, replace=False)
    X = Xte[index].astype(np.float64)
    T = encoder.backbone().reconstruct(X)
    reconstructed = encoder.reconstruct(X)
    pca = PCA(n_components=model.n_components).fit(Xtr)
    by_pca = pca.inverse_transform(pca.transform(X))

    fig, axes = plt.subplots(4, n_show, figsize=(1.15 * n_show, 4.9))
    labels = ["input x", "T(x)", f"T(x) B A (r={model.n_components})", f"PCA (r={model.n_components})"]
    for row, (data, label) in enumerate(zip([X, T, reconstructed, by_pca], labels)):
        _imshow_row(axes[row], data)
        axes[row, 0].set_title(label, fontsize=8, loc="left")
    fig.suptitle("Reconstructions on Fashion-MNIST (test images)", y=0.98)
    fig.tight_layout()
    _save(fig, results / "reconstructions.png")


def plot_generated_prior(model: TransformerDictionaryLearning, backbone: TransformerAutoencoder,
                         results: pathlib.Path, seed: int = 0) -> None:
    """New samples: z ~ prior, h = T.decode(z), then h -> h B A."""
    Z = backbone.sample_latent(2 * 8, random_state=seed)
    H = backbone.decode(Z)
    X = model.project(H)
    fig, axes = plt.subplots(2, 8, figsize=(9.6, 2.8))
    _imshow_row(axes[0], H, cmap="gray")
    _imshow_row(axes[1], X, cmap="gray")
    axes[0, 0].set_title("T(z): generated by the Transformer", fontsize=9, loc="left")
    axes[1, 0].set_title(f"T(z)BA: new sample (r={model.n_components})", fontsize=9, loc="left")
    fig.suptitle("Generation: draw z ~ prior, decode with T, then apply BA", y=1.0)
    fig.tight_layout()
    _save(fig, results / "generated_prior.png")


def plot_new_classes(model: TransformerDictionaryLearning, backbone: TransformerAutoencoder,
                     Xtr: np.ndarray, ytr: np.ndarray, results: pathlib.Path,
                     n_per_class: int = 400, seed: int = 0) -> None:
    """New classes: mix the T codes of two classes, decode, then apply B A."""
    rng = np.random.default_rng(seed)
    counts = [int((ytr == k).sum()) for k in range(len(CLASSES))]
    n_per_class = min(n_per_class, min(counts))
    chosen = np.concatenate([rng.choice(np.flatnonzero(ytr == k), n_per_class, replace=False)
                             for k in range(len(CLASSES))])
    Z = backbone.encode(Xtr[chosen])
    labels = ytr[chosen]
    latents = np.stack([Z[labels == k].mean(axis=0) for k in range(len(CLASSES))])

    pairs = [(0, 9), (2, 8), (3, 7), (4, 1), (6, 9)]
    alphas = np.linspace(0.0, 1.0, 9)
    n_cols, n_rows = len(alphas), len(pairs)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(0.95 * n_cols, 1.05 * n_rows + 0.6))
    for i, (a, b) in enumerate(pairs):
        weights = np.stack([1.0 - alphas, alphas], axis=1)
        X = model.generate_mix(latents[[a, b]], weights)
        for j, ax in enumerate(axes[i]):
            ax.imshow(X[j].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"a={alphas[j]:.2f}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{CLASSES[a]}\n+ {CLASSES[b]}", fontsize=8)
    fig.suptitle("New classes: z(a) = (1-a) z_A + a z_B  ->  T.decode  ->  B A", y=1.0)
    fig.tight_layout()
    _save(fig, results / "new_classes.png")


def class_latent_priors(backbone: TransformerAutoencoder, Xtr: np.ndarray, ytr: np.ndarray,
                        n_per_class: int = 400, seed: int = 0):
    """Gaussian prior of the ``T`` latent code per class: means (10, d), Cholesky factors."""
    rng = np.random.default_rng(seed)
    counts = [int((ytr == k).sum()) for k in range(len(CLASSES))]
    n_per_class = min(n_per_class, min(counts))
    chosen = np.concatenate([rng.choice(np.flatnonzero(ytr == k), n_per_class, replace=False)
                             for k in range(len(CLASSES))])
    Z = backbone.encode(Xtr[chosen])
    labels = ytr[chosen]
    means, chols = [], []
    for k in range(len(CLASSES)):
        Zk = Z[labels == k]
        cov = np.cov(Zk.T)
        chol = np.linalg.cholesky(cov + 1e-3 * max(float(np.trace(cov)) / len(cov), 1e-12) * np.eye(len(cov)))
        means.append(Zk.mean(axis=0))
        chols.append(chol)
    return np.stack(means), np.stack(chols)


def plot_samples(model: TransformerDictionaryLearning, backbone: TransformerAutoencoder,
                 Xtr: np.ndarray, ytr: np.ndarray, results: pathlib.Path,
                 n_samples: int = 6, temperature: float = 0.5, seed: int = 0) -> None:
    """New samples: z from the per-class Gaussian prior of T, decode, then B A."""
    means, chols = class_latent_priors(backbone, Xtr, ytr, seed=seed)
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(CLASSES), n_samples,
                             figsize=(0.95 * n_samples + 0.9, 1.02 * len(CLASSES) + 0.4))
    for k in range(len(CLASSES)):
        eps = rng.standard_normal((n_samples, means.shape[1]))
        z = means[k] + temperature * eps @ chols[k].T
        X = model.generate_from_latent(z)
        for j in range(n_samples):
            axes[k, j].imshow(X[j].reshape(IMAGE_SIZE, IMAGE_SIZE), cmap="gray", vmin=0.0, vmax=1.0)
            axes[k, j].set_xticks([])
            axes[k, j].set_yticks([])
        axes[k, 0].set_ylabel(CLASSES[k], fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("New samples: z ~ N(mean_k, cov_k) of the T code  ->  T.decode  ->  B A", y=0.995)
    fig.tight_layout()
    _save(fig, results / "samples.png")


def plot_noise(model: TransformerDictionaryLearning, backbone: TransformerAutoencoder,
               Xtr: np.ndarray, Xte: np.ndarray, results: pathlib.Path,
               sigmas=(0.0, 0.1, 0.2, 0.3, 0.4), seed: int = 0) -> None:
    """Robustness to input noise: how well is the clean image recovered?"""
    pca = PCA(n_components=model.n_components).fit(Xtr)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(Xte.shape)
    table = {"sigma": list(sigmas), "pca": [], "T_then_BA": [], "T_only": []}
    for sigma in sigmas:
        Xn = np.clip(Xte + sigma * noise, 0.0, 1.0)
        T = backbone.reconstruct(Xn)
        table["pca"].append(rmse(Xte, pca.inverse_transform(pca.transform(Xn))))
        table["T_then_BA"].append(rmse(Xte, model.project(T)))
        table["T_only"].append(rmse(Xte, T))
        print(f"  noise sigma={sigma:.1f}  PCA {table['pca'][-1]:.4f}  T->BA {table['T_then_BA'][-1]:.4f}"
              f"  T {table['T_only'][-1]:.4f}")

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    ax.plot(sigmas, table["pca"], "o-", label=f"PCA ({model.n_components})")
    ax.plot(sigmas, table["T_then_BA"], "s-", label=f"T(x) B A ({model.n_components})")
    ax.plot(sigmas, table["T_only"], "^--", label="T(x)")
    ax.set_xlabel("noise standard deviation added to the test image")
    ax.set_ylabel("RMSE against the clean image")
    ax.set_title("Noisy inputs: PCA(r) vs T(x) B A (r) vs T(x)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, results / "noise_robustness.png")
    (results / "noise.json").write_text(json.dumps(table, indent=2))


def plot_training_curve(backbone: TransformerAutoencoder, results: pathlib.Path) -> None:
    if not getattr(backbone, "loss_history_", None):
        return
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    ax.plot(np.arange(1, len(backbone.loss_history_) + 1), backbone.loss_history_)
    ax.set_xlabel("epoch")
    ax.set_ylabel("reconstruction MSE of T")
    ax.set_title("Backbone training")
    _save(fig, results / "backbone_training.png")


# --------------------------------------------------------------------------- CLI
def main(epochs: int = 25, **kwargs) -> None:
    """Fit and plot in one go; keyword arguments go to `fit`."""
    fit(epochs=epochs, **kwargs)
    plot(results=kwargs.get("results", "results"), root=kwargs.get("root", "data"))


if __name__ == "__main__":
    import fire

    fire.Fire({"main": main, "fit": fit, "plot": plot})
