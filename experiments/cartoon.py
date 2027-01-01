#!/usr/bin/env python3
"""Cartoon-avatar experiment on the 100 small images of ``data/cartoon.png``.

Data and protocol follow ``image-pca-nmf.py`` of
``~/Folders/mybooks/statistical-learning-abc/codes``:

* the 100 tiles are read with ``datasets.cartoon_images`` (10 x 10 blocks of
  ``data/cartoon.png``),
* every latent model is fitted through ``ImageEncoder.fit_array`` (the
  author's ``image_encoding.py``, vendored in this package),
* the 4 components are drawn as a 2 x 2 grid with ``utils.make_grid_image`` and
  ``utils.image_clip``,
* 9 samples are generated from the fitted coordinates and drawn as a 3 x 3 grid.

The models are the three of ``image-pca-nmf.py`` — PCA, NMF and NLPCA — and the
Transformer dictionary of this package (atoms = rows of A, codes from T(x)).
The only deviation from the original script is that the 230 x 179 tiles are
resized to square 64 x 64 tiles, because ``T`` is a patch Transformer with a
square image size.

    python experiments/cartoon.py run --epochs=200
    python experiments/cartoon.py run --epochs=200 --out=figures/cartoon
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image
from sklearn.decomposition import NMF, PCA

from tdl import (TransformerAutoencoder, TransformerDictionaryImageEncoder,
                 TransformerDictionaryLearning)
from tdl.image_encoding import ImageEncoder

CODES_DIR = pathlib.Path("~/Folders/mybooks/statistical-learning-abc/codes").expanduser()
SIZE = 64
N_COMPONENTS = 4


# --------------------------------------------------------------------------- data
def _add_codes(codes_dir) -> pathlib.Path:
    codes_dir = pathlib.Path(codes_dir).expanduser()
    if str(codes_dir) not in sys.path:
        sys.path.insert(0, str(codes_dir))
    return codes_dir


@contextlib.contextmanager
def _in_dir(path: pathlib.Path):
    old = pathlib.Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_cartoon(size: int = SIZE, codes_dir=CODES_DIR, channel=None) -> np.ndarray:
    """The 100 cartoon tiles of ``datasets.cartoon_images``, resized to ``size x size``.

    ``channel=None`` keeps the RGB tiles, an integer channel index gives the
    grayscale tiles of that channel (``datasets.load_images`` argument).
    """
    codes_dir = _add_codes(codes_dir)
    import datasets  # the author's module, relative path 'data/cartoon.png'

    with _in_dir(codes_dir):
        tiles = datasets.cartoon_images(ravel=False, channel=channel)  # (100, 230, 179[, 3])
    return np.stack([np.asarray(Image.fromarray(t.astype("uint8")).resize((size, size), Image.BICUBIC))
                     for t in tiles])


def _gen_crd(crd, size):
    """Coordinate sampler of ``image-pca-nmf.py`` (normalizing flow on the codes)."""
    from normflow import NormalizingFlow

    flow = NormalizingFlow(dim=crd.shape[1], n_layers=6, hidden=8)
    flow.fit(crd)
    return flow.generate(size).numpy()


def _grid(arrays, rows: int, cols: int, path: pathlib.Path, grid_line: int = 255) -> None:
    """``utils.make_grid_image(utils.image_clip(...), 255)`` of image-pca-nmf.py."""
    import utils

    arrays = np.asarray(arrays, dtype=np.float64)
    block = arrays.reshape((rows, cols, *arrays.shape[1:]))
    if block.ndim == 5:                                   # RGB path of the original script
        utils.make_grid_image(utils.image_clip(block), grid_line).save(path)
    else:  # grayscale: utils.make_grid_block does not tile a 4-d block on numpy >= 2
        h, w = block.shape[2], block.shape[3]
        canvas = np.full((rows * h + rows - 1, cols * w + cols - 1), grid_line, dtype=np.float64)
        for i in range(rows):
            for j in range(cols):
                canvas[i * (h + 1):i * (h + 1) + h, j * (w + 1):j * (w + 1) + w] = block[i, j]
        Image.fromarray(np.clip(canvas, 0, 255).astype("uint8")).save(path)
    print(f"  wrote {path}")


def _images(encoder, arrays) -> np.ndarray:
    """Reshape flat generated vectors into image arrays (n, h, w[, c])."""
    shape = encoder.eigen_arrays.shape[1:]
    arrays = np.asarray(arrays, dtype=np.float64)
    return arrays.reshape(len(arrays), *shape)


def rmse(A, B) -> float:
    return float(np.sqrt(np.mean((np.asarray(A, dtype=np.float64) - np.asarray(B, dtype=np.float64)) ** 2)))


# --------------------------------------------------------------------------- models
def _eigen(images: np.ndarray, out: pathlib.Path) -> dict:
    """Eigen-images by PCA (``_eigen`` of image-pca-nmf.py)."""
    print("[PCA] eigen-images")
    model = PCA(n_components=N_COMPONENTS)
    encoder = ImageEncoder(model)
    encoder.fit_array(images)
    _grid(encoder.eigen_arrays[:N_COMPONENTS], 2, 2, out / "pca-eigen-images.png")
    generated = encoder.generate(9, toimage=False, strategy="gamma")
    _grid(_images(encoder, generated), 3, 3, out / "pca-images-gen.png")
    X = images.reshape(len(images), -1).astype(np.float64)
    return {"test_rmse": rmse(X, model.inverse_transform(model.transform(X))),
            "explained_variance_ratio": float(model.explained_variance_ratio_.sum())}


def _topic(images: np.ndarray, out: pathlib.Path) -> dict:
    """Topic images by NMF (``_topic`` of image-pca-nmf.py)."""
    print("[NMF] topic images")
    model = NMF(n_components=N_COMPONENTS, alpha_W=0.001, alpha_H=0.0001, max_iter=400)
    encoder = ImageEncoder(model)
    encoder.fit_array(images)
    _grid(encoder.eigen_arrays[:N_COMPONENTS], 2, 2, out / "nmf-topic-images.png")
    generated = encoder.generate(9, toimage=False, strategy=_gen_crd)
    _grid(_images(encoder, generated), 3, 3, out / "nmf-images-gen.png")
    X = images.reshape(len(images), -1).astype(np.float64)
    return {"test_rmse": rmse(X, model.inverse_transform(model.transform(X)))}


def _nleigen(images: np.ndarray, out: pathlib.Path) -> dict:
    """Nonlinear eigen-images by NLPCA (``_nleigen`` of image-pca-nmf.py)."""
    print("[NLPCA] nonlinear eigen-images")
    from nlpca import NLPCA

    model = NLPCA(n_components=N_COMPONENTS, max_iter=5000, hidden_sizes=(16, 16))
    encoder = ImageEncoder(model)
    encoder.fit_array(images)
    _grid(encoder.eigen_arrays[:N_COMPONENTS], 2, 2, out / "nlpca-eigen-images.png")
    generated = encoder.generate(9, toimage=False, strategy=_gen_crd)
    _grid(_images(encoder, generated), 3, 3, out / "nlpca-images-gen.png")
    X = images.reshape(len(images), -1).astype(np.float64)
    return {"test_rmse": rmse(X, model.inverse_transform(model.transform(X)))}


def _dict(images: np.ndarray, out: pathlib.Path, epochs: int = 200, batch_size: int = 25,
          d_model: int = 64, latent_dim: int = 32, patch_size: int | None = None, seed: int = 0,
          lr: float = 1e-3) -> dict:
    """Transformer dictionary of this package: x ~ T(x) B A, r = 4 atoms."""
    print("[TDL] Transformer dictionary")
    image_size = images.shape[1]
    patch_size = patch_size or max(image_size // 8, 2)
    n_channels = 3 if images.ndim == 4 else 1
    mode = "RGB" if images.ndim == 4 else "L"
    X = images.reshape(len(images), -1).astype(np.float64) / 255.0
    backbone = TransformerAutoencoder(image_size=image_size, patch_size=patch_size, d_model=d_model,
                                      n_heads=4, n_encoder_layers=2, n_decoder_layers=1,
                                      d_ff=4 * d_model, latent_dim=latent_dim,
                                      in_channels=n_channels)
    start = time.time()
    model = TransformerDictionaryLearning(n_components=N_COMPONENTS, backbone=backbone)
    model.fit(X, epochs=epochs, batch_size=batch_size, lr=lr, seed=seed)
    fit_seconds = time.time() - start
    print(f"  T parameters: {sum(p.numel() for p in backbone.parameters())}, {fit_seconds:.0f} s")

    encoder = TransformerDictionaryImageEncoder(model, mode=mode, n_channels=n_channels, scale=255.0)
    encoder.fit_array(images)

    # atoms (rows of A) through the same 2 x 2 grid as the other models
    _grid(encoder.eigen_arrays[:N_COMPONENTS], 2, 2, out / "tdl-atoms.png")
    # 9 samples from the codes, same sampler as PCA / NMF / NLPCA (dictionary only)
    generated = encoder.generate(9, toimage=False, strategy=_gen_crd, random_state=seed)
    _grid(_images(encoder, generated), 3, 3, out / "tdl-images-gen-code.png")
    # 9 samples through T: z ~ prior -> T.decode(z) -> B A
    generated_T = encoder.generate(9, toimage=False, strategy="prior", random_state=seed)
    _grid(_images(encoder, generated_T), 3, 3, out / "tdl-images-gen-transformer.png")
    return {
        "test_rmse": rmse(X, model.reconstruct(X)) * 255.0,
        "T_rmse": rmse(X, backbone.reconstruct(X)) * 255.0,
        "explained_variance_ratio": float(model.explained_variance_ratio_.sum()),
        "backbone_parameters": int(sum(p.numel() for p in backbone.parameters())),
        "fit_seconds": round(fit_seconds, 1),
        "epochs": epochs,
    }


# --------------------------------------------------------------------------- run
def run(epochs: int = 200, size: int = SIZE, channel=None, codes_dir=CODES_DIR,
        out: str = "figures/cartoon", results: str = "results", seed: int = 0,
        models: str = "pca,nmf,nlpca,tdl") -> dict:
    """Run the experiment: ``models`` is a comma separated subset of the four."""
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pathlib.Path(results).mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)

    images = load_cartoon(size=size, codes_dir=codes_dir, channel=channel)
    print(f"cartoon tiles: {images.shape} (uint8)")

    runners = {"pca": lambda: _eigen(images, out),
               "nmf": lambda: _topic(images, out),
               "nlpca": lambda: _nleigen(images, out),
               "tdl": lambda: _dict(images, out, epochs=epochs, seed=seed)}
    metrics = {}
    for name in [m.strip().lower() for m in models.split(",") if m.strip()]:
        metrics[name] = runners[name]()

    path = pathlib.Path(results) / "cartoon_metrics.json"
    key = f"{size}x{size}-" + ("rgb" if images.ndim == 4 else "gray")
    stored = json.loads(path.read_text()) if path.exists() else {}
    stored[key] = metrics
    path.write_text(json.dumps(stored, indent=2))
    print(json.dumps({key: metrics}, indent=2))
    print(f"wrote {path}")
    return metrics


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "load_cartoon": load_cartoon})
