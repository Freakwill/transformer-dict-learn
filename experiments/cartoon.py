#!/usr/bin/env python3
"""Cartoon avatars at their native size: the Transformer dictionary only.

Data and picture format follow ``image-pca-nmf.py`` of
``~/Folders/mybooks/statistical-learning-abc/codes``:

* the 100 small images of ``data/cartoon.png`` (10 x 10 blocks, 230 x 179
  colour cartoon avatars) are read with ``datasets.cartoon_images`` and kept at
  their original size,
* the model is fitted through ``ImageEncoder.fit_array`` (the author's
  ``image_encoding.py``, vendored in this package),
* the 4 dictionary atoms (rows of ``A``) are drawn as a 2 x 2 grid and 9 new
  samples as a 3 x 3 grid, both with ``utils.make_grid_image`` and
  ``utils.image_clip`` — the format of ``eigen-images.png`` / ``images-gen-*.png``
  in the original script.

New samples follow the model: ``z ~ prior``, ``h = T.decode(z)``, then the
dictionary ``h -> h B A``.

    python experiments/cartoon.py run --epochs=200     # fit then plot
    python experiments/cartoon.py fit  --epochs=200    # train, store results/cartoon_model.pkl
    python experiments/cartoon.py plot                 # reload and draw the two pictures
"""

from __future__ import annotations

import contextlib
import json
import os
import pathlib
import pickle
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from tdl import (TransformerAutoencoder, TransformerDictionaryImageEncoder,
                 TransformerDictionaryLearning)

CODES_DIR = pathlib.Path("~/Folders/mybooks/statistical-learning-abc/codes").expanduser()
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


def load_cartoon(codes_dir=CODES_DIR) -> np.ndarray:
    """The 100 cartoon tiles of ``datasets.cartoon_images``, native size, ``uint8`` RGB."""
    codes_dir = _add_codes(codes_dir)
    import datasets  # the author's module, relative path 'data/cartoon.png'

    with _in_dir(codes_dir):
        tiles = datasets.cartoon_images(ravel=False)      # (100, 230, 179, 3) float
    return np.asarray(tiles, dtype=np.uint8)


def _images(encoder, arrays) -> np.ndarray:
    """Reshape flat vectors into image arrays (n, h, w[, c])."""
    shape = encoder.eigen_arrays.shape[1:]
    arrays = np.asarray(arrays, dtype=np.float64)
    return arrays.reshape(len(arrays), *shape)


def _grid(arrays, rows: int, cols: int, path: pathlib.Path, grid_line: int = 255) -> None:
    """``utils.make_grid_image(utils.image_clip(...), 255)`` of image-pca-nmf.py."""
    import utils

    arrays = np.asarray(arrays, dtype=np.float64)
    block = arrays.reshape((rows, cols, *arrays.shape[1:]))
    utils.make_grid_image(utils.image_clip(block), grid_line).save(path)
    print(f"  wrote {path}")


def rmse(A, B) -> float:
    return float(np.sqrt(np.mean((np.asarray(A, dtype=np.float64) - np.asarray(B, dtype=np.float64)) ** 2)))


def _encoder(model) -> TransformerDictionaryImageEncoder:
    """The author's ``ImageEncoder`` front end for an already fitted model."""
    backbone = model.backbone_
    return TransformerDictionaryImageEncoder(model, size=backbone.image_size, mode="RGB",
                                            n_channels=backbone.in_channels, scale=255.0)


# --------------------------------------------------------------------------- fit
def fit(epochs: int = 200, batch_size: int = 25, d_model: int = 64, latent_dim: int = 32,
        patch_size: int = 16, codes_dir=CODES_DIR, results: str = "results",
        seed: int = 0, device: str | None = None) -> dict:
    """Train the backbone ``T`` and the dictionary, then store the checkpoint."""
    results = pathlib.Path(results)
    results.mkdir(parents=True, exist_ok=True)
    images = load_cartoon(codes_dir)
    height, width, channels = images.shape[1:]
    print(f"cartoon tiles: {images.shape} (uint8)")
    X = images.reshape(len(images), -1).astype(np.float64) / 255.0

    backbone = TransformerAutoencoder(image_size=(height, width), patch_size=patch_size,
                                      d_model=d_model, n_heads=4, n_encoder_layers=2,
                                      n_decoder_layers=1, d_ff=4 * d_model, latent_dim=latent_dim,
                                      in_channels=channels)
    print(f"T: {sum(p.numel() for p in backbone.parameters())} parameters, "
          f"{backbone.n_patches} patches of {patch_size}x{patch_size}")
    start = time.time()
    model = TransformerDictionaryLearning(n_components=N_COMPONENTS, backbone=backbone)
    model.fit(X, epochs=epochs, batch_size=batch_size, lr=1e-3, seed=seed, device=device)
    fit_seconds = time.time() - start

    encoder = _encoder(model)
    encoder.fit_array(images)
    metrics = {
        "image_size": [int(height), int(width)],
        "channels": int(channels),
        "n_components": N_COMPONENTS,
        "rmse_rank4": rmse(X, model.reconstruct(X)) * 255.0,
        "rmse_T": rmse(X, model.backbone_.reconstruct(X)) * 255.0,
        "explained_variance_ratio": [float(v) for v in model.explained_variance_ratio_],
        "total_explained_variance_ratio": float(model.explained_variance_ratio_.sum()),
        "backbone_parameters": int(sum(p.numel() for p in backbone.parameters())),
        "epochs": epochs,
        "fit_seconds": round(fit_seconds, 1),
    }
    with open(results / "cartoon_model.pkl", "wb") as fh:
        pickle.dump({"backbone": backbone.cpu(), "model": model, "metrics": metrics}, fh)
    (results / "cartoon_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    return metrics


# --------------------------------------------------------------------------- plot
def plot(results: str = "results", out: str = "figures/cartoon", codes_dir=CODES_DIR,
         seed: int = 0) -> None:
    """Draw the two pictures: dictionary atoms (2 x 2) and new samples (3 x 3)."""
    results = pathlib.Path(results)
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(results / "cartoon_model.pkl", "rb") as fh:
        model = pickle.load(fh)["model"]

    images = load_cartoon(codes_dir)
    encoder = _encoder(model)
    encoder.fit_array(images)                     # geometry + coordinates_, T already fitted

    print("[TDL] dictionary atoms")
    _grid(encoder.eigen_arrays[:N_COMPONENTS], 2, 2, out / "tdl-atoms.png")
    print("[TDL] new samples: z ~ prior -> T.decode(z) -> B A")
    generated = encoder.generate(9, toimage=False, strategy="prior", random_state=seed)
    _grid(_images(encoder, generated), 3, 3, out / "tdl-images-gen.png")


def run(epochs: int = 200, **kwargs) -> None:
    """Fit and plot; keyword arguments go to ``fit``."""
    fit(epochs=epochs, **kwargs)
    plot(results=kwargs.get("results", "results"), codes_dir=kwargs.get("codes_dir", CODES_DIR))


if __name__ == "__main__":
    import fire

    fire.Fire({"run": run, "fit": fit, "plot": plot, "load_cartoon": load_cartoon})
