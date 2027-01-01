"""Tests for the image front end (inherits the author's `ImageEncoder`)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tdl import TransformerAutoencoder, TransformerDictionaryLearning, TransformerDictionaryImageEncoder
from tdl.image_encoding import ImageEncoder


@pytest.fixture(scope="module")
def images():
    """48 synthetic 8x8 uint8 images: bars, blocks and gradients."""
    rng = np.random.default_rng(0)
    data = []
    for k in range(48):
        pattern = np.zeros((8, 8))
        if k % 3 == 0:
            row = rng.integers(2, 7)
            pattern[max(row - 1, 0):row + 1, :] = 1.0
        elif k % 3 == 1:
            pattern[:, rng.integers(2, 6):] = rng.uniform(0.3, 1.0)
        else:
            pattern = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 0.5, 8))
        data.append(pattern)
    images = np.stack(data)
    images = images / images.max() * 255.0
    return images.astype(np.uint8)


@pytest.fixture(scope="module")
def fitted(images):
    backbone = TransformerAutoencoder(image_size=8, patch_size=4, d_model=16, n_heads=2,
                                      n_encoder_layers=1, n_decoder_layers=1, d_ff=32,
                                      latent_dim=8)
    backbone.fit(images.reshape(len(images), -1) / 255.0, epochs=3, batch_size=16,
                 lr=3e-3, device="cpu", seed=0, verbose=False)
    model = TransformerDictionaryLearning(n_components=3, backbone=backbone).fit(
        images.reshape(len(images), -1) / 255.0)
    encoder = TransformerDictionaryImageEncoder(model, scale=255.0)
    encoder.fit_array(images)
    return encoder


def test_inheritance(fitted):
    assert isinstance(fitted, ImageEncoder)
    assert isinstance(fitted, TransformerDictionaryImageEncoder)
    assert fitted.model.n_components == 3


def test_fit_array_sets_geometry(fitted, images):
    assert fitted.size == (8, 8)
    assert fitted.mode == "L"
    assert fitted.n_channels == 1
    assert fitted.coordinates_.shape == (len(images), 3)


def test_atom_images_and_codes(fitted, images):
    atoms = fitted.eigen_images            # rows of A = dictionary atoms
    assert len(atoms) == 3
    assert all(im.size == (8, 8) for im in atoms)
    codes = fitted.codes([Image.fromarray(im) for im in images[:4]])
    assert codes.shape == (4, 3)
    assert np.allclose(codes, fitted.coordinates_[:4], rtol=1e-3, atol=1e-3)


def test_reconstruct_and_error(fitted, images):
    recon = fitted.reconstruct(images, toimage=True)
    assert recon.shape == (len(images), 8, 8)
    recon_array = fitted.reconstruct_array(images.reshape(len(images), 8, 8), toimage=False)
    assert recon_array.shape == (len(images), 64)
    errors = fitted.error([Image.fromarray(im) for im in images[:5]])
    assert errors.shape == (5,)
    assert np.isfinite(errors).all() and (errors > 0).all()


def test_inverse_transform_units(fitted, images):
    codes = fitted.transform(images.reshape(len(images), -1))
    pixels = fitted.inverse_transform(codes)
    assert pixels.shape == (len(images), 64)
    assert np.isfinite(pixels).all()
    # the linear decoder may extrapolate a little outside the uint8 range
    assert pixels.max() <= 400 and pixels.min() >= -100
    as_images = fitted.inverse_transform(codes[:2], toimage=True)
    assert as_images.shape == (2, 8, 8)  # `toimage_array` returns an array of arrays


def test_generate(fitted, images):
    arrays = fitted.generate(5)
    assert arrays.shape == (5, 64)
    as_images = fitted.generate(3, toimage=True)
    assert as_images.shape == (3, 8, 8)
    grid = fitted.generate_grid(2, 3)
    assert grid.size == (3 * 8 + 2, 2 * 8 + 1)
    code = fitted.generate(4, strategy="code", random_state=0)
    assert code.shape == (4, 64)
    # callable strategies sample the code space, as in ImageEncoder.generate
    mean_codes = fitted.generate(2, strategy=lambda codes, n: np.zeros((n, codes.shape[1])))
    assert mean_codes.shape == (2, 64)
    assert np.allclose(mean_codes[0], mean_codes[1])


def test_generate_mix_and_latents(fitted):
    latents = fitted.backbone().sample_latent(3, random_state=0)
    from_latents = fitted.generate_from_latent(latents)
    assert from_latents.shape == (3, 64)
    weights = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])
    mixed = fitted.generate_mix(latents, weights)
    assert mixed.shape == (2, 64)
    weights = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0],
                        [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    grid = fitted.generate_grid_from_latents(latents, weights, rows=2)
    assert grid.size == (2 * 8 + 1, 2 * 8 + 1)  # 2 rows x 2 columns with separators


def test_backbone_images(fitted, images):
    out = fitted.backbone_images([Image.fromarray(im) for im in images[:4]])
    assert out.shape == (4, 64)
    assert out.min() >= 0.0 and out.max() <= 255.0


def test_ezfit_folder(tmp_path):
    """The folder entry point of the original script works on saved images."""
    rng = np.random.default_rng(1)
    for k in range(12):
        array = (rng.uniform(0, 255, (8, 8))).astype(np.uint8)
        Image.fromarray(array).convert("L").save(tmp_path / f"{k}.jpg")

    backbone = TransformerAutoencoder(image_size=8, patch_size=4, d_model=16, n_heads=2,
                                      n_encoder_layers=1, n_decoder_layers=1, d_ff=32,
                                      latent_dim=8)
    backbone.fit(np.random.default_rng(0).uniform(0, 1, (32, 64)), epochs=1, batch_size=32,
                 device="cpu", verbose=False)
    model = TransformerDictionaryLearning(n_components=2, backbone=backbone)
    encoder = TransformerDictionaryImageEncoder(model)
    encoder.ezfit(folder=tmp_path)
    assert encoder.size == (8, 8)
    assert encoder.coordinates_.shape == (12, 2)
    assert encoder.generate(2, toimage=True).shape == (2, 8, 8)


def test_rgb_backbone():
    """A colour backbone works on (n, 3 * h * w) arrays and RGB image grids."""
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, (16, 8, 8), dtype=np.uint8)   # placeholder shape used below
    rgb = np.stack([images, 255 - images, (images // 2).astype(np.uint8)], axis=-1)
    X = rgb.reshape(len(rgb), -1).astype(np.float32) / 255.0

    backbone = TransformerAutoencoder(image_size=8, patch_size=4, in_channels=3, d_model=16,
                                      n_heads=2, n_encoder_layers=1, n_decoder_layers=1,
                                      d_ff=32, latent_dim=8)
    backbone.fit(X, epochs=1, batch_size=8, device="cpu", verbose=False)
    assert backbone.reconstruct(X).shape == X.shape

    model = TransformerDictionaryLearning(n_components=2, backbone=backbone).fit(X)
    encoder = TransformerDictionaryImageEncoder(model, mode="RGB", n_channels=3, scale=255.0)
    encoder.fit_array(rgb)
    assert encoder.size == (8, 8)
    assert encoder.n_channels == 3
    assert encoder.coordinates_.shape == (len(rgb), 2)
    assert len(encoder.eigen_images) == 2 and encoder.eigen_images[0].mode == "RGB"
    assert encoder.generate(2, toimage=True).shape == (2, 8, 8, 3)


def test_rectangular_backbone():
    """Rectangular, non-divisible image sizes are padded internally and cropped back."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (8, 3 * 10 * 7)).astype(np.float32)
    backbone = TransformerAutoencoder(image_size=(10, 7), patch_size=4, in_channels=3, d_model=16,
                                      n_heads=2, n_encoder_layers=1, n_decoder_layers=1,
                                      d_ff=32, latent_dim=8)
    assert backbone.image_size == (10, 7)
    assert (backbone.padded_height, backbone.padded_width) == (12, 8)
    assert backbone.n_patches == 6
    backbone.fit(X, epochs=1, batch_size=4, device="cpu", verbose=False)
    assert backbone.reconstruct(X).shape == X.shape

    model = TransformerDictionaryLearning(n_components=2, backbone=backbone).fit(X)
    assert model.reconstruct(X).shape == X.shape
    encoder = TransformerDictionaryImageEncoder(model, size=(10, 7), mode="RGB", n_channels=3)
    assert encoder.eigen_arrays.shape == (2, 10, 7, 3)
