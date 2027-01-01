"""Image front end: :class:`TransformerDictionaryImageEncoder`.

It is an :class:`~tdl.image_encoding.ImageEncoder` (the author's original
class) whose ``model`` is a
:class:`~tdl.dictionary.TransformerDictionaryLearning`.  The original class
already gives

* ``eigens_`` / ``eigen_images``: the ``r`` rows of ``A``, the dictionary atoms,
  seen as images,
* ``reconstruct``, ``coordinates_``, ``classify``, ``generate_grid``,
* the ``ez*`` helpers that accept folders and PIL images.

This subclass only adapts the pixel units (images are ``uint8`` arrays in
``0..scale`` while the model works in ``[0, 1]``) and turns ``generate`` into
the "``T`` first, then the dictionary ``B A``" pipeline.
"""

from __future__ import annotations

import numpy as np

from .dictionary import TransformerDictionaryLearning
from .image_encoding import ImageEncoder, toimage_array, images2matrix


class TransformerDictionaryImageEncoder(ImageEncoder):
    """Image encoder whose model is ``x ~ T(x) B A`` (a Transformer dictionary).

    Arguments:
        model: a :class:`TransformerDictionaryLearning` instance.
        size: image size ``(h, w)``; inferred from the data by the ``ez*`` and
            ``*_array`` entry points when left to ``None``.
        mode: PIL mode of the images, ``'L'`` for grayscale.
        n_channels: number of channels of the images.
        scale: value of a white pixel in the arrays seen by the caller; the
            model works on ``arrays / scale``.  Use ``1.0`` if your arrays are
            already in ``[0, 1]``.
    """

    def __init__(self, model: TransformerDictionaryLearning, size=None, mode: str = "L",
                 n_channels: int = 1, scale: float = 255.0) -> None:
        super().__init__(model, size=size, mode=mode, n_channels=n_channels)
        self.scale = float(scale)

    # -- plumbing -------------------------------------------------------------
    def _matrix(self, X):
        """Accept a matrix, a batch of arrays, a PIL image or a list of PIL images."""
        from PIL import Image as _Image
        if isinstance(X, _Image.Image):
            X = [X]
        if isinstance(X, (list, tuple)) and len(X) and isinstance(X[0], _Image.Image):
            X = images2matrix(X, size=self.size)
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 3:
            X = X.reshape(len(X), -1)
        return X

    def _to_images(self, X):
        """Convert model-output vectors (``0..scale``) into PIL images."""
        if self.size is None:
            raise Exception("Attribute `size` (as the size of the images) should not be None!")
        return toimage_array(X / self.scale * 255.0, size=self.size, mode=self.mode)

    def _fit(self, X):
        """Fit the model on raw pixel vectors (called by ``_BaseEncoder.fit``)."""
        self.model.fit(np.asarray(X, dtype=np.float64) / self.scale)
        return self

    def transform(self, X):
        """Raw pixel vectors (or PIL images) -> ``r`` atom coefficients ``z``."""
        X = self._matrix(X) / self.scale
        return self.model.transform(X)

    def inverse_transform(self, Y, toimage: bool = False):
        """Atom coefficients -> pixels in ``0..scale`` (or PIL images if ``toimage``)."""
        X = self.model.inverse_transform(Y) * self.scale
        if toimage:
            return self._to_images(X)
        return X

    # -- generation -----------------------------------------------------------
    def generate(self, n: int = 1, toimage: bool = False, strategy: str = "prior",
                 random_state: int | None = None):
        """Generate new samples: ``T`` generates, then ``B A`` is applied.

        ``z ~ prior`` -> ``h = T.decode(z)`` -> ``x = h B A``.

        Arguments:
            n: number of samples.
            toimage: return PIL images instead of arrays.
            strategy: ``'prior'`` (through the decoder of ``T``), ``'code'``
                (draw the atom coefficients, decode with the dictionary) or a
                callable ``strategy(codes, n) -> codes`` that samples the code
                space, as in ``ImageEncoder.generate``.
            random_state: seed of the sampler.
        """
        if callable(strategy):
            codes = np.asarray(strategy(self.coordinates_, n), dtype=np.float64)
            X = self.model.inverse_transform(codes) * self.scale
            return self._to_images(X) if toimage else X
        X = self.model.generate(n, strategy=strategy, random_state=random_state) * self.scale
        return self._to_images(X) if toimage else X

    def generate_from_latent(self, Z, toimage: bool = False):
        """New samples from explicit backbone codes: ``T.decode(z) B A``."""
        X = self.model.generate_from_latent(Z) * self.scale
        return self._to_images(X) if toimage else X

    def generate_mix(self, latents, weights, toimage: bool = False):
        """New class samples from mixtures of backbone codes (see the model)."""
        X = self.model.generate_mix(latents, weights) * self.scale
        return self._to_images(X) if toimage else X

    def generate_grid_from_latents(self, latents, weights, rows: int | None = None,
                                   toimage: bool = True):
        """Grid of mixed-code generations; ``rows`` defaults to one row per weight."""
        weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
        X = self.generate_mix(latents, weights, toimage=False)
        rows = len(weights) if rows is None else int(rows)
        if len(weights) % rows:
            raise ValueError(f"{len(weights)} samples cannot fill {rows} rows evenly")
        return self._grid(X, rows, len(weights) // rows, toimage)

    def _grid(self, X, rows, cols, toimage):
        """Assemble ``rows * cols`` vectors (in ``0..scale``) into a grid."""
        h, w = self.size
        X = np.asarray(X, dtype=np.float64) / self.scale * 255.0
        if self.n_channels == 3:
            X = np.vstack([np.hstack([X[i * cols + j].reshape((h, w, 3)) for j in range(cols)])
                           for i in range(rows)])
        else:
            X = np.block([[X[i * cols + j].reshape((h, w)) for j in range(cols)]
                          for i in range(rows)])
        X = np.insert(X, np.arange(1, rows) * h, 255.0, axis=0)
        X = np.insert(X, np.arange(1, cols) * w, 255.0, axis=1)
        if toimage:
            from PIL import Image
            return Image.fromarray(np.clip(X, 0, 255).astype("uint8")).convert(self.mode)
        return X

    def generate_grid(self, r: int = 4, c: int = 4, toimage: bool = True, **kwargs):
        """Grid of ``r x c`` generated images (``kwargs`` go to ``generate``)."""
        X = self.generate(r * c, toimage=False, **kwargs)
        return self._grid(X, r, c, toimage)

    # -- backbone level access ------------------------------------------------
    def backbone(self):
        """The fitted backbone ``T`` (after ``fit``)."""
        return self.model.backbone_

    def backbone_images(self, images):
        """Reconstructions ``T(x)`` of PIL images, as arrays in ``0..scale``."""
        X = images2matrix(images, size=self.size)
        H = self.backbone().reconstruct(np.asarray(X, dtype=np.float64) / self.scale)
        return H * self.scale

    def codes(self, images):
        """Atom coefficients ``z = f(T(x))`` of PIL images, shape (n, r)."""
        X = images2matrix(images, size=self.size)
        return self.transform(X)
