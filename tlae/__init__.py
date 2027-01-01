"""Transformer Linear Autoencoder (TLAE).

A linear autoencoder with ``r`` features whose input is the reconstruction
``T(x)`` of an attention-based (Transformer/BERT-style) model:

    x ~ mu_x + (T(x) - mu_T) B A,    B: p x r,  A: r x p,

that is ``x ~ sum_i a_i f_i(T(x))``.  See :mod:`tlae.model` for the estimator
and :mod:`tlae.image` for the image front end.
"""

from .backbone import IdentityBackbone, TransformerAutoencoder
from .image import TransformerLinearImageEncoder
from .image_encoding import ImageEncoder
from .model import TransformerLinearAE, fit_linear_autoencoder

__all__ = [
    "IdentityBackbone",
    "ImageEncoder",
    "TransformerAutoencoder",
    "TransformerLinearAE",
    "TransformerLinearImageEncoder",
    "fit_linear_autoencoder",
]
__version__ = "0.1.0"
