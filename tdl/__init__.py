"""Transformer Dictionary Learning (TDL).

Dictionary learning with a linear decoder (the dictionary ``A``, whose rows are
the atoms / feature images) and a nonlinear encoder built on an attention model
``T``:

    x ~ mu_x + (T(x) - mu_T) B A,    B: p x r,  A: r x p,
    x ~ sum_i a_i f_i(T(x)),         f_i(T(x)) = b_i . (T(x) - mu_T).

With ``T = identity`` the model is exactly PCA.  See :mod:`tdl.dictionary` for
the estimator and :mod:`tdl.image` for the image front end.
"""

from .backbone import IdentityBackbone, TransformerAutoencoder
from .dictionary import TransformerDictionaryLearning, fit_dictionary, fit_dictionary_dual
from .image import TransformerDictionaryImageEncoder
from .image_encoding import ImageEncoder

__all__ = [
    "IdentityBackbone",
    "ImageEncoder",
    "TransformerAutoencoder",
    "TransformerDictionaryImageEncoder",
    "TransformerDictionaryLearning",
    "fit_dictionary",
    "fit_dictionary_dual",
]
__version__ = "0.1.0"
