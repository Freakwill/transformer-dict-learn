# transformer-dict-learn

**Transformer Dictionary Learning (TDL)** — dictionary learning where the decoder is linear (the dictionary) and the encoder is nonlinear, built on an attention model:

```
x  ~  sum_i z_i a_i  =  D z          D = A^T,  atoms a_i = rows of A   (p-dim, i = 1..r)
z  =   f(T(x)) =  B^T (T(x) - mu_T)  codes from the attention model T
```

equivalently, in one line,

```
x  ~  mu_x + (T(x) - mu_T) B A       B: p x r,   A: r x p
```

* `A` (`r x p`) is the **dictionary**: its `r` rows `a_i` are the atoms (the
  "feature images"), and decoding is the linear map `z -> z A`;
* `T: R^p -> R^p` is a **Transformer autoencoder** (patch Transformer,
  BERT/ViT-style self-attention encoder-decoder) trained by reconstruction error,
  and `z_i = b_i . (T(x) - mu_T)` are the atom coefficients read off its
  reconstruction through the columns of `B`.

The word *linear* belongs to the decoder only: `z -> x` is a linear combination
of atoms, which is exactly dictionary learning; the encoder is `T` followed by a
linear projection and is therefore nonlinear.  Compared with

* **PCA** — orthogonal atoms, codes are linear in `x`, closed form;
* **NMF** — nonnegative atoms and codes;
* **classic (sparse) dictionary learning** — atoms learned by alternating
  minimisation together with sparse codes,

this model keeps a *learned* dictionary `A` (closed form, like PCA) but makes
the codes a nonlinear function of `x` through `T`.  With `T = identity` it is
exactly PCA (`tests/test_model.py::test_identity_backbone_recovers_pca`), so
every difference measured here comes from `T`.

## Model and fitting

Objective (`H = T(X)`, `x` centred):

```
min_{B, A}  ||X - H B A||_F^2      s.t.  rank(B A) <= r
```

This is a reduced-rank least-squares problem and has a **global closed-form
solution** — no gradient descent for the dictionary:

1. least-squares regression of `X` on `T(X)`:  `G = (H^T H)^{-1} H^T X`,
2. rank-`r` truncation of the fitted values `X_fit = H G`:  the right singular
   vectors of `X_fit` are the leading eigenvectors of
   `C^T M^{-1} C` with `M = H^T H`, `C = H^T X`,
3. `A = V_r^T` (orthonormal atoms, ordered by captured variance),
   `B = G V_r`.

Only `p x p` moments are used when `n >= p` (`p = 784` for Fashion-MNIST,
`r = 4`); for `n < p` the same solution is computed in the sample space
(`fit_dictionary_dual`), so no `p x p` matrix is formed.  The variance carried
by the atoms is `sum_i lambda_i / ||X||_F^2` in closed form.  The backbone `T`
itself is trained by ordinary reconstruction MSE (AdamW, cosine schedule).

One caveat of the unconstrained closed form: the dictionary is the rank-`r`
truncation of the least-squares fit of `X` on `T(X)`, so it **coincides with
PCA** whenever that fit is (nearly) exact — automatically for `n < p`, and
otherwise when `T` reconstructs the training images almost perfectly.  Both
regimes are easy to reach (see the two experiments below); `T` then only changes
the generation route.  Making `T` matter inside the dictionary needs extra
constraints on the codes (e.g. an `L1` term) or on the atoms.

## Install

```bash
git clone git@github.com:Freakwill/transformer-dict-learn.git
cd transformer-dict-learn
pip install -r requirements.txt
pip install -e .
```

## API (scikit-learn style)

```python
import numpy as np
from tdl import TransformerAutoencoder, TransformerDictionaryLearning

X_train = ...   # (n, 784) float in [0, 1]
X_test = ...

# T: patch Transformer autoencoder (self-attention over 4x4 patches)
backbone = TransformerAutoencoder(image_size=28, patch_size=4, d_model=64,
                                  n_heads=4, n_encoder_layers=3, latent_dim=64)

model = TransformerDictionaryLearning(n_components=4, backbone=backbone)
model.fit(X_train, epochs=25)           # fits T, then dictionary A and code map B

Z      = model.transform(X_test)        # (n, 4)  atom coefficients z = f(T(x))
X_hat  = model.inverse_transform(Z)     # (n, 784) linear combination of atoms
model.reconstruct(X_test)               # same thing, in one call
model.components_                       # A: (4, 784), rows = atoms (dictionary D = A.T)
model.B_                                # B: (784, 4), the code map
model.explained_variance_ratio_         # variance carried by each atom
model.reconstruction_error(X_test)      # RMSE

# generation: T generates first, then the dictionary is applied
samples = model.generate(16, strategy="prior")             # z ~ prior -> T.decode(z) -> B A
samples = model.generate_mix(class_codes, [[0.5, 0.5]])    # mix codes of T, then B A
```

### Image front end (inherits `ImageEncoder` from `image_encoding.py`)

`TransformerDictionaryImageEncoder` is a subclass of the original `ImageEncoder`
([`tdl/image_encoding.py`](tdl/image_encoding.py), a vendored copy of
`image_encoding.py`), so it keeps `eigen_images`, `coordinates_`, `reconstruct`,
`generate_grid`, `classify`, the `ez*` folder helpers, ...

```python
from tdl import TransformerDictionaryImageEncoder

enc = TransformerDictionaryImageEncoder(model, size=(28, 28), mode="L", scale=255.0)
enc.fit_array(images)                  # uint8 (n, 28, 28) images
enc.eigen_images                       # the r atoms (rows of A) as PIL images
enc.codes(images)                      # atom coefficients (n, r)
enc.generate_grid(4, 4)                # PIL grid of 16 new samples
enc.reconstruct(images, toimage=True)  # rank-r reconstructions
enc.ezfit(folder="some/folder/of/images")   # folder entry points of the original class
```

`scale` is the value of a white pixel in your arrays: the model itself works in
`[0, 1]`, so pass `scale=1.0` when your arrays are already normalised.

## Fashion-MNIST experiment

```bash
python experiments/fashion_mnist.py main --epochs=25
```

`experiments/fashion_mnist.py` fits `T` on the 60 000 training images, fits the
`r = 4` dictionary, compares against PCA and draws the figures below.  The
checkpoint (`results/model.pkl`) is ignored by git; `fit` and `plot` can be run
separately.

### Numbers

Fashion-MNIST, 60 000 train / 10 000 test images in `[0, 1]`, one seed, `r = 4`.
`T`: 413 456 parameters, 25 epochs (444 s on an M5 Pro via MPS), test
RMSE 0.0923 (MSE 8.5e-3).

| model | test RMSE | variance captured |
|---|---|---|
| `T(x) B A`, r = 4 (this model) | **0.1915** | 57.69 % (29.02 / 17.74 / 6.00 / 4.94) |
| PCA(4) on the pixels | **0.1913** | 57.77 % (29.03 / 17.76 / 6.02 / 4.96) |
| PCA(4) on `T(x)` | 0.1916 | — |
| PCA(r) for reference: r = 2 / 8 / 16 / 32 | 0.2147 / 0.1631 / 0.1430 / 0.1231 | — |

Noisy test inputs (Gaussian noise of standard deviation `sigma` added to the
image, RMSE measured against the clean image):

| sigma | 0.0 | 0.1 | 0.2 | 0.3 | 0.4 |
|---|---|---|---|---|---|
| PCA(4) | 0.1913 | 0.1922 | 0.1952 | 0.2004 | 0.2077 |
| `T(x) B A`, r = 4 | 0.1915 | 0.1924 | 0.1973 | 0.2060 | 0.2165 |
| `T(x)` alone | 0.0923 | 0.1169 | 0.1560 | 0.1916 | 0.2235 |

Reading: on clean Fashion-MNIST the rank-4 dictionary on `T(x)` lands within
0.1 % of PCA(4) and is slightly worse under input noise.  That is expected
rather than a bug: `T` is a reconstruction map, not a denoiser, and it stays
close to the identity here (`T`'s own RMSE is 0.092 while the rank-4 residual is
0.19), so the fitted values `T(X) G` are close to `X` and the model degenerates
towards PCA.  What `T` adds in this experiment is the generative route — the
latent codes of `T` can be sampled (`samples.png`) and mixed
(`new_classes.png`), and the dictionary then decodes the generated image onto
the span of its `r` atoms.  See `results/metrics.json` and `results/noise.json`
for the raw numbers.

### Figures

**The 4 atoms (rows of `A`, `r = 4`)** — `results/feature_maps.png`; the same
atoms as images through the old interface: `results/atoms/0.jpg` ...
`results/atoms/3.jpg` (`enc.eigen_images`).  Atom 1 carries 29.0 % of the
variance of `X`, atom 4 carries 4.9 %.

![feature maps](results/feature_maps.png)

**Reconstructions** — `x`, `T(x)`, the rank-4 reconstruction `T(x) B A`, and
`PCA(4)` on the pixels — `results/reconstructions.png`

![reconstructions](results/reconstructions.png)

**New samples**: `z ~ N(mean_k, cov_k)` of the `T` code of class `k`, then
`T.decode(z)`, then the dictionary `B A` — `results/samples.png`.  Rows are the
10 classes (temperature 0.5); sampling the *global* latent Gaussian instead of
the per-class ones gives blurrier blobs, because a deterministic autoencoder has
no reason to fill the latent space (`results/generated_prior.png`,
`model.generate(strategy="prior")`).

![samples](results/samples.png)
![prior samples](results/generated_prior.png)

**New classes**: mix the `T` codes of two classes,
`z(a) = (1 - a) z_A + a z_B`, decode with `T`, then apply `B A` —
`results/new_classes.png`.  The rows are class pairs (T-shirt/top + Ankle boot,
Pullover + Bag, Dress + Sneaker, Coat + Trouser, Shirt + Ankle boot), the
columns go from `a = 0` to `a = 1`; intermediate `a` gives hybrid shapes that
belong to neither class.

![new classes](results/new_classes.png)

**Noise robustness** — `results/noise_robustness.png`

![noise](results/noise_robustness.png)

**Backbone training curve** — `results/backbone_training.png`

![training](results/backbone_training.png)

## Cartoon-avatar experiment (100 small images)

```bash
python experiments/cartoon.py run --epochs=200                              # 64 x 64 RGB tiles
python experiments/cartoon.py run --epochs=300 --size=8 --channel=0         # 8 x 8 grayscale tiles
```

Data: the 100 small images of `data/cartoon.png` (10 x 10 blocks, head-and-
shoulder cartoon avatars) read with `datasets.cartoon_images` of
`~/Folders/mybooks/statistical-learning-abc/codes`, and the protocol of
`image-pca-nmf.py` from the same folder: fit through `ImageEncoder.fit_array`,
draw the 4 components as a 2 x 2 grid with `utils.make_grid_image` +
`utils.image_clip`, draw 9 generated samples as a 3 x 3 grid.  The four models
are PCA, NMF, NLPCA (all three from `image-pca-nmf.py`) and this package's
Transformer dictionary.  The tiles are resized to square (64 x 64) because `T`
is a patch Transformer with a square image size.

RMSE of the rank-4 reconstruction of the 100 tiles (pixel units, 0..255):

| model | 64 x 64 RGB (p = 12288) | 8 x 8 gray (p = 64) |
|---|---|---|
| PCA(4) | 67.28 | 30.77 |
| NMF(4) | 69.93 | 33.02 |
| NLPCA(4) | 98.59 | 96.31 |
| T(x) B A, r = 4 | **67.28** | **30.78** |
| `T(x)` alone (no dictionary) | 55.49 | 5.36 |

Reading: here the rank-4 dictionary of TDL **is** PCA (to ~1e-9 in RMSE and in
variance ratio 0.27499 vs 0.27499 on the RGB tiles).  In the closed form the
dictionary is the rank-`r` truncation of the least-squares fit of `X` on `T(X)`,
so it coincides with PCA whenever that fit is (nearly) exact: for `n < p` this
is automatic (`H = T(X)` has full row rank, `X_fit = X`), and otherwise it holds
when `T` reconstructs the `n` training images almost perfectly — which is what
happens on the 8 x 8 tiles (`T` RMSE 5.4/255 versus 30.8 for PCA(4)).  `T` alone
compresses these 100 images much better than PCA(4) (55.5 versus 67.3 on the RGB
tiles), but its 4-dimensional linear read-out does not.  What the Transformer
adds on this data is again the generation route (see the `tdl-images-gen-*.png`
grids) — and the dictionary-only sampling with the normalizing flow of
`image-pca-nmf.py` gives avatar-like samples too.

Figures in `figures/cartoon/` (RGB tiles) and `figures/cartoon-8x8/` (gray tiles):

| 64 x 64 RGB | 8 x 8 gray |
|---|---|
| `pca-eigen-images.png`, `nmf-topic-images.png`, `nlpca-eigen-images.png`, `tdl-atoms.png` | same four files |
| `pca-images-gen.png` (gamma sampling + clip, as in `_eigen`) | same |
| `nmf-images-gen.png`, `nlpca-images-gen.png`, `tdl-images-gen-code.png` (normalizing-flow sampling of the codes, as in `_topic` / `_nleigen`) | same |
| `tdl-images-gen-transformer.png` (`z ~ prior -> T.decode(z) -> B A`) | same |

![cartoon PCA eigen-images](figures/cartoon/pca-eigen-images.png)
![cartoon NMF topics](figures/cartoon/nmf-topic-images.png)
![cartoon TDL atoms](figures/cartoon/tdl-atoms.png)
![cartoon PCA generation](figures/cartoon/pca-images-gen.png)
![cartoon TDL generation through T](figures/cartoon/tdl-images-gen-transformer.png)

## Repository layout

```
tdl/
    backbone.py        TransformerAutoencoder (patch Transformer AE) and IdentityBackbone
    dictionary.py      TransformerDictionaryLearning: closed-form reduced-rank least squares
    image.py           TransformerDictionaryImageEncoder(ImageEncoder)
    image_encoding.py  vendored copy of the original image_encoding.py
experiments/
    fashion_mnist.py   Fashion-MNIST (fit / plot / main)
    cartoon.py         the 100 cartoon tiles of image-pca-nmf.py (PCA, NMF, NLPCA, TDL)
tests/
    test_model.py          solver optimality, PCA limit, canonical form, sklearn API
    test_image_encoder.py  inheritance, atom images, generation, folder helpers
```

## Tests

```bash
pytest
```

The solver test checks the closed form against multi-start `scipy.optimize`
runs on `(B, A)` and against random rank-r maps; the PCA-limit test checks that
`IdentityBackbone` reproduces `sklearn.decomposition.PCA` exactly.

## Notes

* `B` and `A` are only defined up to a change of basis of the `r`-dimensional
  code; the SVD canonicalisation used here (`A` orthonormal, ordered by captured
  variance) is the PCA convention.
* The codes here are **dense** (`z = f(T(x))`, no sparsity penalty).  Adding an
  `L1` penalty on `z` would turn this into sparse dictionary coding with an
  attention-based encoder; a non-negativity constraint on the atoms would give
  the NMF analogue.  Neither is implemented, and as noted above the
  unconstrained closed form collapses to PCA whenever the least-squares fit of
  `X` on `T(X)` is exact.
* `TransformerAutoencoder(..., in_channels=3)` handles colour images;
  `TransformerDictionaryImageEncoder(..., mode="RGB", n_channels=3)` and its
  `generate(strategy=callable)` (sampling the code space, as in
  `ImageEncoder.generate`) cover the image front end.
* `T` can be replaced by any object with `fit` / `reconstruct` / `encode` /
  `decode` / `sample_latent`; only these methods are used.
