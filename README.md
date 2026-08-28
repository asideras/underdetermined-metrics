# tail_gen_eval

Evaluation of unconditional generative image models.

## Data

`tailgen.data` loads the benchmark datasets **without any preprocessing** —
each item is a raw `PIL.Image` (converted to RGB, nothing else). Attach a
`transform` yourself when you need tensors.

### Benchmark pairs

| Pair | Inlier | OOD injection |
|------|--------|---------------|
| A | `celeba-hq-256` (`korexyz/celeba-hq-256x256`) | `afhq` (`huggan/AFHQ`) |
| B | `lsun-church` (`tglcourse/lsun_church_train`) | `lsun-bedroom` (`pcuenq/lsun-bedrooms`) |
| C | `cifar10` (torchvision) | `svhn` (torchvision) |

### Usage

```python
from tailgen.data import get_dataset, get_pair, make_loader

inlier, ood = get_pair("A", split="train")
img = inlier[0]                      # PIL.Image, 256x256, RGB

ds = get_dataset("cifar10", split="test")
loader = make_loader(ds, batch_size=64)   # yields lists of PIL images
```

Splits are resolved per repo: a requested split that a repo does not publish
falls back to the closest available one (e.g. `huggan/AFHQ` only ships `train`).

Downloads are cached under `$TAILGEN_DATA_ROOT` (default
`~/.cache/tailgen/data`).

## Metrics

`tailgen` computes, in each of three feature spaces, the Frechet distance and
the four manifold metrics (precision, recall, density, coverage).

| Space | Model | Feature | Preprocessing |
|---|---|---|---|
| Inception | `pt_inception-2015-12-05` (via `pytorch-fid`) | 2048-d pool3 | stretch to 299x299 bilinear, `[0,1]` -> `[-1,1]` |
| CLIP | `openai/clip-vit-base-patch32` | 512-d projected | short side 224 bicubic, center crop 224, CLIP mean/std |
| DINOv2 | `facebook/dinov2-large` | 1024-d CLS | short side 256 bicubic, center crop 224, ImageNet mean/std |

Inception features reproduce standard FID; the same estimator over CLIP and
DINOv2 features gives FD_CLIP and FD_DINOv2. Note that FID requires the
TF-ported weights above -- torchvision's `inception_v3` yields values that are
not comparable to published numbers, so it is only available behind an explicit
`allow_torchvision_fallback=True`.

### Canonical resolution

Datasets within a scenario have different native sizes and shapes (CelebA-HQ
256x256, AFHQ 512x512, LSUN variable with a 256 short side). Every image is
first brought to one canonical resolution -- the inlier's native size -- so
inlier, OOD and generated samples all reach the backbone the same way.
Defaults: A 256, B 256, C 32.

The rule is `mode="crop"`: resize the short side to the canonical size, then
centre-crop to square. This is the standard LSUN recipe (DDPM, ADM/guided-
diffusion, StyleGAN). It needs no per-scenario branching, because on a square
image the crop is a no-op and the operation reduces exactly to a plain resize:

| Scenario | Effect of canonicalisation |
|---|---|
| A | CelebA-HQ 256x256: no-op. AFHQ 512x512: bicubic downsample to 256. |
| B | LSUN short side is already exactly 256, so this is a **pure centre crop, no interpolation at all**. |
| C | CIFAR-10 / SVHN are both 32x32: no-op. |

`mode="stretch"` (resize to NxN ignoring aspect ratio) exists only for
ablations. It distorts non-square images, and distortion applied to one dataset
and not another correlates with the dataset label -- a shortcut cue, not a
distribution difference.

Two residual asymmetries are worth reporting rather than hiding. In A, AFHQ
reaches the backbone via 512->256->299 while CelebA goes 256->299, so AFHQ
carries one extra antialiased downsample; the `korexyz` repo ships CelebA-HQ
already at 256, so there is no higher-resolution original to equalise against.
In B, the centre crop retains 75.1% of church area vs 74.4% of bedroom area at
the median -- small enough to ignore, but measured rather than assumed.

### Usage

```python
import tailgen

results = tailgen.evaluate_scenario("A", n_samples=10_000)
print(tailgen.format_results(results))
```

Or on arbitrary image sets (e.g. real vs. generated samples):

```python
from tailgen import compare_datasets
results = compare_datasets(real_ds, generated_ds, canonical_size=256)
```

Features are cached as `.npy` under `$TAILGEN_FEATURE_CACHE`
(default `~/.cache/tailgen/data/features`), keyed by dataset, split, backbone,
canonical size and subsample seed.

## The underdetermination experiment

`experiments/underdetermination.py` sweeps a 2-D grid of failure modes and
scores each cell with the full metric battery; `experiments/plot_underdetermination.py`
turns the resulting CSVs into iso-contour figures.

For a contamination ratio `alpha` and a degradation strength `delta`, the
"generated" cloud is

    Pg = (1 - alpha) . Warp(inliers, delta)  +  alpha . anomalies

scored against a fixed reference set `Pr` of real inliers, disjoint from the
inlier pool `Pg` is built from. `|Pg| = |Pr| = N` in every cell, because FD is
biased by sample size and a grid with varying N would confound the effect with
the bias.

Where a metric's iso-contours run **diagonally**, that metric assigns the same
score to genuinely different failures -- a clean model of bad images and a good
model producing junk a fraction of the time -- and its value alone cannot tell
the two apart. `iso_pairs.csv` reports, per metric, the most widely separated
pair of cells agreeing to within 2% of the metric's range.

### The degradation: elastic warp

Two i.i.d. white-noise fields are smoothed with a Gaussian of width $\sigma$
(in pixels) and scaled by $s$, giving a displacement field measured in pixels:

$$
d_x = s\,(G_\sigma * \varepsilon_x), \qquad
d_y = s\,(G_\sigma * \varepsilon_y), \qquad
\varepsilon_x,\varepsilon_y \sim \mathcal{N}(0,1)\ \text{i.i.d. per pixel}
$$

Each output pixel is sampled from the input at its own location plus the local
displacement, bilinearly, with border padding:

$$
y(u) \;=\; x\bigl(u + d(u)\bigr),
\qquad d(u) = \bigl(d_x(u),\, d_y(u)\bigr)
$$

$s = 0$ is the exact identity. The warp moves a church's walls without making it
stop being a church — fidelity loss, not a change of content, which is exactly
the failure mode that must stay distinguishable from contamination.

### Why $s$ is not portable across scenarios

Smoothing a unit-variance white-noise field with a normalised kernel $g$ gives a
field of standard deviation $\lVert g\rVert_2$. For a separable 2-D Gaussian,
$\lVert g\rVert_2 = \lVert g_{1\mathrm{d}}\rVert_2^{2} = \sum_i g_{1\mathrm{d},i}^2$,
and in the continuous limit $\sigma \gg 1$:

$$
\lVert g\rVert_2 \;=\; \frac{1}{2\sigma\sqrt{\pi}}
$$

so each axis of the displacement has standard deviation
$\sigma_d = s\,\lVert g\rVert_2$. The magnitude
$\lvert d\rvert = \sqrt{d_x^2 + d_y^2}$ of two independent equal-scale Gaussians
is Rayleigh distributed, with mean $\sigma_d\sqrt{\pi/2}$. Hence

$$
\mathbb{E}\lvert d\rvert
\;=\; s\,\lVert g\rVert_2 \sqrt{\tfrac{\pi}{2}}
\;\approx\; \frac{s}{2\sqrt{2}\,\sigma}
\qquad \text{pixels}
$$

Holding the *shape* of the deformation fixed across resolutions means holding
$\sigma$ at a constant fraction of the image, $\sigma = cW$ with $c = 4/28$
(the 28px MNIST default). As a percentage of image width $W$:

$$
\delta\%
\;=\; \frac{100\,\mathbb{E}\lvert d\rvert}{W}
\;=\; \frac{100\,s}{2\sqrt{2}\,c\,W^{2}}
\qquad\Longleftrightarrow\qquad
s \;=\; \frac{\delta\%\; 2\sqrt{2}\,c\,W^{2}}{100}
$$

**Displacement scales as $1/W^2$, not $1/W$.** Matching $s = 40$ at 28×28 needs

$$
s \;=\; 40\left(\tfrac{256}{28}\right)^{2} \approx 3345
\qquad\text{at }256\times256,
\qquad\text{not}\qquad
40\left(\tfrac{256}{28}\right) \approx 366 .
$$

A sweep that scales $s$ linearly with resolution is ~9× too weak at 256px and
produces flat, uninformative metric surfaces. This is the single easiest way to
get this experiment wrong.

### How different image sizes are handled

The degradation axis is therefore specified as $\delta$, **the mean displacement
as a percentage of image width** — a resolution-independent unit. Each scenario
converts $\delta$ to its own $s$ using the closed form above, at its own
canonical resolution:

| Scenario | $W$ | $\sigma$ (px) | $s$ at $\delta=2\%$ | $s$ at $\delta=4\%$ | $s$ at $\delta=8\%$ |
|---|---|---|---|---|---|
| A (CelebA-HQ / AFHQ) | 256 | 36.57 | 485.75 | 971.50 | 1943.00 |
| B (LSUN church / bedroom) | 256 | 36.57 | 485.75 | 971.50 | 1943.00 |
| C (CIFAR-10 / SVHN) | 32 | 4.57 | 7.69 | 15.39 | 30.77 |

Because $d$ is strictly linear in $s$, the conversion is exact and needs no
search: one evaluation of $\lVert g\rVert_2$ fixes the whole scale. The actual
truncated, renormalised discrete kernel is used rather than the continuous
approximation $1/(2\sigma\sqrt{\pi})$, which matters at the small $\sigma$ of a
32×32 scenario where truncation bites. Verified against Monte Carlo
($n = 1024$) to within **0.25%**. Every run writes
`levels_<scenario>.csv` with the realised $\delta$ per level, so a mis-scaled
axis is visible before the GPU time is spent.

Order of operations: **canonicalise → warp → backbone preprocessing.** The warp
is applied at the scenario's canonical resolution, in image space, before any
backbone transform — so all three feature spaces see the same degraded image and
$\delta$ means the same deformation in all of them.

**One subtlety.** `torchvision`'s `gaussian_blur` pads with *reflect*, which
correlates the noise field with its own mirror image and inflates the field's
variance near the border by ~24% at these $\sigma$. The warp would then be
measurably stronger at the edges than in the middle — a confound here, because
the backbones disagree about the border: DINOv2 centre-crops it away while
Inception keeps it, so an identical $s$ would mean different *effective*
degradation per feature space. The noise field is therefore generated with a
one-kernel-half-width margin and cropped after blurring, which makes it
stationary across the image and the closed form above exact.

### How far the degradation axis may go

The warp is only a valid model of *poor fidelity* while it preserves CONTENT: a
warped church must still be a church. Otherwise the cell is contamination in
disguise and the two axes stop being independent -- which is the one assumption
the whole experiment rests on. This is a judgement about images, not a number,
so `experiments/degradation_examples.py` writes the strips out and the runner
renders them BEFORE the sweep.

Inspecting them puts the ceiling at **`delta` = 8%**:

| `delta` | verdict |
|---|---|
| 1-4% | visible warp, content plainly intact -- moderate fidelity loss |
| 8% | severe: faces badly distorted, church spires bent, but still unmistakably a face / a church. The limit. |
| 16% | **content destroyed** -- a CelebA face is no longer a face. Do not use. |
| 32% | abstract smear. |

The default axis therefore stops at 8%. Raising it requires re-checking
`figures/<scenario>_degradation.png` first.

Because `d` is strictly linear in `s`, the conversion is exact and needs no
search: one closed-form evaluation of `||g||_2` fixes the whole scale. The
actual truncated, renormalised kernel is used rather than the continuous
approximation, so the conversion stays exact at the small `sigma` of a 32x32
scenario where truncation bites. Verified against Monte Carlo to within 0.25%.
Every run writes `levels_<scenario>.csv` with the realised `delta` per level, so
a mis-scaled axis is visible before the GPU time is spent.

Order of operations: **canonicalise -> warp -> backbone preprocessing**. The warp
is applied at the scenario's canonical resolution, in image space, before any
backbone transform -- so all three feature spaces see the same degraded image,
and `delta` means the same deformation in all of them.

One subtlety worth knowing: `torchvision`'s `gaussian_blur` pads with *reflect*,
which correlates the noise field with its own mirror image and inflates the
field's variance near the border by ~24% at these sigmas. The warp would then be
measurably stronger at the edges than in the middle -- a confound here, because
the backbones disagree about the border (DINOv2 centre-crops it away, Inception
keeps it), so identical `s` would mean different effective degradation per
feature space. The noise field is therefore generated with a one-kernel-half-width
margin and cropped after blurring, which makes it stationary across the image and
the closed form above exact.

### Running it

Scenarios are sharded across the visible GPUs, one worker process pinned per
GPU pulling from a shared queue -- so 3 scenarios on 2 GPUs runs 2 then 1, and 4
scenarios on 2 GPUs runs 2 and 2.

```bash
python experiments/underdetermination.py --n 10000
python experiments/plot_underdetermination.py --in ./output/underdetermination
```

Features are embedded once per (backbone, `delta`) and then sliced -- embedding
is per-sample and stateless, so a slice of the features equals the features of
the slice. That is `|backbones| . (|delta| + 2)` passes for the whole grid
instead of `|backbones| . |alpha| . |delta|`.
