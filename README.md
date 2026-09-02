# tail_gen_eval

Evaluation of unconditional generative image models.

## Data

`tailgen.data` loads the benchmark datasets **without any preprocessing** —
each item is a raw `PIL.Image` (converted to RGB, nothing else). Attach a
`transform` yourself when you need tensors.

### Benchmark pairs

| Pair | Inlier | OOD injection |
|------|--------|---------------|
| `ood-faces` | `celeba-hq-256` (`korexyz/celeba-hq-256x256`) | `afhq` (`huggan/AFHQ`) |
| `ood-scenes` | `lsun-church` (`tglcourse/lsun_church_train`) | `lsun-bedroom` (`pcuenq/lsun-bedrooms`) |
| `attribute-bald` | `celeba-male-haired` (`tpremoli/CelebA-attrs`) | `celeba-male-bald` (same source, held-out attribute) |

### Usage

```python
from tailgen.data import get_dataset, get_pair

inlier, ood = get_pair("ood-faces", split="train")
img = inlier[0]                      # PIL.Image, 256x256, RGB

ds = get_dataset("celeba-male-bald", split="train")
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
Defaults: `ood-faces` 256, `ood-scenes` 256, `attribute-bald` 218,
`attribute-glasses` 218, `count-shapes` 256.

The rule is `mode="crop"`: resize the short side to the canonical size, then
centre-crop to square. This is the standard LSUN recipe (DDPM, ADM/guided-
diffusion, StyleGAN). It needs no per-scenario branching, because on a square
image the crop is a no-op and the operation reduces exactly to a plain resize:

| Scenario | Effect of canonicalisation |
|---|---|
| `ood-faces` | CelebA-HQ 256x256: no-op. AFHQ 512x512: bicubic downsample to 256. |
| `ood-scenes` | LSUN short side is already exactly 256, so this is a **pure centre crop, no interpolation at all**. |
| `attribute-bald` | CelebA 178x218: `mode="stretch"` to 218, see below. |
| `attribute-glasses` | CelebA 178x218: `mode="stretch"` to 218, same as its sibling. |
| `count-shapes` | rendered square at 256: no-op. |

`mode="stretch"` distorts non-square images, and a distortion applied to one
dataset and not another correlates with the dataset label -- a shortcut cue, not
a distribution difference. That argument does not reach the `attribute-*`
scenarios: both pools there are rows of ONE source and every image is 178x218,
so the stretch is a fixed class-independent map and cannot carry label
information. It is used there because the centre crop of a 178x218 frame drops
the top 11% of the height -- the crown of the head, which is exactly the region
the held-out attribute lives in.

Two residual asymmetries are worth reporting rather than hiding. In A, AFHQ
reaches the backbone via 512->256->299 while CelebA goes 256->299, so AFHQ
carries one extra antialiased downsample; the `korexyz` repo ships CelebA-HQ
already at 256, so there is no higher-resolution original to equalise against.
In `ood-scenes`, LSUN frames vary in aspect ratio, so the centre crop discards a
different fraction of every image; over 1200 images per pool it retains
71.5% +- 8.8% of church area against 72.2% +- 11.9% of bedroom area -- the same
in the mean, so the crop carries no label information. Re-measure with
`python experiments/preprocess_trace.py --survey 1200`.

### Usage

Everything runs through `experiments/`. Features are embedded once into a
scenario cache and every metric is then scored off it:

```bash
./scripts/build_caches.sh     # once: image -> feature, all scenarios x backbones
./scripts/sweep_grids.sh      # seconds: score the (alpha, delta) grid, plot it
```

To add a metric, register it in `tailgen/metrics/registry.py` and re-run the
sweep with `METRICS="fd prdc yourmetric"` -- no re-embedding.

## The underdetermination experiment

`scripts/sweep_grids.sh` scores a 2-D grid of failure modes and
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
| `ood-faces` (CelebA-HQ / AFHQ) | 256 | 36.57 | 485.75 | 971.50 | 1943.00 |
| `ood-scenes` (LSUN church / bedroom) | 256 | 36.57 | 485.75 | 971.50 | 1943.00 |
| `attribute-bald` (CelebA haired / bald) | 218 | 31.14 | 352.04 | 704.08 | 1408.17 |

Because $d$ is strictly linear in $s$, the conversion is exact and needs no
search: one evaluation of $\lVert g\rVert_2$ fixes the whole scale. The actual
truncated, renormalised discrete kernel is used rather than the continuous
approximation $1/(2\sigma\sqrt{\pi})$, which matters wherever $\sigma$ is small
enough for truncation to bite. Verified against Monte Carlo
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
./scripts/build_caches.sh          # once: image -> feature
./scripts/sweep_grids.sh           # seconds: score the grid and plot it
python experiments/plot_underdetermination.py --in ./output/underdetermination
```

Features are embedded once per (backbone, `delta`) and then sliced -- embedding
is per-sample and stateless, so a slice of the features equals the features of
the slice. That is `|backbones| . (|delta| + 2)` passes for the whole grid
instead of `|backbones| . |alpha| . |delta|`.

## Running your own method against the finished baselines

Both experiments are complete for the competitive metrics (`fd`, `prdc`) and
the AD battery. A candidate method has to be scored on **the same inputs**, and
the baselines must not be recomputed while doing it -- re-running them costs
minutes only to reproduce numbers that already exist, and gives a stray flag the
chance to change them.

Two runners do this. Neither writes to `output/underdetermination/` or
`output/ad_separability/`; both copy the finished results forward and add
columns/rows, and both refuse to proceed if the inputs do not line up.

```bash
./scripts/run_method.sh        # the (alpha, delta) grid    -> output/method/
./scripts/run_method_ad.sh     # the separability study     -> output/method_ad/
```

### The method and its parameters

The candidate is `over_rep` -- local over-representation S(x), aggregated by the
plain mean of the top q. Both experiments read the same two knobs, passed as
environment variables:

| knob | default | meaning |
|---|---|---|
| `SCORE_K` | 50 | neighbourhood size k for S(x) |
| `SCORE_Q` | 0.1 | tail fraction: the aggregator is the mean of the top q (grid only) |

```bash
SCORE_K=200 ./scripts/run_method.sh
SCORE_K=200 ./scripts/run_method_ad.sh          # keep the two in step
SCORE_K=100 SCORE_Q=0.2 ./scripts/run_method.sh
```

**Set `SCORE_K` the same in both**, or the AD study and the grid are measuring
different statistics. The AD study puts k in the scorer's name
(`S(x) over-representation (k=200)`), so two values of k merge into the finished
CSV as distinct rows and plot side by side; the grid does not, so a second k
overwrites the first unless you also change `OUT`.

Why 50 and not PRDC's 5: S is a neighbourhood *fraction*, so k fixes its
resolution. At k=5 it takes six distinct values and its null tail sits at 0.86,
leaving 0.14 of headroom before saturation. Measured at delta=0 on
`ood-faces`/CLIP, the alpha=0 -> 0.1 span is 0.15 at k=5 against 0.38 at k=50.

Everything else is the usual sweep axis:

```bash
SCENARIOS=ood-faces BACKBONES=clip ./scripts/run_method.sh   # one slice
METHODS="mymetric" ./scripts/run_method.sh                   # a different registry entry
```

To swap the method itself, register it in `tailgen/metrics/registry.py` and pass
its name as `METHODS`; for the AD study, add it to `NEW_SCORERS` in
`experiments/ad_separability.py` and pass `SCORERS`.

The `(alpha, delta)` axes are read back **out of** `grid_<scenario>.csv` rather
than restated on the command line -- restating them is how two runs silently
stop being the same experiment. The merge then asserts, per scenario and
backbone, that the method's cells agree with the finished run's on
`scenario, alpha, delta_pct, n_inliers, n_anomalies, n_total`, that `s_in`
agrees to round-off, that no cell came back without a value, and finally that
the finished columns survived the round-trip byte for byte. Any of those
failing is an error, not a warning.

Outputs, under `output/method/`:

| file | what it is |
|---|---|
| `grid_<scenario>.csv` | the finished grid plus `<backbone>_<method>` columns |
| `<scenario>_overview.png` | the paper's figure, method appended rightmost |
| `<method>_verticality.png` | **the summary**: verticality of every metric, all scenarios, candidate in colour |
| `alpha_response_delta0.csv` | the delta=0 slice: how much of each metric's range is spent on alpha |
| `<method>_contours.png` | the candidate's own iso-contours, scenario x backbone |
| `method_vs_baseline.csv` | candidate vs the most vertical baseline in the same feature space |
| `verticality.csv`, `iso_pairs.csv` | as in the main run |

### The separability study

```bash
SCORERS="My detector" ./scripts/run_method_ad.sh
```

`--merge` carries every finished row through untouched and **errors** if the run
would recompute one of them, so only the new detector is fitted. The eight
baselines and the supervised ceiling stay exactly as they were measured.

One thing to get right. The battery is fitted on L2-normalised, standardised
features; the set-level metrics in `tailgen/metrics/` work on the **raw** cached
features. A per-sample statistic lifted out of a metric therefore belongs in
`RAW_VIEW`, or the AUROC reported here is not the statistic the grid computes.

### A note on CSV float precision

`pandas.read_csv` defaults to a fast float parser that is ~1 ULP lossy. That is
invisible in a plot and fatal in a join: the finished grids carry `s_in` one ULP
off the cache metadata for three delta levels, because the pipeline's own merge
step read them with the default parser. Every merge here reads with
`float_precision="round_trip"` and joins on exactly-representable keys only
(`s_in` is checked to tolerance instead of joined on).
`scripts/underdetermination.sh` now reads the same way, so it stops introducing
the drift.
