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
| Domain (`dae`) | trained here, one per scenario | 256-d AE bottleneck | resize 128x128 bicubic, clamp to [0,1], `[0,1]` -> `[-1,1]` |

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

## The domain-trained feature extractor

The three backbones above are pretrained on general imagery, and the
`attribute-*` scenarios are flat in all of them: a bald man is not unusual to a
model trained on the internet, and `ad_separability.py` reports below-chance
AUROC there once $\delta > 0$. That is a statement about the extractor, not
about the anomaly. Baldness is anomalous only *relative to a pool of men with
hair*, and the only model with that pool as its notion of normal is one fitted
on it.

So `tailgen.features.domain` adds a backbone whose weights are the scenario. One
convolutional autoencoder per scenario, trained on that scenario's reference set
and nothing else, with its bottleneck as the feature vector:

```bash
./scripts/train_domain_encoders.sh     # stage 0: one encoder per scenario, minutes each
BACKBONES=dae ./scripts/build_caches.sh # stage 1, unchanged
./scripts/domain_2x2.sh                # the 2x2 and the separability study, end to end
```

after which every downstream script takes `--backbone dae` and behaves exactly
as it does for a pretrained one: the sweep, the separability study and the 2x2
never touch an image, only the cache.

**What it may not see.** Not one image from the anomaly pool, and not one from
the inlier pool the degraded samples are drawn from. The reference set is the
first `n` entries of the same seeded permutation `materialize` deals out to
`cache_features.py`; the inlier pool is the next `n`, disjoint by construction.
No augmentation of any kind, and geometric augmentation least of all: the
$\delta$ axis *is* an elastic warp, and an encoder trained with random flips,
crops or warps is an encoder trained to be invariant to the thing being
measured.

### Preprocessing: one map, every scenario

Stage 1, canonicalisation, is per scenario and unchanged -- it is upstream of
every backbone. Stage 2 is where a pretrained backbone inherits someone else's
recipe and a domain-trained one has to choose, and the choice is made **once**
and shared by all scenarios. The encoder *weights* are what adapts to a domain;
the pipeline in front of them is a constant.

```
Resize((128, 128), bicubic, antialias=True)  ->  clamp to [0,1]  ->  Normalize(0.5, 0.5)
```

| Choice | Why |
|---|---|
| `Resize((R, R))`, no centre crop | Stage 1 has already made the image square, and on a square image the centre crop CLIP and DINOv2 apply is a **no-op** -- so this is the same map they perform. Writing the crop out explicitly would be inert at the canonical sizes but would silently reintroduce the crop that `CANONICAL_MODES` picked `"stretch"` to avoid on `attribute-*`, where the top of the frame carries the held-out attribute. |
| `R = 128` | The encoder is convolutional with a fixed input shape, and one architecture must serve canonical sizes 218 and 256 alike. 128 halves cleanly five times to a 4x4 map, and stays within a factor of two of what the pretrained backbones see (224, 299), so the degradation arrives at a comparable amplitude: $\delta = 5\%$ of width is 6.4 px here against 11.2 px at 224. |
| bicubic + antialias | Matches CLIP and DINOv2. The antialias is not cosmetic: 256 -> 128 and 218 -> 128 are both downsamples, and an aliased one stamps a resampling signature that differs between pools arriving from different native resolutions (AFHQ via 512 -> 256, CelebA-HQ natively 256). |
| clamp to [0,1] | Bicubic overshoots. For the pretrained backbones that is harmless; for an autoencoder the tensor is both the input *and* the reconstruction target, and an unclamped overshoot is ringing the decoder is asked to reproduce. |
| `Normalize(0.5, 0.5)`, a fixed constant | **Not** reference-set statistics. Those would make stage 2 scenario-dependent, which is the one thing it must not be, and would fold a fitted quantity into a stage meant to be a constant. `[-1,1]` also matches the decoder's tanh. |

Training and extraction go through the *same* `domain_tensor_transform` object,
and the resolution and constants are recorded in the checkpoint, so an encoder
can never be embedded through a pipeline other than the one it was fitted
through even if the module default later changes.

### Is this preprocessing fair?

The question a reviewer asks is whether the pipeline carries information it
should not. Three separate things could go wrong, and only the third is a real
asymmetry.

**Does the map differ between the two pools?** No. Stage 1 is per *scenario*,
never per pool, and stage 2 is a constant. The reference set, the anomaly pool
and all eleven degradation levels go through one identical map, so nothing about
the pipeline correlates with the inlier/anomaly label. This is the same guarantee
the pretrained backbones have.

**Does it contain a fitted quantity?** No. The normalisation is the constant
0.5/0.5, deliberately not reference-set statistics -- see the table above. The
only thing fitted to a scenario is the encoder's weights.

**Does it differ from the pretrained backbones in a way that flatters it?** Here
is the honest comparison, from `python experiments/preprocess_trace.py` -- `kept`
is the fraction of the native frame that survives to the network:

| Backbone | stage 2 | final size | kept (`attribute-*`) | kept (`ood-faces`) |
|---|---|---|---|---|
| Inception | stretch to 299 | 299 | 100% | 100% |
| CLIP | resize 224, crop 224 | 224 | 100% | 100% |
| DINOv2 | resize 256, **crop 224** | 224 | **76.6%** | **76.6%** |
| `dae` | resize 128 | **128** | 100% | 100% |

Two differences, pulling in opposite directions.

*Resolution is a handicap.* At 128 the domain encoder sees strictly less than any
pretrained backbone -- roughly a third of CLIP's pixel count and a fifth of
Inception's -- and fine structure is the first thing a downsample costs. An
eyeglass frame is exactly that kind of structure. If `attribute-glasses` becomes
readable at 128 it is not because the encoder was given more to look at.

*Not cropping is an advantage over DINOv2 specifically.* DINOv2 is the
main-figure backbone and it is the one backbone that crops: 12.5% off every edge,
which on `attribute-bald` includes part of the crown of the head -- the region
the held-out attribute lives in. A reviewer could reasonably ask whether the
domain extractor wins on `attribute-bald` simply by seeing the top of the head.

**It does not, and the existing results already show it.** Inception and CLIP
also keep 100%, at 299 and 224 rather than 128, and they still fail. From
`output/ad_separability/ad_clip_inception_dinov2.csv`, unsupervised AUROC on
`attribute-bald` (chance 0.5):

| | $\delta = 0$ | $\delta = 2.5$ | $\delta = 5$ |
|---|---|---|---|
| CLIP, kNN (100% kept, 224px) | 0.713 | 0.664 | 0.535 |
| Inception, kNN (100% kept, 299px) | 0.446 | 0.396 | 0.266 |
| DINOv2, kNN (76.6% kept, 224px) | 0.462 | 0.415 | 0.306 |
| *supervised probe, DINOv2* | *0.893* | *0.896* | *0.907* |

Seeing the whole frame at higher resolution is available to two of the three
pretrained backbones and buys them nothing; both collapse toward or below chance
as $\delta$ grows. Meanwhile the supervised probe is at 0.89--0.99 in *every*
space, so the attribute information is present in all of them and it is the
unsupervised scorer that cannot reach it. That is the gap a domain-fitted
extractor is supposed to close, and neither cropping nor resolution is a
candidate explanation for closing it.

**The remaining control, if a reviewer insists.** The `dae224` backbone is the
same architecture, objective and recipe at 224px, registered so it produces its
own checkpoints, caches and CSV columns:

```bash
TAG=dae224 EXTRA="--resolution 224" ./scripts/train_domain_encoders.sh
TAG=dae224 ./scripts/domain_2x2.sh
```

If the contours move the same way at 224 as at 128, input resolution is not what
moved them.

### How long to train, and what selects it

The first `dae` run used the fixed-budget spec: all `n` reference images, 200
epochs, cosine to completion, nothing held back because nothing selected on a
held-out number. Its own checkpoints show that this was the wrong budget.
Reconstruction MSE on the generalisation slice -- 1000 images from the inlier
pool, never trained on -- bottoms out early and then climbs, while the train MSE
keeps falling:

| checkpoint | best gen MSE | at epoch | gen MSE at 200 | train/gen gap at 200 |
|---|---|---|---|---|
| `attribute-bald` | 0.02522 | 70 | 0.02954 (+17%) | 3.3x |
| `attribute-glasses` | 0.02348 | 60 | 0.02722 (+16%) | 3.2x |
| `ood-faces` | 0.02258 | 60 | 0.02624 (+16%) | 2.9x |
| `ood-scenes` | 0.04642 | 40 | 0.05838 (+26%) | 2.6x |
| `count-shapes` | 0.00246 | 200 | 0.00246 | 9.9x |

Four of the five encoders were therefore shipped from the *worst*-generalising
point on their own curve, and every number measured through them -- the
separability study, the 2x2, the sweep -- was measured through an encoder that
had begun memorising its 9500 training images. That is a defect in the recipe,
not a finding about domain-trained extractors, and it has to be removed before
the flat `attribute-*` contours in that space mean anything.

`dae-es` is the same architecture, objective, transform, seed and budget, with
the epoch chosen instead of fixed:

```bash
TAG=dae-es VAL_FRAC=0.05 PATIENCE=20 ./scripts/train_domain_encoders.sh
TAG=dae-es ./scripts/domain_2x2.sh
```

A held-out slice is evaluated every epoch, training stops after `PATIENCE`
epochs without an improvement, and the **argmin-val** weights are written rather
than the last ones. The `selection` block in the checkpoint records the
criterion, the budget, the epoch actually selected, and the last epoch, so a
reader can see how far apart the two were; it travels into the cache meta with
the rest of `checkpoint`, which means a cache always names the epoch its encoder
came from.

**The criterion comes off the reference set, never the inlier pool.** Both are
held out from the optimiser, so either would work numerically, but the inlier
pool is what the experiment scores on: stopping on it would tune the extractor
against the measurement, which is a subtler leak than the one training on all
`n` avoids. `--early-stop-patience` refuses to run without `--val-frac > 0` for
exactly this reason. The `--gen-check` number is still reported every epoch and
still selected on by nothing, which is what keeps it an honest read-out.

**A separate tag, not a retrain in place.** The fixed-budget-versus-selected
comparison *is* the result here, and overwriting `checkpoints/dae` would leave
nothing to compare against -- besides invalidating the five caches already built
from those weights, which `cache_features.py` would then refuse to extend.

**One caveat, stated rather than hidden.** The cosine schedule is laid out over
the full `--epochs` budget, so a run that stops at epoch 80 of 200 never reaches
the annealed low-LR regime; `selection.schedule_completed` records whether it
did. The weights written are still the best point the run reached under the only
criterion allowed to select. If a stop lands very early, the follow-up is to
re-run with `--epochs` set to the stopping epoch so the schedule completes over
the budget actually used.

### Checkpoint identity

`facebook/dinov2-large` names one set of weights forever; a domain-trained
encoder has no such name, and two runs of the same architecture on the same
reference set are different feature spaces. So the identity is the weights:

```
dae/conv_ae/d256@<sha256(state_dict)[:12]>
```

which is what lands in the cache meta as `model_id`, alongside a `checkpoint`
block holding the architecture, the recipe, and a hash of the exact uint8
reference pool the encoder was fitted on. `cache_features.py` refuses to extend
a cache whose recorded `model_id` is not the encoder now on disk, so a
re-trained encoder cannot silently mix two spaces into one `.npz`.

### Adding another pretraining procedure

`tailgen/features/domain/arch.py` is a registry of architectures under one
contract (`encode(x) -> (B, latent_dim)`), and `DOMAIN_BACKBONES` is a registry
of procedures. A VAE, a masked autoencoder or a SimCLR encoder is a class there
plus a trainer under `experiments/` plus one entry in `DOMAIN_BACKBONES`; the
new tag becomes a backbone name, gets its own caches and its own CSV columns,
and nothing downstream of the feature matrix changes.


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

## A real generator: the truncation sweep

Everything above controls `(alpha, delta)` by construction. This section is the
first on a real generator's outputs, where neither axis exists and no failure
was placed by hand. One checkpoint, one latent prior, one sampler; the only
thing that changes is the truncation strength.

| | |
|---|---|
| Generator | `stylegan2-celebahq-256x256.pkl`, NVIDIA's released StyleGAN2 |
| Code | `NVlabs/stylegan3` (`legacy.py` loads StyleGAN2 pickles unchanged) |
| Reference | CelebA-HQ 256, n = 9500 -- the `ood-faces` reference set, same permutation |
| Axis | `psi` in {0.5 ... 1.5}, 9500 samples each -- see "why it does not stop at 1" |
| Features | Inception only. FID and `A_knn` share one space, so the two columns differ by the STATISTIC alone |
| Scorer | `A_knn`, k = 5, L2 view, calibrated against the reference set's own tail -- exactly `aggregation_2x2.py` |

```bash
./scripts/get_stylegan2.sh       # once: clone stylegan3, fetch the pickle (283 MB)
./scripts/truncation_sweep.sh    # the bounded axis, psi <= 1, ~3 min on two GPUs

# the extended axis -- the result. See "why it does not stop at 1" below.
python experiments/truncation_sweep.py --devices cuda:0 cuda:1 --suffix _ext \
  --psis 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.5 --pair 0.6 1.5 \
  --out ./output/truncation_ext
```

Small `psi` contracts every latent toward the average face: cleaner samples,
less diversity. Large `psi` covers the prior and admits the malformed samples.
FID answers both with one number, which is the underdetermination this paper is
about -- arriving here without being engineered.

### One pass, nothing on disk but results

Deliberately NOT the `cache_features.py` / `sweep_grid.py` split. That split
exists because a metric under development is re-scored many times against
features that never change; here there is no metric being iterated on and
nothing to re-score. Generate, embed, score, write, exit -- no feature cache, no
sample directory, no intermediate npz, and pixels dropped as soon as their batch
is embedded.

Determinism comes from the SEED LIST rather than from files. The same seeds
regenerate the same images, so the panel is redrawn by re-running. Two details
make that true rather than approximately true:

* **TF32 off.** It is on by default on Ampere, it truncates the mantissa to 10
  bits, and its reduction order is not fixed -- so two identical calls return
  different pixels. Measured here: repeated generation of one batch was not
  bitwise equal until it was disabled. It costs nothing (208 img/s against 200);
  this network is bandwidth-bound at 256px.
* **The panel replays the batch a sample was scored in**, not the sample alone.
  Convolution is not batch-invariant: the same seed in a batch of 8 and in a
  batch of 64 differed by up to 1 level of 255 per channel. Replaying the whole
  batch costs 64 samples per wanted sample and buys exact identity -- the
  script recomputes the replayed sample's `A_knn` and requires it back
  **bitwise**, which is the only reason storing seeds instead of images is
  defensible.

The six `psi` passes are dealt round-robin over the GPUs inside one process --
they cannot be separate runs, because every `psi` must divide by the same
calibration denominator. The seed array is built once in the parent and shipped
whole; each worker reports its hash back, so "the same seeds on both devices" is
verified rather than assumed.

**The reference set is not disjoint from the generator's training set.** NVIDIA
trained on all 30k CelebA-HQ images, so the 9500 held here were seen by the
model. That is the normal situation when evaluating a released checkpoint. It
can only make the generated sets look better than they are, and both halves of
every comparison share the disadvantage.

### The axis, and why it does not stop at 1

`psi` interpolates in W space between the mean latent and the sample,
`w_avg + psi * (w - w_avg)` -- see `MappingNetwork.forward`, which applies it as
a plain `lerp` with no clamp. It is therefore defined on the whole real line:
`psi` = 0 is the mean face, 1 the untruncated sample, `psi` > 1 extrapolates
past it, `psi` < 0 crosses to the far side of the mean. Quality tables report
`psi` in [0, 1] by convention, but the operation is not restricted to it, and
the section's invariant -- one checkpoint, one latent prior, one sampler, only
truncation changes -- holds at `psi` = 1.5 exactly as it does at 0.7.

**Stopping at 1 is what hides the result.** FID has a MINIMUM near `psi` = 1 on
this model, so an axis bounded there sees only one side of it and comes back
monotone. Both sides are needed, because the two sides are different failures:

| | `psi` < 1 | `psi` > 1 |
|---|---|---|
| samples | contracted toward the mean | extrapolated away from it |
| failure | under-dispersion, mode-seeking | malformed, off-manifold |
| calibrated tail | **below 1** | **above 1** |

The calibrated tail metric is SIGNED and the two directions are different
defects, so `|ratio - 1|` must never be reported in its place -- it would
collapse "collapsed and clean" together with "diverse and broken", which is the
distinction the metric exists to make.

### The result

`output/truncation_ext/truncation.csv`, calibrated against the reference tail
(1.0 = "as heavy-tailed as the real data"; below 1 = lighter, above 1 = heavier):

| `psi` | FID | `A_knn` mean | CVaR(0.10) | |
|---|---|---|---|---|
| 0.5 | 44.81 | 0.859 | 0.835 | |
| 0.6 | **33.00** | 0.873 | **0.865** | under-dispersed |
| 0.7 | 22.74 | 0.896 | 0.900 | |
| 0.8 | 15.41 | 0.925 | 0.931 | |
| 0.9 | 10.88 | 0.959 | 0.960 | |
| 1.0 | **9.21** | 0.993 | 0.984 | FID minimum |
| 1.1 | 10.07 | 1.028 | 1.006 | tail crosses 1 |
| 1.2 | 12.88 | 1.062 | 1.026 | |
| 1.3 | 17.49 | 1.097 | 1.047 | |
| 1.5 | **32.03** | 1.168 | **1.099** | heavier tail than real |

FID is U-shaped and the tail metric is monotone through the whole axis. Because
FID turns and the tail does not, **FID takes the same value twice for sample
sets the tail metric puts on opposite sides of the reference.** That is the
underdetermination, on a real generator, with neither axis of the grid available:

> **`psi` = 0.6 against `psi` = 1.5.** FID 33.00 against 32.03 -- a gap of 0.96,
> **2.7% of FID's range** across the sweep. The calibrated tail: **0.865 against
> 1.099** -- a gap of 0.234, **89% of the tail's range**, straddling 1.

`figures/truncation_panel_ext.png` is what those two sets look like at the top of
their own rankings. At q = 0.999 the `psi` = 0.6 column is clean, pretty, and
interchangeable -- three variations of one face; the `psi` = 1.5 column is
unrecognisable as faces at all. FID scores them within 3% of each other.

The real column is not decoration. The worst 0.1% of ANY finite set looks
unusual, so without CelebA-HQ at the same quantile there is no way to tell
whether a tail looks malformed because the model is bad or because tails look
like that. Real q = 0.999 is a guitar neck and a face behind ski goggles:
unusual photographs, but photographs.

`output/truncation_ext/fid_pairs.csv` ranks all 45 pairs by |dFID| and by tail
gap, and flags which straddle 1, so the pair in the figure is chosen from a
table in the repo rather than asserted. The automatic choice -- smallest |dFID|
-- is `psi` = 0.9 vs 1.1 (dFID 0.81, dTail 0.045, also straddling). It is a
weaker illustration of the same fact, and `--pair` forces the panel onto the
stronger one.

### What the bounded axis showed, and why it is worth keeping

The original sweep, `psi` in {0.5 ... 1.0} (`output/truncation/`), is monotone
and the two metrics agree: FID improves from 44.81 to 9.21 and the calibrated
tail rises from 0.835 to 0.984, never reaching 1. Both metrics are reading the
same thing on that half-axis -- truncation trades diversity for fidelity and
they respond to the trade together -- and tail aggregation adds nothing there
(the mean moves 0.859 -> 0.993 against the tail's 0.835 -> 0.984).

It is kept because it is the honest counterexample to a claim this experiment
must NOT make. The RAW `A_knn` tail grows monotonically with `psi`, from 0.5613
to 0.6619, so read one-sidedly as "smaller is better" the raw statistic
disagrees with FID across the whole bounded axis. That reading is wrong: `A_knn`
small means the samples sit close to real ones, and its degenerate optimum is a
generator emitting one memorised training image. **Uncalibrated, the tail
statistic rewards mode collapse**, and the `psi` = 0.6 column of the panel is
what winning under that reading looks like. The calibration against the
reference set's own tail is what makes the quantity two-sided and the claim
defensible.

### One more caveat this section carries

At `psi` = 1.0 the panel already contains destroyed samples at q = 0.999 while
the calibrated tail is still 0.984 -- below 1. Inception pool3 does not place a
smooth StyleGAN smear further from the data than CelebA-HQ's own outliers, so
the tail metric only crosses 1 once the malformed FRACTION grows, not as soon as
malformed samples appear. A standard extractor surfaces only what its feature
space separates; that is the paper's own claim and it is stated here rather than
engineered around.

### Outputs

| file | what it is |
|---|---|
| `output/truncation/` | the bounded axis, `psi` <= 1 |
| `output/truncation_ext/` | the extended axis -- the result |
| `truncation.csv` | one row per `psi`: FID, both aggregations, every `tau`, the reference tail |
| `fid_pairs.csv` | all pairs ranked by |dFID| and tail gap, with `straddles_one` |
| `panel_index.csv` | `psi`, quantile, rank, seed per panel image -- reproducible from seeds alone |
| `figures/truncation_curves{,_ext}.png` | Figure A: the curves against `psi`, and CVaR against `tau` |
| `figures/truncation_panel{,_ext}.png` | Figure B: the chosen pair at four quantiles, with real CelebA-HQ alongside |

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
