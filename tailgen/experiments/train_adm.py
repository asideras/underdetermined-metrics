"""ADM (guided-diffusion) hands model -- the Aithal et al. (NeurIPS 2024) 4.5 / A.4 recipe.

WHAT THIS IS FOR. The zoo's own diffusion models are small and were trained on 1000
images; this is a REPRODUCTION target, not a zoo entry: the configuration that paper
reports mode interpolation ("hallucination") under. Everything below that is a number
-- capacity, schedule, objective, timestep sampling, optimiser, EMA, sampler -- follows
guided-diffusion rather than this repo's conventions, and the deviations are recorded in
``run_config.json`` next to the weights.

    torchrun --nproc_per_node=2 tailgen/experiments/train_adm.py \\
        --data data/hands128/train5k --resolution 64 --base-width 128 --mult 1 2 3 4 \\
        --out checkpoints/hands/adm64 --iters 200000

WHAT FOLLOWS THE SPEC EXACTLY
  * UNet: base width x (multipliers), 3 residual blocks per level, attention at every
    level of resolution <= 32 with 64 channels per head, scale-shift (FiLM) timestep
    conditioning, up/downsampling inside the residual blocks, GroupNorm(32), SiLU,
    dropout 0.1, and SIX output channels -- epsilon plus the learned variance.
  * Cosine alpha-bar schedule (Nichol & Dhariwal), T = 1000.
  * Hybrid objective: L_simple + L_vlb with the variance-only gradient path. The VLB
    term is computed on a DETACHED epsilon, so it trains the variance head alone, and
    is scaled by T/1000 -- guided-diffusion's ``rescale_learned_sigmas``, which is the
    same thing as lambda = 1/1000 against the summed VLB.
  * Timesteps by loss-second-moment importance sampling, uniform until every t has 10
    recorded losses, with 1/(T p(t)) weights applied to the per-sample loss. Under DDP
    the loss history is all-gathered, so both ranks sample from one distribution.
  * AdamW, constant lr 1e-4, weight decay 0, NO warmup, NO schedule, NO gradient
    clipping. Global batch 16. EMA 0.9999 with no warmup; samples come from EMA only.
  * Augmentation: random horizontal flip, nothing else.

DEVIATIONS, and why they are the allowed ones
  * bf16 autocast rather than fp16 with a loss scaler: the spec permits it, and it
    removes the scaler as a source of silent divergence over 200k iterations.
  * Width and resolution are CLI arguments. The 64px run uses base width 128 against
    guided-diffusion's 192 so that it finishes overnight; the numbers that the paper's
    claim rests on (3 res blocks, attention at 32/16/8, cosine, 5000 images, 200k
    iterations, EMA, ancestral sampling) are unchanged.

Sampling is NOT here. It is 500-step respaced ancestral with the learned variance, in
tailgen/experiments/adm_sampling.py, which reads what this writes::

    <out>/ema/                diffusers UNet2DModel, the EMA weights
    <out>/scheduler/          the training DDPMScheduler (cosine, learned_range)
    <out>/run_config.json     every hyperparameter, plus the deviations above
    <out>/checkpoint.pt       raw weights, EMA state, optimiser, sampler history, step
    <out>/log.jsonl           step, loss, its two terms, img/s
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image
from torch.nn.parallel import DistributedDataParallel as DDP

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#: Attention at every level whose resolution is at most this. Spec: 32, 16, 8.
ATTN_AT_OR_BELOW = 32


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_unet(resolution: int, base: int, mult: list[int], res_blocks: int, dropout: float,
               out_channels: int = 6):
    from diffusers import UNet2DModel

    ch = [base * m for m in mult]
    res = [resolution // 2 ** i for i in range(len(ch))]
    down = tuple("AttnDownBlock2D" if r <= ATTN_AT_OR_BELOW else "ResnetDownsampleBlock2D"
                 for r in res)
    up = tuple("AttnUpBlock2D" if r <= ATTN_AT_OR_BELOW else "ResnetUpsampleBlock2D"
               for r in reversed(res))
    return UNet2DModel(
        sample_size=resolution, in_channels=3, out_channels=out_channels,
        block_out_channels=tuple(ch), layers_per_block=res_blocks,
        down_block_types=down, up_block_types=up,
        downsample_type="resnet", upsample_type="resnet",        # resblock_updown=True
        attention_head_dim=64, resnet_time_scale_shift="scale_shift",
        dropout=dropout, norm_num_groups=32)


# ---------------------------------------------------------------------------
# The hybrid objective. Straight ports of guided-diffusion's gaussian_diffusion.py.
# ---------------------------------------------------------------------------
def normal_kl(mean1, logvar1, mean2, logvar2):
    return 0.5 * (-1.0 + logvar2 - logvar1 + torch.exp(logvar1 - logvar2)
                  + ((mean1 - mean2) ** 2) * torch.exp(-logvar2))


def approx_standard_normal_cdf(x):
    return 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def discretized_gaussian_log_likelihood(x, means, log_scales):
    """Log-likelihood of 8-bit x under a Gaussian, integrated over each bin."""
    centered = x - means
    inv_stdv = torch.exp(-log_scales)
    plus_in = inv_stdv * (centered + 1.0 / 255.0)
    min_in = inv_stdv * (centered - 1.0 / 255.0)
    cdf_plus, cdf_min = approx_standard_normal_cdf(plus_in), approx_standard_normal_cdf(min_in)
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min
    return torch.where(x < -0.999, log_cdf_plus,
                       torch.where(x > 0.999, log_one_minus_cdf_min,
                                   torch.log(cdf_delta.clamp(min=1e-12))))


class Hybrid:
    """Posterior quantities plus the VLB term, on one device."""

    def __init__(self, scheduler, device):
        ab = scheduler.alphas_cumprod.to(device=device, dtype=torch.float64)
        betas = scheduler.betas.to(device=device, dtype=torch.float64)
        alphas = 1.0 - betas
        ab_prev = torch.cat([torch.ones(1, dtype=torch.float64, device=device), ab[:-1]])
        post_var = betas * (1.0 - ab_prev) / (1.0 - ab)
        self.ab, self.betas = ab, betas
        self.log_beta = torch.log(betas)
        # The posterior variance is 0 at t=0; guided-diffusion clips by repeating t=1.
        self.post_log_var = torch.log(torch.cat([post_var[1:2], post_var[1:]]))
        self.coef1 = betas * ab_prev.sqrt() / (1.0 - ab)
        self.coef2 = (1.0 - ab_prev) * alphas.sqrt() / (1.0 - ab)
        self.T = len(betas)

    def _g(self, arr, t, x):
        return arr[t].to(torch.float32).reshape(-1, *([1] * (x.dim() - 1)))

    def vb(self, eps_det, var_raw, x0, xt, t):
        """KL(q(x_{t-1}|x_t,x0) || p_theta), bits/dim; decoder NLL at t=0."""
        true_mean = self._g(self.coef1, t, x0) * x0 + self._g(self.coef2, t, xt) * xt
        true_log_var = self._g(self.post_log_var, t, xt)
        # learned_range: the head interpolates in log space between beta and beta-tilde.
        frac = (var_raw.float() + 1.0) / 2.0
        model_log_var = frac * self._g(self.log_beta, t, xt) + (1.0 - frac) * true_log_var
        ab_t = self._g(self.ab, t, xt)
        pred_x0 = (xt - (1.0 - ab_t).sqrt() * eps_det) / ab_t.sqrt()
        model_mean = self._g(self.coef1, t, x0) * pred_x0 + self._g(self.coef2, t, xt) * xt
        kl = normal_kl(true_mean, true_log_var, model_mean, model_log_var)
        kl = kl.flatten(1).mean(1) / math.log(2.0)
        nll = -discretized_gaussian_log_likelihood(
            x0, means=model_mean, log_scales=0.5 * model_log_var).flatten(1).mean(1) / math.log(2.0)
        return torch.where(t == 0, nll, kl)


class LossSecondMomentSampler:
    """guided-diffusion's schedule_sampler='loss-second-moment'."""

    def __init__(self, T: int, history: int = 10, uniform_prob: float = 0.001):
        self.T, self.history, self.uniform_prob = T, history, uniform_prob
        self._loss = np.zeros([T, history], dtype=np.float64)
        self._count = np.zeros([T], dtype=int)

    @property
    def warmed_up(self) -> bool:
        return bool((self._count == self.history).all())

    def weights(self) -> np.ndarray:
        if not self.warmed_up:
            return np.ones([self.T], dtype=np.float64) / self.T
        w = np.sqrt(np.mean(self._loss ** 2, axis=-1))
        w /= w.sum()
        w *= 1.0 - self.uniform_prob
        w += self.uniform_prob / self.T
        return w

    def sample(self, n: int, device, rng: np.random.Generator):
        p = self.weights()
        t = rng.choice(self.T, size=n, p=p)
        weights = 1.0 / (self.T * p[t])
        return (torch.as_tensor(t, device=device, dtype=torch.long),
                torch.as_tensor(weights, device=device, dtype=torch.float32))

    def update(self, ts: np.ndarray, losses: np.ndarray) -> None:
        for t, loss in zip(ts, losses):
            if self._count[t] == self.history:
                self._loss[t, :-1] = self._loss[t, 1:]
                self._loss[t, -1] = loss
            else:
                self._loss[t, self._count[t]] = loss
                self._count[t] += 1


# ---------------------------------------------------------------------------
def load_images(data: str, resolution: int) -> torch.Tensor:
    files = sorted(glob.glob(os.path.join(data, "*.png")) + glob.glob(os.path.join(data, "*.jpg")))
    if not files:
        raise SystemExit(f"no images in {data}")
    out = []
    for f in files:
        im = Image.open(f).convert("RGB")
        if im.size != (resolution, resolution):
            im = im.resize((resolution, resolution), Image.LANCZOS)
        out.append(np.asarray(im))
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2).contiguous()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", default=os.path.join(REPO, "data", "hands128", "train5k"))
    p.add_argument("--out", required=True)
    p.add_argument("--resolution", type=int, default=64)
    p.add_argument("--base-width", type=int, default=128)
    p.add_argument("--mult", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--res-blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--iters", type=int, default=200000)
    p.add_argument("--batch", type=int, default=16, help="GLOBAL batch, split over ranks.")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.9999)
    p.add_argument("--hours", type=float, default=0, help="Wall-clock cap; 0 = none.")
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--uniform-t", action="store_true", help="Fallback: uniform timesteps.")
    p.add_argument("--fixed-var", action="store_true",
                   help="Fallback: epsilon only, fixed variance, no VLB term.")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from diffusers import DDPMScheduler
    from diffusers.training_utils import EMAModel

    ddp = int(os.environ.get("WORLD_SIZE", 1)) > 1
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if ddp:
        dist.init_process_group("nccl")
        torch.cuda.set_device(rank)
    dev = f"cuda:{rank}"
    main_proc = rank == 0
    torch.manual_seed(args.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if args.batch % world:
        raise SystemExit(f"global batch {args.batch} not divisible by {world} ranks")
    local_batch = args.batch // world

    # Six output channels -- epsilon plus the learned variance; the fallback drops to three.
    unet = build_unet(args.resolution, args.base_width, args.mult, args.res_blocks, args.dropout,
                      out_channels=3 if args.fixed_var else 6).to(dev)
    n_params = sum(q.numel() for q in unet.parameters()) / 1e6
    sched = DDPMScheduler(num_train_timesteps=1000, beta_schedule="squaredcos_cap_v2",
                          variance_type="fixed_small" if args.fixed_var else "learned_range",
                          prediction_type="epsilon", clip_sample=True)
    hyb = Hybrid(sched, dev)
    images = load_images(args.data, args.resolution).to(dev)
    if main_proc:
        print(f"[adm] {len(images)} images at {args.resolution}px | UNet "
              f"{[args.base_width * m for m in args.mult]} x{args.res_blocks} = {n_params:.1f}M "
              f"params | global batch {args.batch} over {world} rank(s) | {args.iters} iters",
              flush=True)

    ema = EMAModel(unet.parameters(), decay=args.ema, use_ema_warmup=False,
                   model_cls=type(unet), model_config=unet.config)
    ema.to(dev)
    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, weight_decay=0.0)
    sampler = LossSecondMomentSampler(sched.config.num_train_timesteps)
    model = DDP(unet, device_ids=[rank]) if ddp else unet

    step = 0
    os.makedirs(args.out, exist_ok=True)
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        unet.load_state_dict(st["unet"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); step = st["step"]
        sampler._loss, sampler._count = st["sampler_loss"], st["sampler_count"]
        if main_proc:
            print(f"[adm] resumed at step {step}", flush=True)

    if main_proc:
        json.dump({"spec": "Aithal et al. 2024 §4.5/A.4 (guided-diffusion FFHQ-128 config)",
                   "data": args.data, "n_images": len(images), "resolution": args.resolution,
                   "base_width": args.base_width, "mult": args.mult,
                   "res_blocks": args.res_blocks, "attention_at_or_below": ATTN_AT_OR_BELOW,
                   "head_dim": 64, "dropout": args.dropout, "params_M": round(n_params, 1),
                   "out_channels": unet.config.out_channels,
                   "schedule": "cosine (squaredcos_cap_v2), T=1000",
                   "variance": sched.config.variance_type,
                   "objective": "epsilon + hybrid VLB (variance-only grad), rescaled T/1000"
                                if not args.fixed_var else "epsilon only (fallback)",
                   "timestep_sampling": "uniform (fallback)" if args.uniform_t
                                        else "loss-second-moment, 10-deep history",
                   "optimizer": f"AdamW lr {args.lr} constant, wd 0, no warmup, no grad clip",
                   "global_batch": args.batch, "iters": args.iters, "ema": args.ema,
                   "augmentation": "random horizontal flip",
                   "precision": "bf16 autocast (deviation from fp16, permitted by spec)",
                   "sampler": "500-step respaced ancestral, learned variance, clip_denoised "
                              "-- see tailgen/experiments/adm_sampling.py"},
                  open(os.path.join(args.out, "run_config.json"), "w"), indent=2)
        sched.save_pretrained(os.path.join(args.out, "scheduler"))

    def save():
        if not main_proc:
            return
        ema.store(unet.parameters()); ema.copy_to(unet.parameters())
        unet.save_pretrained(os.path.join(args.out, "ema"))
        ema.restore(unet.parameters())
        torch.save({"unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "sampler_loss": sampler._loss, "sampler_count": sampler._count,
                    "args": vars(args)}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
        print(f"[adm] saved step {step} -> {args.out}", flush=True)

    rng = np.random.default_rng(args.seed)                    # shared across ranks: same t's
    g = torch.Generator(dev).manual_seed(args.seed + 1000 * rank + step)
    log = open(os.path.join(args.out, "log.jsonl"), "a") if main_proc else None
    t0, t_win, win = time.time(), time.time(), []
    T = sched.config.num_train_timesteps
    model.train()
    while step < args.iters:
        idx = torch.randint(0, len(images), (local_batch,), device=dev, generator=g)
        x0 = images[idx].float() / 127.5 - 1.0
        flip = torch.rand(local_batch, device=dev, generator=g) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        if args.uniform_t:
            t = torch.randint(0, T, (local_batch,), device=dev, generator=g)
            w = torch.ones(local_batch, device=dev)
        else:
            t_all, w_all = sampler.sample(args.batch, dev, rng)   # same draw on every rank
            t = t_all[rank * local_batch:(rank + 1) * local_batch]
            w = w_all[rank * local_batch:(rank + 1) * local_batch]
        noise = torch.randn(x0.shape, device=dev, generator=g)
        xt = sched.add_noise(x0, noise, t)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(xt, t).sample
        if args.fixed_var:
            eps_pred, per_sample_vb = out.float(), torch.zeros(local_batch, device=dev)
        else:
            eps_pred, var_raw = out.float().chunk(2, dim=1)
            per_sample_vb = hyb.vb(eps_pred.detach(), var_raw, x0, xt, t) * (T / 1000.0)
        per_sample_mse = ((eps_pred - noise) ** 2).flatten(1).mean(1)
        per_sample = per_sample_mse + per_sample_vb
        loss = (per_sample * w).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        ema.step(unet.parameters())
        step += 1

        if not args.uniform_t:
            ts, ls = t.detach(), per_sample.detach()
            if ddp:   # one loss history on every rank
                tg = [torch.zeros_like(ts) for _ in range(world)]
                lg = [torch.zeros_like(ls) for _ in range(world)]
                dist.all_gather(tg, ts); dist.all_gather(lg, ls)
                ts, ls = torch.cat(tg), torch.cat(lg)
            sampler.update(ts.cpu().numpy(), ls.float().cpu().numpy())
        win.append((per_sample_mse.mean().detach(), per_sample_vb.mean().detach()
                    if not args.fixed_var else torch.zeros((), device=dev)))

        if main_proc and step % args.log_every == 0:
            dt = time.time() - t_win
            mse = torch.stack([a for a, _ in win]).mean().item()
            vb = torch.stack([b for _, b in win]).mean().item()
            rec = {"step": step, "loss": mse + vb, "mse": mse, "vb": vb,
                   "img_per_s": args.batch * len(win) / dt, "hours": (time.time() - t0) / 3600,
                   "t_sampler": "warm" if sampler.warmed_up else "uniform"}
            log.write(json.dumps(rec) + "\n"); log.flush()
            eta = (args.iters - step) * dt / len(win) / 3600
            print(f"[adm] step {step}/{args.iters} loss {rec['loss']:.4f} (mse {mse:.4f} "
                  f"vb {vb:.4f}) {rec['img_per_s']:.0f} img/s {rec['hours']:.2f} h eta {eta:.1f} h",
                  flush=True)
            t_win, win = time.time(), []
        out_of_time = args.hours and (time.time() - t0) / 3600 >= args.hours
        if step % args.save_every == 0 or step == args.iters or out_of_time:
            save()
            if ddp:
                dist.barrier()
        if out_of_time:
            if main_proc:
                print(f"[adm] wall-clock cap {args.hours} h reached at step {step}", flush=True)
            break
    if log:
        log.close()
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
