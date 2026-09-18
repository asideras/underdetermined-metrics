"""Train the hands zoo's two diffusion models -- pixel DDPM and latent diffusion -- with ONE loop.

WHY ONE SCRIPT FOR BOTH

diffusers ships an official unconditional training example for pixel space and
none for latent diffusion. Forking it twice would let the two drift, so both
models share every training choice made here -- optimiser, schedule, EMA, batch,
flips, precision -- and differ ONLY in the space the UNet denoises. A difference
between the DDPM and LDM rows of the table is then a difference of space, not of
two training scripts.

THE HYPERPARAMETERS ARE THE OFFICIAL EXAMPLE'S
(examples/unconditional_image_generation/train_unconditional.py, diffusers
v0.36.0): AdamW lr 1e-4, betas (0.95, 0.999), weight decay 1e-6, eps 1e-8; 500
warmup steps then cosine; grad-norm clip 1.0; EMA with inv_gamma 1, power 3/4,
max decay 0.9999; epsilon-prediction MSE.

THE ARCHITECTURES AND NOISE SCHEDULES ARE THE CELEBA ZOO'S. Each space loads its
CelebA-HQ counterpart's own configs and changes only resolution and width, so no
architecture is invented here:

  pixel   google/ddpm-ema-celebahq-256: its UNet (Ho et al. layout) at base width
          64 instead of 128 -> (64,64,128,128,256,256) at 128px; its DDPMScheduler
          (linear 1e-4..0.02, clip_sample).
  latent  CompVis/ldm-celebahq-256: its VQ-f4 autoencoder, FROZEN and reused
          (128px -> 32x32x3); its UNet at base width 128 instead of 224, i.e. the
          same 1:2:3:4 multipliers -> (128,256,384,512). Half of 224 would be 112,
          which GroupNorm(32) and the 32-dim attention heads cannot divide. Its
          scaled-linear 0.0015..0.0195 schedule, sampled with its DDIMScheduler.

LATENTS ARE THE ENCODER OUTPUT BEFORE QUANTISATION, UNSCALED -- what the CompVis
model was trained on, and what ``VQModel.decode`` (which quantises) expects back.
The saved pipeline's vqvae config gets ``scaling_factor=1.0`` written into it:
without the field, LDMPipeline divides by Stable Diffusion's 0.18215 and the
samples come out oversaturated but still hand-shaped. See model_zoo.py.

X-FLIPS. A mirrored right hand is a left hand, and the data holds both in
near-equal numbers, so a flip stays inside the training distribution. StyleGAN2
is trained with ``--mirror=1``; this matches it. In latent space both
orientations are encoded ONCE up front, so a step draws from 2x1000 cached
latents instead of running the encoder.

TF32 AND bf16 ARE ON. Training is not bitwise reproducible on a GPU regardless,
and nothing here is regenerated from seeds; the SAMPLES the zoo scores are drawn
later, in fp32, by generate_zoo.py.

Outputs, loadable by ``DiffusionPipeline.from_pretrained``::

    <out>/pipeline/            EMA weights + scheduler (+ vqvae); replaced at every save
    <out>/checkpoint.pt        raw + EMA weights, optimiser, lr schedule, step (--resume)
    <out>/samples/step<N>.png  16 previews from the EMA weights (DDIM-50, preview only)
    <out>/log.jsonl            step, loss, lr, img/s

    python tailgen/experiments/train_diffusion.py --space pixel  --out checkpoints/hands/ddpm --device cuda:1
    python tailgen/experiments/train_diffusion.py --space latent --out checkpoints/hands/ldm  --device cuda:0
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COUNTERPART = {"pixel": "google/ddpm-ema-celebahq-256", "latent": "CompVis/ldm-celebahq-256"}
#: Base channel width; every level keeps the counterpart's multiplier. See docstring.
BASE_WIDTH = {"pixel": 64, "latent": 128}


def load_images(data: str) -> torch.Tensor:
    files = sorted(glob.glob(os.path.join(data, "*.png")))
    if not files:
        raise SystemExit(f"no PNGs in {data}")
    x = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def build(space: str, resolution: int, device: str):
    """(unet, training scheduler, sampling scheduler, frozen vqvae or None)."""
    from diffusers import DDIMScheduler, DDPMScheduler, UNet2DModel, VQModel

    src = COUNTERPART[space]
    vq = None
    if space == "pixel":
        cfg = dict(UNet2DModel.load_config(src))
        sample_size = resolution
        train_sched = DDPMScheduler.from_pretrained(src)
        sample_sched = train_sched
    else:
        vq = VQModel.from_pretrained(src, subfolder="vqvae").to(device).eval().requires_grad_(False)
        cfg = dict(UNet2DModel.load_config(src, subfolder="unet"))
        sample_size = resolution // 2 ** (len(vq.config.block_out_channels) - 1)
        sample_sched = DDIMScheduler.from_pretrained(src, subfolder="scheduler")
        train_sched = DDPMScheduler.from_config(sample_sched.config)
    widths = cfg["block_out_channels"]
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
    cfg.update(sample_size=sample_size,
               block_out_channels=[BASE_WIDTH[space] * w // widths[0] for w in widths])
    return UNet2DModel(**cfg), train_sched, sample_sched, vq


@torch.no_grad()
def encode_all(vq, x_u8: torch.Tensor, device: str, batch: int = 50) -> torch.Tensor:
    """Pre-quantisation latents of every image AND its mirror, on ``device``."""
    both = torch.cat([x_u8, x_u8.flip(-1)])
    out = [vq.encode(both[i:i + batch].to(device).float() / 127.5 - 1).latents
           for i in range(0, len(both), batch)]
    return torch.cat(out)


def make_pipeline(space, unet, sample_sched, vq):
    from diffusers import DDPMPipeline, LDMPipeline

    if space == "pixel":
        return DDPMPipeline(unet=unet, scheduler=sample_sched)
    vq.register_to_config(scaling_factor=1.0)
    return LDMPipeline(vqvae=vq, unet=unet, scheduler=sample_sched)


@torch.no_grad()
def preview(space, unet, sample_sched, vq, path: str, n: int = 16) -> None:
    """DDIM-50 from the EMA weights: a training monitor, never a reported sample."""
    from diffusers import DDIMPipeline, DDIMScheduler

    gens = [torch.Generator("cpu").manual_seed(s) for s in range(n)]
    if space == "pixel":
        pipe = DDIMPipeline(unet=unet, scheduler=DDIMScheduler.from_config(sample_sched.config))
    else:
        pipe = make_pipeline(space, unet, sample_sched, vq)
    pipe.set_progress_bar_config(disable=True)
    img = pipe(batch_size=n, generator=gens, num_inference_steps=50, output_type="np").images
    u8 = (np.asarray(img) * 255).round().clip(0, 255).astype(np.uint8)
    side = int(np.ceil(np.sqrt(n)))
    h, w = u8.shape[1:3]
    grid = np.full((side * h, side * w, 3), 255, np.uint8)
    for k, im in enumerate(u8):
        grid[(k // side) * h:(k // side + 1) * h, (k % side) * w:(k % side + 1) * w] = im
    Image.fromarray(grid).save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--space", choices=["pixel", "latent"], required=True)
    p.add_argument("--data", default=os.path.join(REPO, "data", "hands128", "train"))
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--steps", type=int, default=100000,
                   help="Length of the cosine schedule, and the stopping point.")
    p.add_argument("--hours", type=float, default=0,
                   help="Wall-clock cap; stops and saves early if reached. 0 = no cap.")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema-max-decay", type=float, default=0.9999)
    p.add_argument("--ema-inv-gamma", type=float, default=1.0)
    p.add_argument("--ema-power", type=float, default=0.75)
    p.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from diffusers.optimization import get_scheduler
    from diffusers.training_utils import EMAModel

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    dev = args.device
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)

    images = load_images(args.data)
    resolution = images.shape[-1]
    unet, train_sched, sample_sched, vq = build(args.space, resolution, dev)
    unet.to(dev).train()
    if args.space == "pixel":
        data = images.to(dev)                     # uint8; flipped per step
    else:
        data = encode_all(vq, images, dev)        # float latents, both orientations
    n_params = sum(p.numel() for p in unet.parameters()) / 1e6
    print(f"[train {args.space}] {len(images)} images {tuple(images.shape[1:])}; UNet "
          f"{unet.config.block_out_channels} @ {unet.config.sample_size}px, {n_params:.1f}M params"
          + ("" if vq is None else f"; latents {tuple(data.shape[1:])} std {data.std().item():.3f}"),
          flush=True)

    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.95, 0.999),
                            weight_decay=1e-6, eps=1e-8)
    lr_sched = get_scheduler("cosine", optimizer=opt, num_warmup_steps=args.warmup,
                             num_training_steps=args.steps)
    ema = EMAModel(unet.parameters(), decay=args.ema_max_decay, use_ema_warmup=True,
                   inv_gamma=args.ema_inv_gamma, power=args.ema_power,
                   model_cls=type(unet), model_config=unet.config)
    ema.to(dev)

    step = 0
    ckpt = os.path.join(args.out, "checkpoint.pt")
    if args.resume and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev)
        unet.load_state_dict(st["unet"]); ema.load_state_dict(st["ema"])
        opt.load_state_dict(st["opt"]); lr_sched.load_state_dict(st["lr_sched"])
        step = st["step"]
        print(f"[train {args.space}] resumed at step {step}", flush=True)

    def save() -> None:
        ema.store(unet.parameters())
        ema.copy_to(unet.parameters())
        unet.eval()
        tmp, dst, old = (os.path.join(args.out, d) for d in ("pipeline.tmp", "pipeline", "pipeline.old"))
        shutil.rmtree(tmp, ignore_errors=True)
        make_pipeline(args.space, unet, sample_sched, vq).save_pretrained(tmp)
        if os.path.exists(dst):
            os.replace(dst, old)
        os.replace(tmp, dst)
        shutil.rmtree(old, ignore_errors=True)
        preview(args.space, unet, sample_sched, vq,
                os.path.join(args.out, "samples", f"step{step:07d}.png"))
        ema.restore(unet.parameters())
        unet.train()
        torch.save({"unet": unet.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "lr_sched": lr_sched.state_dict(), "step": step, "args": vars(args)},
                   ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=args.precision == "bf16")
    g = torch.Generator(dev).manual_seed(args.seed + step)
    log = open(os.path.join(args.out, "log.jsonl"), "a")
    t0, t_win, loss_win = time.time(), time.time(), []
    T = train_sched.config.num_train_timesteps
    while step < args.steps:
        idx = torch.randint(0, len(data), (args.batch,), device=dev, generator=g)
        if args.space == "pixel":
            x0 = data[idx].float() / 127.5 - 1
            flip = torch.rand(args.batch, device=dev, generator=g) < 0.5
            x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
        else:
            x0 = data[idx]
        noise = torch.randn(x0.shape, device=dev, generator=g)
        t = torch.randint(0, T, (args.batch,), device=dev, generator=g)
        xt = train_sched.add_noise(x0, noise, t)
        with torch.autocast(**amp):
            pred = unet(xt, t).sample
        loss = F.mse_loss(pred.float(), noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        opt.step()
        lr_sched.step()
        ema.step(unet.parameters())
        step += 1
        loss_win.append(loss.detach())

        if step % args.log_every == 0:
            dt = time.time() - t_win
            rec = {"step": step, "loss": torch.stack(loss_win).mean().item(),
                   "lr": lr_sched.get_last_lr()[0], "img_per_s": args.batch * len(loss_win) / dt,
                   "ema_decay": ema.cur_decay_value, "hours": (time.time() - t0) / 3600}
            log.write(json.dumps(rec) + "\n"); log.flush()
            eta = (args.steps - step) * dt / len(loss_win) / 3600
            print(f"[train {args.space}] step {step}/{args.steps} loss {rec['loss']:.4f} "
                  f"lr {rec['lr']:.2e} {rec['img_per_s']:.0f} img/s  {rec['hours']:.2f} h  "
                  f"eta {eta:.1f} h", flush=True)
            t_win, loss_win = time.time(), []
        out_of_time = args.hours and (time.time() - t0) / 3600 >= args.hours
        if step % args.save_every == 0 or step == args.steps or out_of_time:
            save()
            print(f"[train {args.space}] saved step {step} -> {args.out}", flush=True)
        if out_of_time:
            print(f"[train {args.space}] wall-clock cap of {args.hours} h reached", flush=True)
            break
    log.close()


if __name__ == "__main__":
    main()
