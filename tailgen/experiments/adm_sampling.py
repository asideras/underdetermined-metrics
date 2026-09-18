"""500-step respaced ancestral sampling for the ADM hands model.

WHY NOT A diffusers PIPELINE. Two things the spec asks for are not what
``DDPMScheduler.set_timesteps`` does:

  1. RESPACING RECOMPUTES THE BETAS. Sampling 500 of 1000 steps is not "use every
     second beta": the chain is rebuilt from the alpha-bars that survive, so
     beta_i = 1 - abar(t_i)/abar(t_{i-1}), and the posterior variance and the
     learned-variance range follow from THOSE betas. Skipping betas instead leaves
     every step's noise scale too small and the samples over-smoothed.
  2. THE MODEL STILL SEES ITS ORIGINAL TIMESTEP. The network was trained on
     t in 0..999, so respaced step i is fed t_i (0, 2, 4, ...), not i. diffusers
     passes the loop index, which would silently condition the model on the wrong
     noise level for every step but the first.

Everything else is guided-diffusion's p_sample_loop: epsilon prediction, the learned
variance interpolated in log space between beta_i and the posterior variance, x0
clipped to [-1, 1] at every step, and no noise added on the final step.

DETERMINISM MATCHES THE ZOO. One CPU generator per seed drives that sample's initial
latent AND its noise at every step, so a sample does not depend on what else was in
its batch -- the property model_zoo.py relies on to split a seed list across GPUs.

    python tailgen/experiments/adm_sampling.py --ckpt checkpoints/hands/adm64 --n 16 \\
        --grid output/adm_preview.png                     # quick look
    python tailgen/experiments/adm_sampling.py --ckpt checkpoints/hands/adm64 --n 100 \\
        --out-dir output/adm64_samples                    # PNGs named by seed
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch


def respaced(alphas_cumprod: torch.Tensor, steps: int):
    """(original timesteps, betas, alphas_cumprod) of the respaced chain."""
    T = len(alphas_cumprod)
    if steps > T:
        raise SystemExit(f"{steps} sampling steps from a {T}-step chain")
    use = torch.linspace(0, T - 1, steps).round().long().unique()
    betas, last = [], 1.0
    for t in use.tolist():
        ab = float(alphas_cumprod[t])
        betas.append(1.0 - ab / last)
        last = ab
    return use, torch.tensor(betas, dtype=torch.float64), alphas_cumprod[use].double()


class ADMSampler:
    """``seeds -> (B, 3, R, R) uint8``, the interface model_zoo.build_sampler returns."""

    def __init__(self, ckpt: str, device: str, steps: int = 500, dtype=torch.float32):
        from diffusers import DDPMScheduler, UNet2DModel

        self.device, self.steps = device, steps
        self.unet = UNet2DModel.from_pretrained(os.path.join(ckpt, "ema"),
                                                torch_dtype=dtype).to(device).eval()
        sched = DDPMScheduler.from_pretrained(os.path.join(ckpt, "scheduler"))
        self.learned = "learned" in sched.config.variance_type
        self.res = self.unet.config.sample_size
        use, betas, ab = respaced(sched.alphas_cumprod, steps)
        ab_prev = torch.cat([torch.ones(1, dtype=torch.float64), ab[:-1]])
        post_var = betas * (1.0 - ab_prev) / (1.0 - ab)
        to = lambda x: x.to(device=device, dtype=torch.float32)
        self.t_model = use.to(device)                       # ORIGINAL timesteps
        self.ab, self.log_beta = to(ab), to(torch.log(betas))
        # Posterior variance is 0 at i=0; clip by repeating i=1, as guided-diffusion does.
        self.post_log_var = to(torch.log(torch.cat([post_var[1:2], post_var[1:]])))
        self.coef1 = to(betas * ab_prev.sqrt() / (1.0 - ab))
        self.coef2 = to((1.0 - ab_prev) * (1.0 - betas).sqrt() / (1.0 - ab))

    def close(self):
        del self.unet
        torch.cuda.empty_cache()

    def _noise(self, gens, shape) -> torch.Tensor:
        return torch.stack([torch.randn(shape, generator=g, dtype=torch.float32) for g in gens]
                           ).to(self.device)

    @torch.no_grad()
    def __call__(self, seeds) -> torch.Tensor:
        gens = [torch.Generator("cpu").manual_seed(int(s)) for s in seeds]
        shape = (3, self.res, self.res)
        x = self._noise(gens, shape)
        for i in reversed(range(len(self.t_model))):
            t = self.t_model[i].expand(len(seeds))
            # The chain is kept in float32 whatever the weights are: the variance head
            # is exponentiated and x0 divided by sqrt(alpha-bar), neither of which
            # survives half precision at the small-t end of the schedule.
            out = self.unet(x.to(self.unet.dtype), t).sample.float()
            if self.learned:
                eps, var_raw = out.chunk(2, dim=1)
                frac = (var_raw + 1.0) / 2.0
                log_var = frac * self.log_beta[i] + (1.0 - frac) * self.post_log_var[i]
            else:
                eps, log_var = out, self.post_log_var[i].expand_as(out)
            x0 = ((x - (1.0 - self.ab[i]).sqrt() * eps) / self.ab[i].sqrt()).clamp(-1, 1)
            mean = self.coef1[i] * x0 + self.coef2[i] * x
            x = mean + (torch.exp(0.5 * log_var) * self._noise(gens, shape) if i else 0.0)
        return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ckpt", required=True, help="A train_adm.py output dir (ema/ + scheduler/).")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--grid", default=None, help="Write one grid PNG here.")
    p.add_argument("--cols", type=int, default=None)
    p.add_argument("--out-dir", default=None, help="Write <seed>.png here.")
    args = p.parse_args()

    from PIL import Image

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    sampler = ADMSampler(args.ckpt, args.device, args.steps)
    seeds = np.arange(args.seed0, args.seed0 + args.n)
    out = []
    import time
    t0 = time.time()
    for i in range(0, len(seeds), args.batch):
        out.append(sampler(seeds[i:i + args.batch]).cpu())
        print(f"[adm-sample] {min(i + args.batch, len(seeds))}/{len(seeds)} "
              f"({(time.time() - t0) / min(i + args.batch, len(seeds)):.2f} s/img)", flush=True)
    imgs = torch.cat(out).permute(0, 2, 3, 1).numpy()

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        for s, im in zip(seeds, imgs):
            Image.fromarray(im).save(os.path.join(args.out_dir, f"{int(s):06d}.png"))
        print(f"[adm-sample] {len(seeds)} PNGs -> {args.out_dir}", flush=True)
    if args.grid:
        cols = args.cols or int(np.ceil(np.sqrt(len(imgs))))
        rows = int(np.ceil(len(imgs) / cols))
        h, w = imgs.shape[1:3]
        g = np.full((rows * h + (rows + 1) * 2, cols * w + (cols + 1) * 2, 3), 150, np.uint8)
        for k, im in enumerate(imgs):
            r, c = divmod(k, cols)
            g[2 + r * (h + 2):2 + r * (h + 2) + h, 2 + c * (w + 2):2 + c * (w + 2) + w] = im
        os.makedirs(os.path.dirname(os.path.abspath(args.grid)), exist_ok=True)
        Image.fromarray(g).save(args.grid)
        print(f"[adm-sample] grid -> {args.grid}", flush=True)


if __name__ == "__main__":
    main()
