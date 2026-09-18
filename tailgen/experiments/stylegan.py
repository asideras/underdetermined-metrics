"""Loading and sampling a StyleGAN2 checkpoint, in one place.

WHY THIS IS ITS OWN MODULE. Two zoo rosters sample StyleGAN2 -- the released
CelebA-HQ generator and the two trained here on hands -- and what a *seed* means
has to be the same for both. ``latents`` fixes one RandomState per seed and
``generate`` fixes ``noise_mode='const'``; a second copy of either would be a
second definition of "seed", and the panels rest on a seed meaning the same
latent wherever it is drawn.

    scripts/00_prereqs.sh   fetches BOTH artifacts this needs
    tailgen/experiments/model_zoo.py   builds the samplers that call it
"""

from __future__ import annotations

import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: The released CelebA-HQ generator, and the clone needed to unpickle it.
PKL = os.path.join(REPO, "checkpoints", "stylegan2", "stylegan2-celebahq-256x256.pkl")
SG3 = os.path.join(REPO, "vendor", "stylegan3")


def load_generator(pkl: str, sg3: str, device: str):
    """``G_ema`` from a StyleGAN2 pickle, via NVlabs/stylegan3's own loader.

    The pickle stores the network as code references into ``torch_utils`` and
    ``training``, so it cannot be unpickled without that repo on the path --
    which is also why the checkpoint alone is not a self-contained artifact and
    ``scripts/00_prereqs.sh`` fetches both.
    """
    if not os.path.isdir(sg3):
        raise SystemExit(f"NVlabs/stylegan3 not found at {sg3}. Run scripts/00_prereqs.sh")
    if not os.path.isfile(pkl):
        raise SystemExit(f"no checkpoint at {pkl}. Run scripts/00_prereqs.sh")
    if sg3 not in sys.path:
        sys.path.insert(0, sg3)
    import dnnlib
    import legacy

    with dnnlib.util.open_url(pkl) as fh:
        G = legacy.load_network_pkl(fh)["G_ema"]
    return G.to(device).eval()


def latents(G, seeds: np.ndarray, device: str) -> torch.Tensor:
    """z for a list of seeds, one RandomState per seed.

    Per-seed rather than one stream for the whole batch, which is StyleGAN's own
    convention (``gen_images.py``) and the property the panels rest on: seed s
    means the same z whatever batch it is drawn in and whatever else was drawn
    before it. It is what lets the zoo split one seed list across two GPUs.
    """
    z = np.stack([np.random.RandomState(int(s)).randn(G.z_dim) for s in seeds])
    return torch.from_numpy(z).to(device, torch.float32)


@torch.no_grad()
def generate(G, seeds: np.ndarray, psi: float, device: str) -> torch.Tensor:
    """One batch of samples as uint8 CHW, ready for the same path real images take.

    ``noise_mode='const'`` fixes StyleGAN's per-layer noise inputs to the buffers
    stored in the checkpoint. The alternative, 'random', would add a second
    source of sample-to-sample variation that is NOT indexed by the seed, so two
    passes over one seed list would no longer be paired and a panel could not be
    regenerated. The truncation is then the only thing that differs between one
    psi and the next, sample for sample.

    Images arrive in [-1, 1]; the affine to uint8 is StyleGAN's own.
    """
    img = G(latents(G, seeds, device), None, truncation_psi=psi, noise_mode="const")
    return (img * 127.5 + 128).clamp(0, 255).to(torch.uint8)


__all__ = ["PKL", "SG3", "load_generator", "latents", "generate"]
