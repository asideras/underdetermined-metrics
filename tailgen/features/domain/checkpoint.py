"""Reading and writing a domain-trained encoder, with an identity attached.

A pretrained backbone is identified by a hub id: ``facebook/dinov2-large`` names
one specific set of weights forever. A domain-trained encoder has no such name.
Two runs of the SAME architecture on the SAME reference set differ -- different
initialisation, different shuffle -- and a cache built from one is not a cache
built from the other. So the identity is computed from the weights themselves:

    <tag>/<arch>/d<latent>@<sha256(state_dict)[:12]>

which goes into the cache meta as ``model_id``. Two runs of one architecture are
then distinguishable by inspection of the meta, and ``cache_features.py`` refuses
to extend a cache whose recorded encoder is not the one now on disk.

The checkpoint also carries the PREPROCESSING it was trained under, and the
extractor builds its transform from that record rather than from the module
default. An encoder can therefore never be embedded through a pipeline other
than the one it was fitted through, even if the default later changes.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Optional

import torch

CKPT_VERSION = 1


def state_dict_sha(sd: dict) -> str:
    """A content hash of the weights: order-independent, dtype- and shape-aware.

    Keys are sorted and each tensor contributes its name, dtype, shape and raw
    bytes, so two checkpoints hash equal only if they hold the same parameters
    with the same values -- which is exactly the identity the cache meta needs.
    """
    h = hashlib.sha256()
    for k in sorted(sd):
        v = sd[k]
        t = v.detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def save(path: str, *, arch: str, arch_kwargs: dict, state_dict: dict,
         preprocess: dict, training: dict, data: dict) -> str:
    """Write a checkpoint and return its weight sha. Never overwrites silently.

    ``preprocess`` is the transform's parameters, ``data`` identifies the exact
    pool it was fitted on, and ``training`` the recipe. A sidecar ``.json`` holds
    everything except the tensors, so the provenance of a run can be read without
    loading torch or the weights.
    """
    sd = {k: v.detach().cpu() for k, v in state_dict.items()}
    sha = state_dict_sha(sd)
    meta = {"version": CKPT_VERSION, "arch": arch, "arch_kwargs": arch_kwargs,
            "preprocess": preprocess, "training": training, "data": data,
            "weights_sha256": sha}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({**meta, "state_dict": sd}, tmp)
    os.replace(tmp, path)
    with open(os.path.splitext(path)[0] + ".json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return sha


def load(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(
            f"no encoder checkpoint at {path}\nTrain it first, e.g.\n"
            f"  python experiments/train_domain_encoder.py --scenario "
            f"{os.path.splitext(os.path.basename(path))[0]}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("version") != CKPT_VERSION:
        raise SystemExit(f"{path}: checkpoint version {ck.get('version')}, "
                         f"this code writes {CKPT_VERSION}")
    # The stored sha is what the cache meta will record, so it is verified on
    # every load rather than trusted: a truncated or edited checkpoint that still
    # unpickles would otherwise be indistinguishable from the real one.
    sha = state_dict_sha(ck["state_dict"])
    if sha != ck["weights_sha256"]:
        raise SystemExit(f"{path}: weights hash {sha[:12]} does not match the "
                         f"recorded {ck['weights_sha256'][:12]} -- corrupt checkpoint")
    return ck
