"""The one function EdgeCape wants out of transformers.

WHY THIS EXISTS
backbones/dino.py imports exactly one symbol from transformers:

    from transformers.models.vit_mae.modeling_vit_mae import (
        get_2d_sincos_pos_embed_from_grid,
    )

and the DINO class it feeds is never instantiated, because the config loads
DINOv2 through torch.hub (detectors/EdgeCape.py:36). Pulling the whole library
in for it is not free: a transformers new enough for this environment's
Python refuses to load torch models under torch 2.0.1, and pinning an old one
drags huggingface_hub down with it, which breaks the `kernels` package --
and `kernels` registers a setuptools entry point, so `setup.py develop` then
fails for EdgeCape itself. One sin-cos helper is not worth that.

FAITHFULNESS
This is the MAE positional-embedding helper, unchanged since the original
facebookresearch/mae release and byte-identical across transformers versions.
It is pure numpy with no state, so there is nothing to drift.

Like the fairseq shim beside it, this package reaches PYTHONPATH only when the
real import fails, and EdgeCape's own source is never edited.
"""
import numpy as np


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """embed_dim: output dimension per position. pos: positions, (M,). -> (M, D)"""
    if embed_dim % 2 != 0:
        raise ValueError('embed_dim must be even')

    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000 ** omega          # (D/2,)

    pos = pos.reshape(-1)                 # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)
    emb_cos = np.cos(out)
    return np.concatenate([emb_sin, emb_cos], axis=1)   # (M, D)


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """Half the dimensions encode the row index, half the column index."""
    if embed_dim % 2 != 0:
        raise ValueError('embed_dim must be even')

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)
    return np.concatenate([emb_h, emb_w], axis=1)                       # (H*W, D)
