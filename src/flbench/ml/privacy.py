"""
Privacy tools:
- Differential privacy of the local training using DP-SGD with Opacus
- homomorphic encryption of client updates ising CKKS with TenSEAL
"""

from __future__ import annotations

__all__ = [
    "PatchDataset",
    "aggregate_encrypted",
    "create_ckks_keys",
    "decrypt_state",
    "encrypt_state",
    "load_ckks_context",
]

import os

import numpy as np
import tenseal as ts
import torch

from flbench._types import Sequence
from flbench.data import CamelyonData

# encryption parameters
CKKS_POLY_MODULUS_DEGREE = 8192
CKKS_COEFF_MOD_BIT_SIZES = [60, 40, 60]
CKKS_SCALE = 2**40


class PatchDataset(torch.utils.data.Dataset):
    """
    Dataset over the patches at *indices* of *data*
    """

    def __init__(self, data: CamelyonData, indices: np.ndarray) -> None:
        super().__init__()

        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # torch dataset interface
        return self.__getitems__([idx])[0]

    def __getitems__(self, idxs: Sequence[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # torch dataset interface
        # one sorted read per batch instead of one per patch
        rows = np.sort(self.indices[np.asarray(idxs, dtype=np.int64)])
        images = torch.from_numpy(np.ascontiguousarray(self.data.images[rows]))
        labels = torch.from_numpy(self.data.labels[rows])
        return list(zip(images, labels))


def create_ckks_keys(directory: str) -> None:
    """
    Creates the CKKS contexts, writing secret key for the clients and the public key for the server in *directory*.
    """
    # create the context
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=CKKS_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=CKKS_COEFF_MOD_BIT_SIZES,
    )
    ctx.global_scale = CKKS_SCALE

    # write to disk
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, "secret.ctx"), "wb") as f:
        f.write(ctx.serialize(save_secret_key=True))
    with open(os.path.join(directory, "public.ctx"), "wb") as f:
        f.write(ctx.serialize(save_secret_key=False))


def load_ckks_context(directory: str, secret: bool) -> ts.Context:
    """
    Loads the CKKS context from *directory*.
    """
    name = "secret.ctx" if secret else "public.ctx"
    with open(os.path.join(directory, name), "rb") as f:
        return ts.context_from(f.read())


def float_keys(state: dict[str, torch.Tensor]) -> list[str]:
    # only float entries are encrypted, others (e.g. batch counters of batch norm) stay local
    return [k for k, v in state.items() if v.is_floating_point()]


def encrypt_state(ctx: ts.Context, state: dict[str, torch.Tensor]) -> bytes:
    """
    Encrypts the float entries of *state*, flattened in their order, into one serialized CKKS vector.
    """
    flat = torch.cat([state[k].detach().cpu().flatten().double() for k in float_keys(state)])
    return ts.ckks_vector(ctx, flat.tolist()).serialize()


def decrypt_state(ctx: ts.Context, data: bytes, template: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Decrypts *data* into a state with the shapes and dtypes of *template*. Non-float entries are kept as is.
    (TODO: better distinction, not just by type)
    """
    flat = torch.tensor(ts.ckks_vector_from(ctx, data).decrypt(), dtype=torch.float64)
    state = dict(template)
    offset = 0
    for k in float_keys(template):
        t = template[k]
        state[k] = flat[offset:offset + t.numel()].reshape(t.shape).to(t.dtype).to(t.device)
        offset += t.numel()
    if offset != len(flat):
        raise ValueError(f"decrypted {len(flat)} values, but the template has {offset}")
    return state


def aggregate_encrypted(ctx: ts.Context, payloads: Sequence[bytes], weights: Sequence[float]) -> bytes:
    """
    Weighted mean of the serialized CKKS vectors *payloads*.
    """
    sum_weights = float(sum(weights))
    mean: ts.CKKSVector | None = None
    for data, weight in zip(payloads, weights):
        term = ts.ckks_vector_from(ctx, data) * (float(weight) / sum_weights)
        mean = term if mean is None else mean + term
    if mean is None:
        msg = "no payloads to aggregate"
        raise ValueError(msg)
    return mean.serialize()
