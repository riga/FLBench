"""
Per-round history of federated trainings, stored as plain dicts in checkpoints.
"""

from __future__ import annotations

__all__ = [
    "HospitalRound",
    "Round",
    "load_history",
]

import dataclasses
import math

from flbench._types import Any, Self, Sequence


@dataclasses.dataclass
class HospitalRound:
    """
    Metrics of one hospital in one round.
    """

    # global model on the validation patches of the hospital
    valid_loss: float
    valid_acc: float
    valid_n: int
    # local training and the local model before aggregation
    train_loss: float
    local_valid_loss: float
    local_valid_acc: float
    # fields below are missing in older checkpoints
    local_test_acc: float = math.nan
    # client update w.r.t. the weighted mean update, nan with ckks
    update_norm: float = math.nan
    drift: float = math.nan
    update_cos: float = math.nan
    dp_epsilon: float = math.nan
    ckks_encrypt_time: float = math.nan
    ckks_decrypt_time: float = math.nan
    update_bytes: int | None = None
    train_time: float = math.nan

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


@dataclasses.dataclass
class Round:
    """
    Metrics tos tore results of one federated round.
    """

    round: int
    lr: float
    train_loss: float
    valid_loss: float
    valid_acc: float
    hospitals: dict[int, HospitalRound]
    # additional fields that might be missing in olds checkpoints
    update_norm: float = math.nan
    aggregate_time: float = math.nan
    round_time: float = math.nan
    ckks_error: float = math.nan

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Self:
        # fields wihtout "hospitals" as they are coonverted to HospitalRound's
        names = {f.name for f in dataclasses.fields(cls)} - {"hospitals"}
        return cls(
            **{k: v for k, v in d.items() if k in names},
            hospitals={int(h): HospitalRound.from_dict(m) for h, m in d["hospitals"].items()},
        )

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_history(entries: Sequence[dict[str, Any]]) -> list[Round]:
    """
    Convert the history stored in checkpoint entries.
    """
    return [Round.from_dict(entry) for entry in entries]
