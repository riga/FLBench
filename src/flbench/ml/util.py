"""
Definition of the training task (CNN on Camelyon17), shared by local and federated training: config, data, model,
optimizer, run names, output paths and checkpoints.
"""

from __future__ import annotations

__all__ = [
    "build_model",
    "build_optimizer",
    "config_from_run_config",
    "create_checkpoint",
    "create_config",
    "get_run_name",
    "prepare_data",
    "split_data",
    "summarize_test_accs",
]

import os
import tomllib

import numpy as np
import torch

from flbench._types import Any, Literal, Sequence
from flbench.data import CamelyonData, class_names, load_camelyon, n_hospitals
from flbench.ml.models.cnn import MODEL_TYPE, Model
from flbench.ml.training import create_run_name
from flbench.util import DotDict


def _flwr_to_legacy_config(run_config: dict[str, Any]) -> dict[str, Any]:
    # TODO: fully make use of the flower config style (the DotDict style config came from the pure local tests ...)
    # hard-coded aliases
    aliases = {"num-rounds": "n_rounds", "optimizer": "optimizer_type"}
    # convert
    return {
        aliases.get(key, key.replace("-", "_")): value
        for key, value in run_config.items()
    }


def _load_defaults() -> dict[str, Any]:
    # read the flower config in pyproject.toml
    with open(os.path.expandvars("$FLB_DIR/pyproject.toml"), "rb") as f:
        return _flwr_to_legacy_config(tomllib.load(f)["tool"]["flwr"]["app"]["config"])


_defaults = _load_defaults()


def create_config(
    *,
    mode: Literal["local", "federated"] = "local",
    hospital_ids: Sequence[int] | None = None,
    seed: int = _defaults["seed"],
    compile_model: bool = False,
    test_split: float = _defaults["test_split"],
    valid_split: float = _defaults["valid_split"],
    weighting: Literal["size", "equal"] = "size",
    mmap: bool = _defaults["mmap"],
    width: int = _defaults["width"],
    augment: Literal["none", "geometric"] = _defaults["augment"],
    batch_size: int = _defaults["batch_size"],
    max_steps: int = -1,
    valid_batch_size: int = _defaults["valid_batch_size"],
    optimizer_type: Literal["adamw", "sgd"] = _defaults["optimizer_type"],
    learning_rate: float = _defaults["learning_rate"],
    weight_decay: float = _defaults["weight_decay"],
    scheduler_type: Literal["plateau", "plateau_cosine"] = "plateau",
    lr_warmup: int = 250,
    lr_factor: float = _defaults["lr_factor"],
    lr_patience: int = _defaults["lr_patience"],
    t_max: int = 5_000,
    min_lr_scale: float = _defaults["min_lr_scale"],
    lr_decay_start: int = 15_000,
    stopping_patience: int = _defaults["stopping_patience"],
    n_rounds: int = _defaults["n_rounds"],
    local_steps: int = _defaults["local_steps"],
    strategy: Literal["fedavg", "fedprox", "fedadam", "scaffold"] = _defaults["strategy"],
    fedprox_mu: float = _defaults["fedprox_mu"],
    fedadam_lr: float = _defaults["fedadam_lr"],
    fedadam_beta1: float = _defaults["fedadam_beta1"],
    fedadam_beta2: float = _defaults["fedadam_beta2"],
    fedadam_tau: float = _defaults["fedadam_tau"],
    scaffold_lr: float = _defaults["scaffold_lr"],
    scaffold_batches: int = _defaults["scaffold_batches"],
    dp_epsilon: float = _defaults["dp_epsilon"],
    dp_delta: float = _defaults["dp_delta"],
    dp_clip: float = _defaults["dp_clip"],
    ckks: bool = _defaults["ckks"],
    ckks_check: bool = _defaults["ckks_check"],
) -> DotDict[str, DotDict[str, Any]]:
    return DotDict.wrap({
        "general": {
            "mode": mode,
            "seed": seed,
            "compile_model": compile_model,
        },
        "data": {
            "hospitals": list(range(n_hospitals)) if hospital_ids is None else sorted(hospital_ids),
            "test_split": test_split,  # fraction of patients per hospital
            "valid_split": valid_split,  # fraction of the remaining patients per hospital
            "weighting": weighting,  # relative hospital weights in batches, local training only
            "mmap": mmap,
        },
        "model": {
            "width": width,
            "n_groups": 8,
            "augment": augment,
        },
        "training": {
            "batch_size": batch_size,
            "max_grad_norm": 1.5,
            "max_steps": max_steps,  # local training only
            "log_every": 10,  # in units of training steps
        },
        "validation": {
            "batch_size": valid_batch_size,
            "validate_every": 500,  # in units of training steps, local training only
            "stopping_patience": stopping_patience,  # in units of validations
            "min_delta": 1e-4,  # min improvement to reset the stopping patience
        },
        "optimizer": {
            "type": optimizer_type,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "betas": (0.9, 0.98),
        },
        "scheduler": {
            "type": scheduler_type,
            "warmup": lr_warmup,  # in units of training steps, local training only
            "factor": lr_factor,  # plateau only
            "patience": lr_patience,  # in units of validations
            "min_delta": 0.0,  # min improvement to reset the plateau patience
            "t_max": t_max,  # in units of training steps, plateau_cosine only
            "decay_start": lr_decay_start,  # max training steps until decay if >= 0, plateau_cosine only
            "min_scale": min_lr_scale,
        },
        "federation": {
            "n_rounds": n_rounds,  # federated training only
            "local_steps": local_steps,  # training steps per round on each client, federated training only
            "strategy": strategy,
            "fedprox_mu": fedprox_mu,
            "fedadam_lr": fedadam_lr,
            "fedadam_beta1": fedadam_beta1,
            "fedadam_beta2": fedadam_beta2,
            "fedadam_tau": fedadam_tau,
            "scaffold_lr": scaffold_lr,
            "scaffold_batches": scaffold_batches,  # batches to estimate the client control variates
        },
        "privacy": {
            "dp_epsilon": dp_epsilon,  # target per hospital over all rounds, disabled when <= 0
            "dp_delta": dp_delta,  # 1 / number of training patches per hospital when <= 0
            "dp_clip": dp_clip,  # clipping norm of the per-sample gradients
            "ckks": ckks,
            "ckks_check": ckks_check,  # the server also decrypts to compare with the plain mean, diagnostics only
        },
        "tensorboard": {
            "flush_secs": 10,
        },
    })


def config_from_run_config(run_config: dict[str, Any]) -> DotDict[str, DotDict[str, Any]]:
    """
    Federated training config from the flower run config (see pyproject.toml), for all clients.
    """
    config_args = _flwr_to_legacy_config(run_config)
    n_clients = config_args.pop("num_clients")
    return create_config(mode="federated", hospital_ids=list(range(n_clients)), **config_args)


def prepare_data(
    cfg: DotDict[str, Any],
    hospital_ids: Sequence[int],
    generator: torch.Generator,
) -> tuple[CamelyonData, CamelyonData, CamelyonData]:
    """
    Loads *hospital_ids* and splits their patients into training, validation and test data.
    """
    return split_data(cfg, load_camelyon(hospital_ids, mmap=cfg.data.mmap), generator)


def split_data(
    cfg: DotDict[str, Any],
    data: CamelyonData,
    generator: torch.Generator,
) -> tuple[CamelyonData, CamelyonData, CamelyonData]:
    # "test" patients first, then splot validation patients from the remaining once
    train_data, test_data = data.split(1.0 - cfg.data.test_split, generator)
    train_data, valid_data = train_data.split(1.0 - cfg.data.valid_split, generator)
    return train_data, valid_data, test_data


def build_model(
    cfg: DotDict[str, Any],
    generator: torch.Generator | None = None,
) -> tuple[Model, dict[str, Any]]:
    model_kwargs: dict[str, Any] = dict(**cfg.model, output_dim=len(class_names))
    return Model(**model_kwargs, generator=generator), model_kwargs


def build_optimizer(
    model: torch.nn.Module,
    cfg: DotDict[str, Any],
    learning_rate: float | None = None,
) -> torch.optim.Optimizer:
    """
    AdamW or plain SGD with weight decay applied only to the weights of convolutional and linear layers.
    """
    params_wd: list[torch.nn.parameter.Parameter] = []
    params_no_wd: list[torch.nn.parameter.Parameter] = []
    for module in model.modules():
        for name, param in module.named_parameters(recurse=False):
            use_wd = isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)) and name == "weight"
            (params_wd if use_wd else params_no_wd).append(param)

    param_groups = [
        {"name": "wd", "params": params_wd, "weight_decay": cfg.optimizer.weight_decay},
        {"name": "no_wd", "params": params_no_wd, "weight_decay": 0.0},
    ]
    lr = cfg.optimizer.learning_rate if learning_rate is None else learning_rate
    # checkpoints before the sgd option have no optimizer type
    if cfg.optimizer.get("type", "adamw") == "sgd":
        return torch.optim.SGD(param_groups, lr=lr)
    return torch.optim.AdamW(param_groups, lr=lr, betas=cfg.optimizer.betas)


def get_run_name(cfg: DotDict[str, Any], timestamp: bool | str = True) -> str:
    """
    Run name from the important parameters of *cfg*.
    """
    federated = cfg.general.mode == "federated"
    all_hospitals = cfg.data.hospitals == list(range(n_hospitals))
    return create_run_name(
        [
            ("", MODEL_TYPE),
            ("", "fl" if federated else "local"),
            ("ST", cfg.federation.strategy if federated else None),
            ("HO", None if all_hospitals else cfg.data.hospitals),
            ("SD", cfg.general.seed),
            ("WI", cfg.model.width),
            ("AU", cfg.model.augment),
            ("OP", None if cfg.optimizer.type == "adamw" else cfg.optimizer.type),
            ("LR", cfg.optimizer.learning_rate),
            ("WD", cfg.optimizer.weight_decay),
            ("BS", cfg.training.batch_size),
            ("LS", cfg.federation.local_steps if federated else None),
            ("MS", cfg.training.max_steps if not federated and cfg.training.max_steps > 0 else None),
            ("DP", cfg.privacy.dp_epsilon if federated and cfg.privacy.dp_epsilon > 0 else None),
            ("", "ckks" if federated and cfg.privacy.ckks else None),
        ],
        timestamp=timestamp,
    )


def summarize_test_accs(
    hospital_ids: Sequence[int],
    accs: Sequence[float],
    n_test: Sequence[int],
    weights: Sequence[float],
) -> dict[str, float]:
    """
    Returns
    - test accuracies per hospital
    - pooled over all test patches
    - averaged with the hospital weights of training
    """
    test_accs = {f"hospital_{h}": float(acc) for h, acc in zip(hospital_ids, accs)}
    if len(hospital_ids) > 1:
        accs_np = np.asarray(accs, dtype=float)
        n_test_np = np.asarray(n_test, dtype=float)
        weights_np = np.asarray(weights, dtype=float)
        test_accs["all"] = float((accs_np * n_test_np).sum() / n_test_np.sum())
        test_accs["weighted"] = float((accs_np * weights_np).sum() / weights_np.sum())
    return test_accs


def create_checkpoint(
    *,
    cfg: DotDict[str, Any],
    model_kwargs: dict[str, Any],
    model_state: dict[str, Any],
    step: int,
    valid_loss: float,
    test_accs: dict[str, float],
    splits: dict[str, dict[int, list[int]]],
    **extra: Any,
) -> dict[str, Any]:
    """
    Builds the checkpoint dict.
    """
    return {
        "model_kwargs": model_kwargs,
        "model_state": model_state,
        "step": step,
        "valid_loss": valid_loss,
        "test_accs": test_accs,
        "config": cfg.unwrap(),
        "split": splits,
        **extra,
    }
