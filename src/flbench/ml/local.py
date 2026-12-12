"""
Local (non-federated) training on data of one or several hospitals.
"""

from __future__ import annotations

__all__ = [
    "train_local",
]

import argparse
import os

import rich
import torch
from torch.utils.tensorboard import SummaryWriter

from flbench._types import Any, cast
from flbench.data import class_names, get_patient_ids, n_hospitals
from flbench.ml.models.cnn import MODEL_TYPE, Model
from flbench.ml.samplers import build_sampler, print_sampler_tree
from flbench.ml.schedulers import LRScheduler, PlateauCosineLRScheduler, PlateauLRScheduler
from flbench.ml.training import ValidModel, load_model, save_checkpoint, setup_devices, train, validate
from flbench.ml.util import (
    build_model,
    build_optimizer,
    create_checkpoint,
    create_config,
    get_run_name,
    prepare_data,
    summarize_test_accs,
)
from flbench.util import DotDict, get_arg_names, get_default_args


def train_local(
    cfg: DotDict[str, Any],
    *,
    write_checkpoint: bool = True,
    write_tensorboard: bool = True,
    custom_timestamp: str | None = None,
    profile: bool = False,
) -> str | None:
    """
    Trains the model on the training patients of the hospitals in *cfg* and returns the checkpoint path.
    """
    # device and rng setup
    _, compute_device, data_generator, compute_generator = setup_devices(cfg.general.seed, use_gpu=True)

    # run name from important parameters
    run_name = get_run_name(cfg, timestamp=custom_timestamp or True)
    rich.print(f"run name: [bold]{run_name}[/]")
    print()

    # paths
    writer_path = os.path.join(os.environ["FLB_OUTPUT_DIR"], "tensorboard", MODEL_TYPE, run_name)
    model_path = os.path.join(os.environ["FLB_OUTPUT_DIR"], "models", MODEL_TYPE, f"{run_name}.pt")

    # load the selected hospitals and split their patients into training, validation and testing
    train_data, valid_data, test_data = prepare_data(cfg, cfg.data.hospitals, data_generator)

    # setup samplers
    train_sampler = build_sampler(
        train_data,
        weighting=cfg.data.weighting,
        shuffle=True,
        repeat=True,
        generator=data_generator,
    )
    valid_sampler = build_sampler(
        valid_data,
        weighting=cfg.data.weighting,
        shuffle=False,
        repeat=False,
        generator=data_generator,
    )
    rich.print(f"training patients  : [bold]{train_data.n_patients}[/] ([bold]{train_data.n_patches:_}[/] patches)")
    rich.print(f"validation patients: [bold]{valid_data.n_patients}[/] ([bold]{valid_data.n_patches:_}[/] patches)")
    rich.print(f"test patients      : [bold]{test_data.n_patients}[/] ([bold]{test_data.n_patches:_}[/] patches)")
    print("training sampler:")
    print_sampler_tree(
        train_sampler,
        names=[h.name for h in train_data.hospitals],
        batch_size=cfg.training.batch_size,
    )
    print()

    # define model, keeping all constructor arguments but the generator to store them in the checkpoint
    with compute_device:
        model, model_kwargs = build_model(cfg, generator=compute_generator)
    rich.print(f"model parameters: [bold]{sum(p.numel() for p in model.parameters()):_}[/]")

    # compile the full model in place, keeping the object and its state dict keys
    if cfg.general.compile_model:
        model.compile()

    # setup optimizer
    optimizer = build_optimizer(model, cfg)

    # setup scheduler
    scheduler_cls: type[LRScheduler]
    match cfg.scheduler.type:
        case "plateau":
            scheduler_cls = PlateauLRScheduler
        case "plateau_cosine":
            scheduler_cls = PlateauCosineLRScheduler
        case _:
            raise ValueError(f"unknown scheduler type: {cfg.scheduler.type}")
    scheduler_arg_names = get_arg_names(scheduler_cls)
    scheduler = scheduler_cls(
        optimizer=optimizer,
        **{k: v for k, v in cfg.scheduler.items() if k in scheduler_arg_names},
    )

    # define loss
    loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

    # define tensorboard writer
    writer = None
    if write_tensorboard:
        writer = SummaryWriter(writer_path, **cfg.tensorboard)
        writer.add_custom_scalars({
            "losses": {
                "train vs valid": ["Multiline", ["train/loss", "valid/loss"]],
            },
            "accuracies": {
                name: ["Multiline", [f"train/acc_{name}", f"valid/acc_{name}"]]
                for name in class_names
            },
        })

    # training loop
    print("starting training loop")
    best = train(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        train_sampler=train_sampler,
        valid_sampler=valid_sampler,
        class_names=class_names,
        device=compute_device,
        generators={"data": data_generator, "compute": compute_generator},
        batch_size=cfg.training.batch_size,
        valid_batch_size=cfg.validation.batch_size,
        max_grad_norm=cfg.training.max_grad_norm,
        log_every=cfg.training.log_every,
        validate_every=cfg.validation.validate_every,
        stopping_patience=cfg.validation.stopping_patience,
        min_delta=cfg.validation.min_delta,
        max_steps=cfg.training.max_steps,
        writer=writer,
        profile=profile,
        handle_interrupt=write_checkpoint,
    )

    # load the best model again
    if best.model is None:
        msg = "no best model found, training ended before the first validation after warmup"
        if write_checkpoint:
            raise RuntimeError(msg)
        print(msg)
        return None
    print()
    print(f"loading best state from step {best.step}")
    model.load_state_dict(best.model)

    # evaluate on the held-out patients of the selected hospitals
    eval_sampler = build_sampler(test_data, shuffle=False, repeat=False)
    _, _, hospital_accs = validate(
        cast(ValidModel, model),
        eval_sampler,
        loss_fn,
        cfg.validation.batch_size,
        compute_device,
    )
    # per hospital, pooled, and averaged with the hospital weights of the training batches
    test_accs = summarize_test_accs(
        [h.id for h in test_data.hospitals],
        hospital_accs,
        [h.n_patches for h in test_data.hospitals],
        train_sampler.normalized_weights,
    )
    print("accuracies on held-out patients:")
    for name, acc in test_accs.items():
        rich.print(f"  {name:<10}: [bold]{acc:.4f}[/]")
        if writer is not None:
            writer.add_scalar(f"test/acc_{name}", acc, best.step)

    # nothing to do here if not saving the model
    if not write_checkpoint:
        return None

    # save the checkpoint of the best model, with the states needed to resume the training
    checkpoint = create_checkpoint(
        cfg=cfg,
        model_kwargs=model_kwargs,
        model_state=best.model,
        step=best.step,
        valid_loss=best.loss,
        test_accs=test_accs,
        splits={
            "train": get_patient_ids(train_data),
            "valid": get_patient_ids(valid_data),
            "test": get_patient_ids(test_data),
        },
        optimizer_state=best.optimizer,
        scheduler_state=best.scheduler,
        generator_states=best.generators,
    )
    save_checkpoint(model_path, checkpoint)
    print(f"saved model at {model_path}")

    # load the model again from the checkpoint, and compare both in eval mode on a training batch
    print("comparing saved to original model response")
    model_saved, _ = load_model(model_path, Model, device=compute_device)
    if cfg.general.compile_model:
        model_saved.compile()
    model.eval()
    model_saved.eval()
    images = train_sampler.sample(cfg.training.batch_size)[0].to(compute_device)
    with torch.no_grad():
        logits = model(images)
        logits_saved = model_saved(images)
    assert torch.allclose(logits, logits_saved), "logits from the original and saved models do not match"
    rich.print("[green]success[/]")

    return model_path


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(MODEL_TYPE, help=f"{MODEL_TYPE} training", description=__doc__)
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    # defaults of the config and of the training options
    defaults = DotDict({**get_default_args(create_config), **get_default_args(train_local)})
    parser.add_argument(
        "--hospitals",
        type=int,
        nargs="+",
        choices=list(range(n_hospitals)),
        help="hospitals whose training patients are used; default: all",
    )
    parser.add_argument(
        "--augment",
        choices=["none", "geometric"],
        default=defaults.augment,
        help="augmentation of training batches; geometric: random flips and 90 degree rotations; default: %(default)s",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=defaults.width,
        help="number of channels of the first convolution, doubled in each following one; default: %(default)s",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=defaults.learning_rate,
        help="learning rate of the optimizer; default: %(default)s",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=defaults.weight_decay,
        help="weight decay of convolution and linear weights; default: %(default)s",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size,
        help="number of patches per training batch; default: %(default)s",
    )
    parser.add_argument(
        "--scheduler",
        default=defaults.scheduler_type,
        choices=["plateau", "plateau_cosine"],
        help="learning rate scheduler; default: %(default)s",
    )
    parser.add_argument(
        "--lr-warmup",
        type=int,
        default=defaults.lr_warmup,
        help="number of linear lr warmup steps; default: %(default)s",
    )
    parser.add_argument(
        "--lr-factor",
        type=float,
        default=defaults.lr_factor,
        help="factor to reduce the lr scale by on plateaus (plateau only); default: %(default)s",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=defaults.lr_patience,
        help="number of validations without improvement to detect a plateau; default: %(default)s",
    )
    parser.add_argument(
        "--t-max",
        type=int,
        default=defaults.t_max,
        help="number of cosine decay steps after the plateau (plateau_cosine only); default: %(default)s",
    )
    parser.add_argument(
        "--min-lr-scale",
        type=float,
        default=defaults.min_lr_scale,
        help="minimum lr scale, early stopping only starts counting once reached; default: %(default)s",
    )
    parser.add_argument(
        "--lr-decay-start",
        type=int,
        default=defaults.lr_decay_start,
        help="training step at which the cosine decay starts at the latest, disabled when negative (plateau_cosine "
        "only); default: %(default)s",
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=defaults.test_split,
        help="fraction of patients per hospital held out for testing; default: %(default)s",
    )
    parser.add_argument(
        "--valid-split",
        type=float,
        default=defaults.valid_split,
        help="fraction of the remaining patients per hospital used for validation; default: %(default)s",
    )
    parser.add_argument(
        "--weighting",
        default=defaults.weighting,
        choices=["size", "equal"],
        help="weights of hospitals in batches, by number of patches or equal; default: %(default)s",
    )
    parser.add_argument(
        "--mmap",
        action=argparse.BooleanOptionalAction,
        default=defaults.mmap,
        help="memory-map or read all images into memory; %(default)s",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults.seed,
        help="seed of the random generators of the training; default: %(default)s",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=defaults.max_steps,
        help="maximum number of training steps, unlimited when not positive; default: %(default)s",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=defaults.compile_model,
        help="compile the full model; default: %(default)s",
    )
    parser.add_argument(
        "--checkpoint",
        dest="write_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=defaults.write_checkpoint,
        help="write the checkpoint of the best model and test its reloading; default: %(default)s",
    )
    parser.add_argument(
        "--tensorboard",
        dest="write_tensorboard",
        action=argparse.BooleanOptionalAction,
        default=defaults.write_tensorboard,
        help="log to tensorboard; default: %(default)s",
    )
    parser.add_argument(
        "--no-write",
        "-n",
        action="store_true",
        help="shorthand for --no-checkpoint --no-tensorboard",
    )
    parser.add_argument(
        "--profile",
        "-p",
        action="store_true",
        help="enable training profiling",
    )
    parser.add_argument(
        "--timestamp",
        help="custom timestamp to end the run name with; default: the current date and time",
    )


def _run(args: argparse.Namespace) -> None:
    train_local(
        create_config(
            hospital_ids=args.hospitals,
            width=args.width,
            augment=args.augment,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            scheduler_type=args.scheduler,
            lr_warmup=args.lr_warmup,
            lr_factor=args.lr_factor,
            lr_patience=args.lr_patience,
            t_max=args.t_max,
            min_lr_scale=args.min_lr_scale,
            lr_decay_start=args.lr_decay_start,
            test_split=args.test_split,
            valid_split=args.valid_split,
            weighting=args.weighting,
            mmap=args.mmap,
            seed=args.seed,
            max_steps=args.max_steps,
            compile_model=args.compile,
        ),
        write_checkpoint=args.write_checkpoint and not args.no_write,
        write_tensorboard=args.write_tensorboard and not args.no_write,
        custom_timestamp=args.timestamp,
        profile=args.profile,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())
