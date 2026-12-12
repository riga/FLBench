"""
Evaluation of trained models on the held-out patients.
"""

from __future__ import annotations

__all__ = [
    "evaluate_model",
]

import argparse
import glob
import importlib
import os

import numpy as np
import rich
import torch
from rich.table import Table

from flbench._types import Any, Sequence
from flbench.data import CamelyonData, load_camelyon
from flbench.ml.metrics import compute_roc_auc
from flbench.ml.training import load_model, setup_devices
from flbench.ml.util import split_data
from flbench.util import DotDict

model_types = ["cnn"]


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    data: CamelyonData,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    # tumor probabilities and per-patch losses
    scores = np.empty(len(indices), dtype=np.float32)
    losses = np.empty(len(indices), dtype=np.float32)
    for start in range(0, len(indices), batch_size):
        rows = indices[start:start + batch_size]
        images = torch.from_numpy(np.ascontiguousarray(data.images[rows])).to(device)
        labels = torch.from_numpy(data.labels[rows]).to(device)
        logits = model(images).float()
        scores[start:start + len(rows)] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
        losses[start:start + len(rows)] = loss.cpu().numpy()
    return scores, losses


def evaluate_model(
    *,
    model_type: str,
    model_paths: str | Sequence[str],
    split: str = "test",
    output_dir: str = "$FLB_OUTPUT_DIR/eval",
    batch_size: int = 1024,
    use_gpu: bool = True,
    all_hospitals: bool = False,
) -> None:
    """
    Evaluates model(s) at *model_paths* on the *split* patients of the hospitals stored in their checkpoints (with
    *all_hospitals*, of all hospitals), printing metrics per hospital and saving per-patch scores.
    """
    # resolve model paths
    patterns = [model_paths] if isinstance(model_paths, str) else list(model_paths)
    paths = []
    for pattern in patterns:
        matches = sorted(glob.glob(os.path.expandvars(os.path.expanduser(pattern))))
        if not matches:
            raise FileNotFoundError(f"no model found matching '{pattern}'")
        paths.extend(matches)

    _, compute_device, _, _ = setup_devices(use_gpu=use_gpu)
    model_module = importlib.import_module(f"flbench.ml.models.{model_type}")
    data = load_camelyon()
    output_dir = os.path.join(os.path.expandvars(os.path.expanduser(output_dir)), model_type)

    for path in paths:
        model, checkpoint = load_model(path, model_module.Model, device=compute_device)
        stem = os.path.splitext(os.path.basename(path))[0]
        rich.print(f"\nloaded model [bold]{stem}[/] from step {checkpoint['step']}")
        trained_on = set(checkpoint["config"]["data"]["hospitals"])
        split_patients = checkpoint["split"][split]

        # rebuild the split of all hospitals from the stored config
        if all_hospitals:
            cfg: DotDict[str, Any] = DotDict.wrap(checkpoint["config"])
            _, _, generator, _ = setup_devices(cfg.general.seed, use_gpu=False)
            splits = dict(zip(("train", "valid", "test"), split_data(cfg, data, generator)))
            rebuilt = {h.id: [p.id for p in h.patients] for h in splits[split].hospitals}
            # validity check (now that seeding issue is solved)
            for h, ids in split_patients.items():
                if sorted(rebuilt[h]) != sorted(ids):
                    raise RuntimeError(f"rebuilt {split} split of hospital {h} dos not match the checkpoint {path}")
            split_patients = rebuilt

        # patches of the split patients with their hospital and patient ids
        indices_list = []
        hospital_list = []
        patient_list = []
        for h in data.hospitals:
            split_ids = set(split_patients.get(h.id, []))
            for p in h.patients:
                if p.id in split_ids:
                    indices_list.append(p.indices)
                    hospital_list.append(np.full(p.n_patches, h.id))
                    patient_list.append(np.full(p.n_patches, p.id))
        indices = np.concatenate(indices_list)
        order = np.argsort(indices)
        indices = indices[order]
        hospital_ids = np.concatenate(hospital_list)[order]
        patient_ids = np.concatenate(patient_list)[order]
        labels = data.labels[indices]

        # finally evaluat
        scores, losses = _evaluate(model, data, indices, batch_size, compute_device)

        # metrics per hospital and over all of them
        table = Table(title=f"{split} split", title_justify="left")
        for column in ("hospital", "trained on", "patients", "patches", "loss", "accuracy", "auc"):
            table.add_column(column, justify="left" if column == "hospital" else "right")
        groups: list[tuple[str, np.ndarray, bool | None]] = [
            (f"Hospital {h}", hospital_ids == h, h in trained_on)
            for h in np.unique(hospital_ids).tolist()
        ]
        groups.append(("All", np.ones(len(indices), dtype=bool), None))
        for name, mask, trained in groups:
            table.add_row(
                name,
                "" if trained is None else ("yes" if trained else "no"),
                str(len(np.unique(patient_ids[mask]))),
                f"{mask.sum():_}",
                f"{losses[mask].mean():.4f}",
                f"{((scores[mask] > 0.5) == labels[mask]).mean():.4f}",
                f"{compute_roc_auc(labels[mask], scores[mask]):.4f}",
            )
        rich.print(table)

        # save per-patch results
        output_path = os.path.join(output_dir, f"{stem}__{split}.npz")
        os.makedirs(output_dir, exist_ok=True)
        np.savez(
            output_path,
            index=indices,
            hospital=hospital_ids,
            patient=patient_ids,
            label=labels,
            score=scores,
            loss=losses,
        )
        rich.print(f"saved scores of [bold]{len(indices):_}[/] patches at {output_path}")


def _setup_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("eval", help="evaluate trained models", description=__doc__)
    _add_arguments(parser)
    parser.set_defaults(func=_run)


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model_type",
        choices=model_types,
        help="type of the model, as named by its module in flbench.ml.models",
    )
    parser.add_argument(
        "model_paths",
        nargs="+",
        help="path(s) or glob pattern(s) of model checkpoints",
    )
    parser.add_argument(
        "--split",
        "-s",
        default="test",
        choices=["train", "valid", "test"],
        help="patients to evaluate on, as stored in the checkpoint; default: %(default)s",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        default="$FLB_OUTPUT_DIR/eval",
        help="directory to save the scores to, in one subdirectory per model type; default: %(default)s",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=1024,
        help="number of patches per evaluation batch; default: %(default)s",
    )
    parser.add_argument(
        "--all-hospitals",
        action="store_true",
        help="evaluate the split patients of all hospitals, also of those not stored in the checkpoints",
    )
    parser.add_argument(
        "--cpu",
        dest="use_gpu",
        action="store_false",
        help="evaluate on the cpu even when a gpu is available",
    )


def _run(args: argparse.Namespace) -> None:
    evaluate_model(
        model_type=args.model_type,
        model_paths=args.model_paths,
        split=args.split,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        use_gpu=args.use_gpu,
        all_hospitals=args.all_hospitals,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    _add_arguments(parser)
    _run(parser.parse_args())
