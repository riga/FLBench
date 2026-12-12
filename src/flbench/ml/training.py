"""
Tools for handling training infrastructure like devices, checkpoints, accuracies and progress logging.

With inspirations from https://github.com/riga/ete.
"""

from __future__ import annotations

__all__ = [
    "TrainingLogger",
    "ValidModel",
    "create_run_name",
    "encode_value",
    "load_model",
    "profiling",
    "save_checkpoint",
    "setup_devices",
    "stop_on_interrupt",
    "train",
    "train_steps",
    "validate",
]

import contextlib
import copy
import datetime as dt
import os
import sys
import time

import torch
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn
from torch.utils.tensorboard import SummaryWriter

from flbench._types import Any, Callable, Iterator, Protocol, Self, Sequence, cast
from flbench.ml.metrics import compute_class_accs
from flbench.ml.samplers import MultiSampler, Sampler, leaf_weight
from flbench.ml.schedulers import LRScheduler
from flbench.util import DotDict


def setup_devices(
    seed: int | None = None,
    use_gpu: bool = True,
) -> tuple[torch.device, torch.device, torch.Generator, torch.Generator]:
    """
    Data device (cpu), compute device (gpu if available and *use_gpu*) and a generator on each, seeded with *seed*.
    """
    gpu_device_name = None
    if use_gpu:
        if torch.cuda.is_available():
            gpu_device_name = "cuda"
        elif torch.mps.is_available():
            gpu_device_name = "mps"
    data_device = torch.device("cpu")
    compute_device = torch.device(gpu_device_name or "cpu")

    data_generator = torch.Generator(device=data_device)
    compute_generator = torch.Generator(device=compute_device)
    if seed is not None:
        data_generator.manual_seed(seed)
        compute_generator.manual_seed(seed)

    return data_device, compute_device, data_generator, compute_generator


def encode_value(value: Any) -> str:
    """
    Compact *value* for names, e.g. 0.3 -> "0p3", 1e-5 -> "1em05", [512, 64] -> "512x64".
    """
    if isinstance(value, (list, tuple)):
        return "x".join(encode_value(v) for v in value)
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, float):
        value = f"{value:g}"
    return str(value).replace(".", "p").replace("-", "m").replace("+", "")


def create_run_name(fragments: Sequence[tuple[str, Any]] | dict[str, Any], timestamp: bool | str = True) -> str:
    if isinstance(fragments, dict):
        fragments = list(fragments.items())
    parts = [f"{prefix}{encode_value(value)}" for prefix, value in fragments if value is not None]
    if timestamp:
        parts.append(timestamp if isinstance(timestamp, str) else dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    return "__".join(parts)


def save_checkpoint(path: str, checkpoint: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(checkpoint, path)


def load_model[M: torch.nn.Module](
    path: str,
    model_cls: type[M],
    device: torch.device | str = "cpu",
) -> tuple[M, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    with torch.device(device):
        model = model_cls(**checkpoint["model_kwargs"])
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


@contextlib.contextmanager
def stop_on_interrupt(
    prompt: str = "interrupted, enter 's' to stop and save, anything else to abort: ",
) -> Iterator[None]:
    """
    Suppresses a KeyboardInterrupt in the context when the following input is "s", and re-raises it otherwise.
    """
    try:
        yield
    except KeyboardInterrupt:
        try:
            answer = input(f"\n{prompt}")
        except (EOFError, KeyboardInterrupt):
            answer = ""
        if answer.strip().lower() != "s":
            raise


class ValidModel(Protocol):
    """
    Protocol for models that can be validated with `validate`.
    """

    n_out: int

    def __call__(self, images: torch.Tensor) -> torch.Tensor: ...

    def eval(self) -> Self: ...


def validate(
    model: ValidModel,
    sampler: MultiSampler,
    loss_fn: torch.nn.Module,
    batch_size: int,
    device: torch.device,
    on_batch: Callable[[], None] | None = None,
) -> tuple[float, list[float], list[float]]:
    """
    Loss and per-class accuracies on all patches of *sampler*, weighted to match the training batch composition, and
    the unweighted accuracy per child sampler (hospital).
    """
    n_classes = model.n_out
    loss_sum = 0.0
    correct = [0.0] * n_classes
    total = [0.0] * n_classes
    child_correct = [0] * len(sampler.samplers)
    child_total = [0] * len(sampler.samplers)
    model.eval()
    with torch.no_grad():
        sampler.reset()
        for sampler_indices, (batch_images, batch_labels) in sampler.iter_flat(batch_size):
            images = batch_images.to(device)
            labels = batch_labels.to(device)

            logits = model(images)

            # patches weighted per leaf (hospital), the weights of all patches sum to one
            weight = leaf_weight(sampler, *sampler_indices)
            loss_sum += loss_fn(logits, labels).sum().item() * weight

            pred = logits.argmax(dim=1)
            for label in range(n_classes):
                mask = labels == label
                correct[label] += (pred[mask] == label).sum().item() * weight
                total[label] += mask.sum().item() * weight

            child_correct[sampler_indices[0]] += int((pred == labels).sum())
            child_total[sampler_indices[0]] += len(labels)

            if on_batch is not None:
                on_batch()

    class_accs = [(c / t if t != 0 else 0.0) for c, t in zip(correct, total)]
    child_accs = [(c / t if t != 0 else 0.0) for c, t in zip(child_correct, child_total)]
    return loss_sum, class_accs, child_accs


def train(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    loss_fn: torch.nn.Module,
    train_sampler: MultiSampler,
    valid_sampler: MultiSampler,
    class_names: Sequence[str],
    device: torch.device,
    generators: dict[str, torch.Generator],
    batch_size: int,
    valid_batch_size: int,
    max_grad_norm: float,
    log_every: int,
    validate_every: int,
    stopping_patience: int,
    min_delta: float = 0.0,
    max_steps: int = -1,
    writer: SummaryWriter | None = None,
    profile: bool = False,
    handle_interrupt: bool = True,
) -> DotDict[str, Any]:
    """
    Trains *model*, validating every *validate_every* steps, and returns the best state (lowest valid loss after the
    scheduler warmup). Once the scheduler ended, training stops after *stopping_patience* validations without an
    improvement betterthan *min_delta*, or at *max_steps*.
    """
    best: DotDict[str, Any] = DotDict(
        loss=float("inf"),
        step=-1,
        model=None,
        optimizer=None,
        scheduler=None,
        generators=None,
    )

    # number of validation batches, as validated per leaf sampler
    n_valid_batches = valid_sampler.n_batches_flat(valid_batch_size)

    # reference loss and step of the last significant improvement
    ref_loss = float("inf")
    ref_step = -1

    step = 0
    min_scale_step = -1
    interrupt_ctx = stop_on_interrupt() if handle_interrupt else contextlib.nullcontext()
    profiler_ctx = (
        profiling(
            device=device,
            trace_path=None if writer is None else os.path.join(writer.log_dir, "profile_trace.json"),
            summary=writer is not None,
            schedule=torch.profiler.schedule(wait=2, warmup=2, active=5, repeat=1),
        )
        if profile
        else contextlib.nullcontext(None)
    )
    with (
        interrupt_ctx,
        profiler_ctx as profiler,
        TrainingLogger(writer, class_names, validate_every, batch_size) as logger,
    ):
        train_sampler.reset()
        for batch_images, batch_labels in train_sampler.iter(batch_size):
            # move data to compute device
            images = batch_images.to(device)
            labels = batch_labels.to(device)

            # train step
            model.train()
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, labels).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            step += 1
            logger.advance()
            if profiler is not None:
                profiler.step()
            lr = optimizer.param_groups[0]["lr"]

            # logging
            if step % log_every == 0:
                accs = compute_class_accs(logits.detach().cpu().numpy(), labels.cpu().numpy(), len(class_names))
                logger.log_train(step, loss.item(), accs, lr)

            # validation
            if step % validate_every == 0:
                with logger.validation(n_valid_batches, valid_batch_size) as on_batch:
                    valid_loss, valid_accs, _ = validate(
                        cast(ValidModel, model),
                        valid_sampler,
                        loss_fn,
                        valid_batch_size,
                        device,
                        on_batch,
                    )
                scheduler.observe(valid_loss)
                if min_scale_step < 0 and scheduler.ended:
                    min_scale_step = step

                # track the best state after warmup (any improvement), and decide about early stopping only at the min
                # lr scale (significant improvements only)
                is_best = False
                stop = False
                if not scheduler.in_warmup:
                    if valid_loss < best.loss:
                        is_best = True
                        best = DotDict(
                            loss=valid_loss,
                            step=step,
                            model=copy.deepcopy(model.state_dict()),
                            optimizer=copy.deepcopy(optimizer.state_dict()),
                            scheduler=copy.deepcopy(scheduler.state_dict()),
                            generators={name: gen.get_state() for name, gen in generators.items()},
                        )
                    if valid_loss < ref_loss - min_delta:
                        ref_loss = valid_loss
                        ref_step = step
                    elif min_scale_step >= 0:
                        stop = step - max(ref_step, min_scale_step) >= stopping_patience * validate_every

                logger.log_validation(step, valid_loss, valid_accs, lr, is_best)
                if stop:
                    logger.message(f"no significant improvement since step [bold]{ref_step}[/], stop training")
                    break

            # check for max steps
            if max_steps > 0 and step >= max_steps:
                logger.message(f"reached max steps [bold]{max_steps}[/], stop training")
                break

    return best


def train_steps(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: torch.nn.Module,
    sampler: Sampler,
    device: torch.device,
    n_steps: int,
    batch_size: int,
    max_grad_norm: float,
    extra_loss: Callable[[], torch.Tensor] | None = None,
    on_backward: Callable[[], None] | None = None,
) -> float:
    """
    Atomic train and update steps of a  *model* for *n_steps* of the repeating *sampler*, without validation.
    """
    if not sampler.repeat:
        msg = "train_steps requires a repeating sampler"
        raise ValueError(msg)

    model.train()
    # accumulate on the device to avoid a synchronization per step
    loss_sum = torch.zeros((), device=device)
    for _, (batch_images, batch_labels) in zip(range(n_steps), sampler.iter(batch_size)):
        images = batch_images.to(device)
        labels = batch_labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels).mean()
        loss_sum += loss.detach()
        # additional term, e.g. the proximal term of fedprox
        if extra_loss is not None:
            loss = loss + extra_loss()
        loss.backward()
        # gradient modifications, e.g. the control variate correction of scaffold
        if on_backward is not None:
            on_backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

    return loss_sum.item() / n_steps


@contextlib.contextmanager
def profiling(
    *,
    device: torch.device | str = "cpu",
    summary: bool = True,
    trace_path: str | None = None,
    record_shapes: bool = True,
    profile_memory: bool = True,
    with_stack: bool = True,
    **kwargs: Any,
) -> Iterator[torch.profiler.profile]:
    """
    Profiles cpu and the gpu of *device* (cuda or mps), printing a summary and exporting a chrome trace to *trace_path*.

    Inspect with (e.g.) https://ui.perfetto.dev.
    """
    if not summary and not trace_path:
        raise ValueError("either summary or trace_path must be specified for profiling")

    device_type = torch.device(device).type
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device_type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    elif device_type not in {"cpu", "mps"}:
        raise ValueError(f"unsupported device '{device}' for profiling")

    def on_trace_ready(prof: torch.profiler.profile) -> None:
        if summary:
            sort_by = "self_cuda_time_total" if device_type == "cuda" else "self_cpu_time_total"
            group_by_stack_n = 5 if with_stack else 0
            print(prof.key_averages(group_by_stack_n=group_by_stack_n).table(sort_by=sort_by, row_limit=20))
        if trace_path:
            path = os.path.abspath(os.path.expandvars(os.path.expanduser(trace_path)))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            prof.export_chrome_trace(path)

    # with a schedule, the trace is reported as soon as the active steps are recorded, otherwise when exiting
    with (
        torch.profiler.profile(
            activities=activities,
            record_shapes=record_shapes,
            profile_memory=profile_memory,
            with_stack=with_stack,
            on_trace_ready=on_trace_ready,
            **kwargs,
        ) as prof,
        torch.mps.profiler.profile(wait_until_completed=True) if device_type == "mps" else contextlib.nullcontext(),
    ):
        yield prof


class TrainingLogger:
    """
    Progress bars and tensorboard logging (skipped without *writer*) of a training.
    """

    def __init__(
        self,
        writer: SummaryWriter | None,
        class_names: Sequence[str],
        validate_every: int,
        batch_size: int,
    ) -> None:
        self.writer = writer
        self.class_names = list(class_names)
        self.console = Console()
        self.progress = Progress(
            TextColumn("[bold]{task.description:<5}"),
            BarColumn(),
            MofNCompleteColumn(),
            TextColumn("(@{task.fields[batch_size]})"),
            TimeElapsedColumn(),
            TextColumn("{task.fields[info]}"),
            console=self.console,
            transient=True,
        )
        self.train_task = self.progress.add_task("train", total=validate_every, batch_size=batch_size, info="")
        # train losses logged since the last validation
        self.recent_losses: list[float] = []
        # start times of the training and of the current interval between validations
        self.start = time.perf_counter()
        self.interval_start = self.start

    def __enter__(self) -> TrainingLogger:
        self.start = time.perf_counter()
        self.interval_start = self.start
        self.progress.start()

        # pause the live display during breakpoint() calls
        orig_hook = sys.breakpointhook
        self._orig_breakpointhook = orig_hook

        def breakpointhook(*args: Any, **kwargs: Any) -> None:
            # call the original hook from a frame with the namespace of the caller of breakpoint()
            frame = sys._getframe(1)
            ns = {**frame.f_locals, "__flb_hook": orig_hook, "__flb_args": args, "__flb_kwargs": kwargs}
            self.progress.stop()
            try:
                exec("__flb_hook(*__flb_args, **__flb_kwargs)", frame.f_globals, ns)
            finally:
                self.progress.start()

        sys.breakpointhook = breakpointhook

        return self

    def __exit__(self, *args: Any) -> None:
        sys.breakpointhook = self._orig_breakpointhook
        self.progress.stop()

    def advance(self) -> None:
        self.progress.advance(self.train_task)

    def log_train(self, step: int, loss: float, accs: list[float], lr: float) -> None:
        self.recent_losses.append(loss)
        self.progress.update(self.train_task, info=f"step {step} · loss {loss:.4f} · lr {lr:.1e}")
        if self.writer is not None:
            self.writer.add_scalar("train/loss", loss, step)
            self.writer.add_scalar("train/lr", lr, step)
            for name, acc in zip(self.class_names, accs):
                self.writer.add_scalar(f"train/acc_{name}", acc, step)

    @contextlib.contextmanager
    def validation(self, n_batches: int, batch_size: int) -> Iterator[Callable[[], None]]:
        """
        Validation bar over *n_batches* while active, yielding a callback to advance it.
        """
        task = self.progress.add_task("valid", total=n_batches, batch_size=batch_size, info="")
        try:
            yield lambda: self.progress.advance(task)
        finally:
            self.progress.remove_task(task)

    def log_validation(self, step: int, loss: float, accs: list[float], lr: float, is_best: bool) -> None:
        # tensorboard
        if self.writer is not None:
            self.writer.add_scalar("valid/loss", loss, step)
            for name, acc in zip(self.class_names, accs):
                self.writer.add_scalar(f"valid/acc_{name}", acc, step)

        # summary line, with the mean of the train losses logged since the last validation
        train_loss = sum(self.recent_losses) / len(self.recent_losses) if self.recent_losses else float("nan")
        self.recent_losses.clear()
        # relative gap of valid w.r.t. train loss, positive when overtraining
        gap = 100 * (loss - train_loss) / train_loss if train_loss else float("nan")
        gap_styles = [
            (2.5, "green"),
            (5, "bold green"),
            (7.5, "yellow"),
            (10, "bold yellow"),
            (15, "red"),
            (20, "bold red"),
        ]
        gap_color = next((s for t, s in gap_styles if abs(gap) <= t), "bright_red")
        now = time.perf_counter()
        total = now - self.start
        delta = now - self.interval_start
        self.interval_start = now
        hours, rest = divmod(int(total), 3600)
        total_str = (f"{hours:02d}:" if hours else "") + "{:02d}:{:02d}".format(*divmod(rest, 60))
        parts = [
            f"[dim]step[/] [bold]{step:>6}[/]",
            f"train [bold cyan]{train_loss:.4f}[/]",
            f"valid [bold {'green' if is_best else 'cyan'}]{loss:.4f}[/]",
            f"[dim]Δ[/] [{gap_color}]{gap:+5.1f}%[/]",
            "[dim]acc[/] " + " ".join(f"{name} [magenta]{acc:.3f}[/]" for name, acc in zip(self.class_names, accs)),
            f"[dim]lr[/] [bold cyan]{lr:.1e}[/]",
            f"[dim]time[/] {total_str} (+{delta:.1f}s)",
        ]
        if is_best:
            parts.append("[bold green]best[/]")
        self.console.print("  ".join(parts), highlight=False)

        # restart the bar towards the next validation
        self.progress.reset(self.train_task)

    def message(self, text: str) -> None:
        self.console.print(text, highlight=False)
