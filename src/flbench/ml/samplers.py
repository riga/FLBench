"""
Batched samplers of Camelyon17 patches.

With inspirations from https://github.com/riga/ete.

The MultiSampler is meant only for centralized training scenarios when datasets across multiple hospitals, handled by
SingleSampler's, are combined with configurable relative frequency weights (purely for local optimization).
"""

from __future__ import annotations

__all__ = [
    "MultiSampler",
    "Sampler",
    "SingleSampler",
    "build_sampler",
    "leaf_weight",
    "print_sampler_tree",
]

import enum
import functools
import math

import numpy as np
import torch
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from flbench._types import Any, Iterator, Mapping, Protocol, Sequence, runtime_checkable
from flbench.data import CamelyonData


class SamplerExhausted(Exception):
    """
    Raised when a sampler cannot provide more samples.
    """


@runtime_checkable
class Sampler(Protocol):
    """
    Interface of samplers yielding batches of images and labels (on the cpu).
    """

    repeat: bool
    generator: torch.Generator

    def __len__(self) -> int: ...

    @property
    def fresh(self) -> bool: ...

    @property
    def exhausted(self) -> bool: ...

    def reset(self) -> None: ...

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]: ...

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]: ...

    def n_batches(self, batch_size: int) -> int: ...


class SingleSampler(Sampler):
    """
    Sampler over the patches at *indices* of *data*, without replacement per epoch. With *repeat*, batches at the end of
    an epoch are filled from the next one.
    """

    def __init__(
        self,
        data: CamelyonData,
        indices: np.ndarray,
        *,
        shuffle: bool = True,
        repeat: bool = True,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        if len(indices) == 0:
            raise ValueError("indices must not be empty")
        if generator is not None and generator.device.type != "cpu":
            raise ValueError(f"generator must be on the cpu, got {generator.device}")

        # set attributes
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.shuffle = bool(shuffle)
        self.repeat = bool(repeat)
        if generator is None:
            self.generator = torch.Generator()
            self.generator.seed()
        else:
            self.generator = generator

        # state attributes
        self._pos = 0
        self._perm = self._new_perm()

    def __len__(self) -> int:
        return len(self.indices)

    @property
    def fresh(self) -> bool:
        return self._pos == 0

    @property
    def exhausted(self) -> bool:
        return self._pos == len(self)

    def _new_perm(self) -> np.ndarray:
        if not self.shuffle:
            return np.arange(len(self))
        return torch.randperm(len(self), generator=self.generator).numpy()

    def reset(self) -> None:
        self._pos = 0
        self._perm = self._new_perm()

    def sample_indices(self, batch_size: int) -> np.ndarray:
        """
        Returns the next *batch_size* positions in *indices*, starting new epochs as needed.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        chunks = []
        n_missing = batch_size
        while n_missing > 0:
            # when the end is reached, start a new epoch with a new permutation
            if self.exhausted:
                if not self.repeat:
                    break
                self._perm = self._new_perm()
                self._pos = 0
            n = min(n_missing, len(self) - self._pos)
            chunks.append(self._perm[self._pos:self._pos + n])
            self._pos += n
            n_missing -= n

        if not chunks:
            raise SamplerExhausted("no samples collected")

        return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns the next batch of uint8 images (batch, height, width, channels) and int64 labels.
        """
        # sorted rows for sequential reads, the order within a batch does not matter
        rows = np.sort(self.indices[self.sample_indices(batch_size)])
        images = torch.from_numpy(np.ascontiguousarray(self.data.images[rows]))
        labels = torch.from_numpy(self.data.labels[rows])
        return images, labels

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if not self.repeat and not self.fresh:
            raise ValueError("iterating without repeat requires reset() before iterating")

        while True:
            try:
                batch = self.sample(batch_size)
            except SamplerExhausted:
                break

            yield batch

            # when not repeating, stop once all patches were drawn
            if not self.repeat and self.exhausted:
                break

    def n_batches(self, batch_size: int) -> int:
        """
        Number of batches `iter` yields, only defined without repeat.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return math.ceil(len(self) / batch_size)


class Allocation(enum.StrEnum):
    EXACT = enum.auto()
    MULTINOMIAL = enum.auto()


@functools.cache
def compute_batch_sizes_exact(normalized_weights: tuple[float, ...], batch_size: int) -> list[int]:
    batch_sizes = [math.floor(w * batch_size) for w in normalized_weights]
    # in case of uneven splitting, add the remainder to the first split
    batch_sizes[0] += batch_size - sum(batch_sizes)
    return batch_sizes


def compute_batch_sizes_multinomial(
    normalized_weights: tuple[float, ...],
    batch_size: int,
    generator: torch.Generator | None = None,
) -> list[int]:
    probs = torch.tensor(normalized_weights)
    idx = torch.multinomial(probs, batch_size, replacement=True, generator=generator)
    return torch.bincount(idx, minlength=len(normalized_weights)).tolist()


class MultiSampler(Sampler):
    """
    Combines weighted samplers. With *repeat*, batches mix all samplers by weight (see `Allocation`), otherwise samplers
    are drained in order.
    """

    def __init__(
        self,
        *weight_and_samplers: tuple[float, Sampler],
        repeat: bool = True,
        generator: torch.Generator | None = None,
        allocation: Allocation | str = Allocation.EXACT,
    ) -> None:
        super().__init__()

        if not weight_and_samplers:
            raise ValueError("at least one (weight, sampler) pair must be provided")

        # set attributes
        self.repeat = bool(repeat)
        self.allocation = Allocation(allocation)
        if generator is None:
            self.generator = torch.Generator()
            self.generator.seed()
        else:
            self.generator = generator

        # fill samplers and weights
        self.samplers: list[Sampler] = []
        self.weights: list[float] = []
        for i, obj in enumerate(weight_and_samplers):
            if not isinstance(obj, (list, tuple)) or len(obj) != 2:
                raise ValueError("each argument must be a tuple of (weight, sampler)")
            weight, sampler = obj
            if weight <= 0:
                raise ValueError(f"weight must be positive, got {weight}")
            if not isinstance(sampler, Sampler):
                raise ValueError(f"second element must be a Sampler, got '{sampler}' for sampler {i}")
            if sampler.repeat != self.repeat:
                raise ValueError(f"repeat flag of sampler {i} ({sampler.repeat}) does not match ({self.repeat})")
            self.weights.append(float(weight))
            self.samplers.append(sampler)

        # normalized weights
        total_weight = sum(self.weights)
        self._normalized_weights = tuple(w / total_weight for w in self.weights)

    def __len__(self) -> int:
        return sum(map(len, self.samplers))

    @property
    def fresh(self) -> bool:
        return all(sampler.fresh for sampler in self.samplers)

    @property
    def exhausted(self) -> bool:
        return all(sampler.exhausted for sampler in self.samplers)

    @property
    def normalized_weights(self) -> tuple[float, ...]:
        return self._normalized_weights

    def _compute_batch_sizes(self, batch_size: int) -> list[int]:
        if self.allocation == Allocation.EXACT:
            return compute_batch_sizes_exact(self._normalized_weights, batch_size)
        if self.allocation == Allocation.MULTINOMIAL:
            return compute_batch_sizes_multinomial(self._normalized_weights, batch_size, generator=self.generator)
        raise ValueError(f"unsupported allocation strategy '{self.allocation}'")

    def reset(self) -> None:
        for sampler in self.samplers:
            sampler.reset()

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        images: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        n_collected = lambda: sum(len(t) for t in labels)

        if self.repeat:
            # draw from each sampler with partial batch sizes
            for sampler, b_size in zip(self.samplers, self._compute_batch_sizes(batch_size)):
                # zero sizes can occur in multinomial mode
                if b_size < 1:
                    continue
                sampled_images, sampled_labels = sampler.sample(b_size)
                images.append(sampled_images)
                labels.append(sampled_labels)
        else:
            # drain samplers in order
            for sampler in self.samplers:
                if sampler.exhausted:
                    continue
                sampled_images, sampled_labels = sampler.sample(batch_size - n_collected())
                images.append(sampled_images)
                labels.append(sampled_labels)
                if n_collected() >= batch_size:
                    break

        if n_collected() == 0:
            raise SamplerExhausted("no samples collected")

        return torch.cat(images), torch.cat(labels)

    def iter(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        if not self.repeat and not self.fresh:
            raise ValueError("iterating without repeat requires reset() before iterating")

        while True:
            try:
                batch = self.sample(batch_size)
            except SamplerExhausted:
                break

            yield batch

    def n_batches(self, batch_size: int) -> int:
        """
        Number of batches `iter` yields (no repeat only); only the last one is partial.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return math.ceil(len(self) / batch_size)

    def iter_flat(self, batch_size: int) -> Iterator[tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]]]:
        """
        Yields batches of one leaf sampler at a time (no repeat only), together with the indices leading to the leaf.
        """
        if self.repeat:
            raise ValueError("iter_flat does not support repeat mode")
        if not self.fresh:
            raise ValueError("iter_flat requires reset() before iterating")

        for i, sampler in enumerate(self.samplers):
            if isinstance(sampler, MultiSampler):
                for indices, batch in sampler.iter_flat(batch_size):
                    yield (i, *indices), batch
            else:
                for batch in sampler.iter(batch_size):
                    yield (i,), batch

    def n_batches_flat(self, batch_size: int) -> int:
        """
        Number of batches `iter_flat` yields (no repeat only), with one partial batch per leaf.
        """
        if self.repeat:
            raise ValueError("the number of batches is undefined in repeat mode")
        return sum(
            sampler.n_batches_flat(batch_size) if isinstance(sampler, MultiSampler) else sampler.n_batches(batch_size)
            for sampler in self.samplers
        )


def leaf_weight(sampler: MultiSampler, *indices: int) -> float:
    """
    Per-patch weight of the leaf reached via *indices*, such that weighted sums match the batch composition.
    """
    weight = 1.0
    current: Sampler = sampler
    for i in indices:
        if not isinstance(current, MultiSampler):
            raise ValueError(f"indices {indices} go deeper than the sampler tree")
        weight *= current.normalized_weights[i]
        current = current.samplers[i]
    return weight / len(current) if len(current) else 0.0


def build_sampler(
    data: CamelyonData,
    *,
    weighting: str = "size",
    shuffle: bool = True,
    repeat: bool = True,
    generator: torch.Generator | None = None,
) -> MultiSampler:
    """
    Sampler with one leaf per hospital of *data*, weighted by their number of patches ("size") or equally ("equal").
    """
    if weighting not in {"size", "equal"}:
        raise ValueError(f"unknown weighting '{weighting}', expected 'size' or 'equal'")

    return MultiSampler(
        *(
            (
                h.n_patches if weighting == "size" else 1.0,
                SingleSampler(data, h.indices, shuffle=shuffle, repeat=repeat, generator=generator),
            )
            for h in data.hospitals
            if h.n_patches > 0
        ),
        repeat=repeat,
        generator=generator,
    )


def print_sampler_tree(
    sampler: Sampler,
    names: Mapping[str, Any] | Sequence[str] | None = None,
    name: str | None = None,
    bar_width: int = 16,
    batch_size: int | None = None,
) -> None:
    """
    Prints the tree of *sampler* with allocations, patches, weights and batch shares of leaves.
    """
    # colors of labels and batch share bars of child samplers per depth, starting at depth 1
    label_colors = ("yellow", "cyan")
    bar_colors = ("yellow", "cyan")
    label_color = lambda depth: label_colors[min(depth, len(label_colors)) - 1]
    bar_color = lambda depth: bar_colors[min(depth, len(bar_colors)) - 1]

    def bar(frac: float, color: str) -> str:
        # bar with a resolution of one eighth of a character
        full, rest = divmod(round(frac * bar_width * 8), 8)
        filled = "█" * full + ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")[rest]
        return f"[{color}]{filled}[/][dim]{'·' * (bar_width - len(filled))}[/]"

    def leaf_shares(s: Sampler, share: float) -> list[float]:
        if not isinstance(s, MultiSampler):
            return [share]
        return [x for c, w in zip(s.samplers, s.normalized_weights) for x in leaf_shares(c, share * w)]

    def allocation(s: Sampler) -> str:
        return str(s.allocation) if isinstance(s, MultiSampler) else ""

    def label(s: Sampler, text: str | None, prefix: str, color: str) -> str:
        text_str = f"[{color}]{escape(text)}[/] " if text else ""
        return f"[dim]{prefix}[/]{text_str}[dim]{type(s).__name__}[/]"

    # share at full bar width, absolute when a share exceeds 80%, otherwise such that the largest spans 80%
    max_share = max(leaf_shares(sampler, 1.0))
    full_share = 1.0 if max_share > 0.8 or max_share == 0 else max_share / 0.8

    table = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False, show_edge=False)
    table.add_column("Layout", no_wrap=True)
    table.add_column("Allocation", no_wrap=True)
    table.add_column("Patches", justify="right", no_wrap=True)
    table.add_column("Weight", no_wrap=True)
    table.add_column("Batch composition", no_wrap=True)
    if batch_size:
        table.add_column("Batches / epoch", justify="right", no_wrap=True)

    def add_children(
        parent: MultiSampler,
        names: Mapping[str, Any] | Sequence[str] | None,
        prefix: str,
        share: float,
        depth: int,
    ) -> None:
        n = len(parent.samplers)
        if names is not None and len(names) != n:
            raise ValueError(f"got {len(names)} names for {n} child samplers")
        labels = list(names) if names is not None else [None] * n
        child_names = list(names.values()) if isinstance(names, Mapping) else [None] * n
        for i, (child, text, grandchild_names) in enumerate(zip(parent.samplers, labels, child_names)):
            branch, indent = ("╰─ ", "   ") if i == n - 1 else ("├─ ", "│  ")
            weight = parent.normalized_weights[i]
            child_share = share * weight
            share_str = ""
            bpe_str = ""
            if not isinstance(child, MultiSampler):
                share_str = f"{bar(child_share / full_share, bar_color(depth))} {child_share:6.1%}"
                if batch_size:
                    bpe_str = f"{round(len(child) / (child_share * batch_size)):_}"
            row = [
                label(child, text, prefix + branch, label_color(depth)),
                allocation(child),
                f"[{label_color(depth)}]{len(child):_}[/]",
                f"[dim]{prefix + branch}[/][{label_color(depth)}]{weight:.1%}[/]",
                share_str,
            ]
            if batch_size:
                row.append(bpe_str)
            table.add_row(*row)
            if isinstance(child, MultiSampler):
                add_children(child, grandchild_names, prefix + indent, child_share, depth + 1)

    table.add_row(label(sampler, name, "", "bold"), allocation(sampler), f"[bold]{len(sampler):_}[/]", "", "")
    if isinstance(sampler, MultiSampler):
        add_children(sampler, names, "", 1.0, 1)

    Console(highlight=False).print(table)
