"""
Small CNN classifying Camelyon17 patches as tumor or normal.
"""

from __future__ import annotations

__all__ = [
    "MODEL_TYPE",
    "Model",
]

import torch

from flbench._types import Literal

# model type, used as cli subcommand, in run names and for output directories
MODEL_TYPE = "cnn"


def _conv_block(n_in: int, n_out: int, n_groups: int, stride: int = 1) -> torch.nn.Sequential:
    """
    Creates a minimal "conv2d -> norm -> relu" block with configurable normalization based on *n_groups*:
    - when positive, use group norm (respecting DP-SGD or FL aggregation) with that number of groups
    - otherwise, use batch norm
    """
    return torch.nn.Sequential(
        torch.nn.Conv2d(n_in, n_out, kernel_size=3, stride=stride, padding=1),
        torch.nn.GroupNorm(n_groups, n_out) if n_groups > 0 else torch.nn.BatchNorm2d(n_out),
        torch.nn.ReLU(),
    )


class Model(torch.nn.Module):
    """
    Simple CNN using four 3x3 convolutions (96 -> 48 -> 24 -> 12 -> 6 -> global avg) and a linear head.
    """

    def __init__(
        self,
        *,
        width: int,
        n_groups: int,
        output_dim: int,
        augment: Literal["none", "geometric"] = "none",
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()

        if width % n_groups != 0:
            raise ValueError(f"width {width} must be divisible by the number of groups {n_groups}")

        # attributes
        self.augment = augment
        self.generator = generator

        self.convs = torch.nn.Sequential(
            # strided first convolution to keep the cost per image low
            _conv_block(3, width, n_groups, stride=2),
            _conv_block(width, 2 * width, n_groups),
            torch.nn.MaxPool2d(2),
            _conv_block(2 * width, 4 * width, n_groups),
            torch.nn.MaxPool2d(2),
            _conv_block(4 * width, 8 * width, n_groups),
            torch.nn.MaxPool2d(2),
            torch.nn.AdaptiveAvgPool2d(1),
            torch.nn.Flatten(),
        )
        self.head = torch.nn.Linear(8 * width, output_dim)

        # deterministic initialization
        for module in self.modules():
            if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
                torch.nn.init.kaiming_uniform_(module.weight, a=5**0.5, generator=generator)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

    @property
    def n_out(self) -> int:
        return self.head.out_features

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # move to channel first format
        x = images.permute(0, 3, 1, 2)

        # normalize [0, 255] range to [-1, 1]
        x = x.float() / 127.5 - 1.0

        # augment during training only
        if self.training and self.augment == "geometric":
            x = self._augment_geometric(x)

        # forward pass
        return self.head(self.convs(x))

    def _augment_geometric(self, x: torch.Tensor) -> torch.Tensor:
        # randomly rotate by 90 and/or flip vertically / horizontally (combined, this covers all degrees of freedom)
        choices = torch.rand(3, len(x), 1, 1, 1, generator=self.generator, device=x.device) < 0.5
        x = torch.where(choices[0], x.transpose(-2, -1), x)
        x = torch.where(choices[1], x.flip(-2), x)
        x = torch.where(choices[2], x.flip(-1), x)
        return x
