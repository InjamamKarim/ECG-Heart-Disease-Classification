"""1D ResNet-18 architecture adapted for 12-lead ECG multi-label classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock1D(nn.Module):
    """Standard 1D residual block with two convolutions and a skip connection."""

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        kernel_size: int = 7,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        self.downsample: nn.Module | None = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class ResNet1D(nn.Module):
    """1D ResNet for multi-label 12-lead ECG classification.

    Expects input of shape (batch_size, in_channels=12, num_samples=1000).
    Outputs raw logits of shape (batch_size, num_classes=5).
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_filters: int = 64,
        kernel_size: int = 7,
        layers: tuple[int, int, int, int] = (2, 2, 2, 2),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_planes = base_filters

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                base_filters,
                kernel_size=15,
                stride=2,
                padding=7,
                bias=False,
            ),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(base_filters, layers[0], stride=1, kernel_size=kernel_size, dropout=dropout)
        self.layer2 = self._make_layer(base_filters * 2, layers[1], stride=2, kernel_size=kernel_size, dropout=dropout)
        self.layer3 = self._make_layer(base_filters * 4, layers[2], stride=2, kernel_size=kernel_size, dropout=dropout)
        self.layer4 = self._make_layer(base_filters * 8, layers[3], stride=2, kernel_size=kernel_size, dropout=dropout)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(base_filters * 8, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        out_channels: int,
        num_blocks: int,
        stride: int,
        kernel_size: int,
        dropout: float,
    ) -> nn.Sequential:
        blocks = [
            BasicBlock1D(
                self.in_planes,
                out_channels,
                stride=stride,
                kernel_size=kernel_size,
                dropout=dropout,
            )
        ]
        self.in_planes = out_channels
        for _ in range(1, num_blocks):
            blocks.append(
                BasicBlock1D(
                    self.in_planes,
                    out_channels,
                    stride=1,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
            )
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).squeeze(-1)
        x = self.head_dropout(x)
        return self.fc(x)


def build_resnet1d18(
    in_channels: int = 12,
    num_classes: int = 5,
    base_filters: int = 64,
    kernel_size: int = 7,
    dropout: float = 0.2,
) -> ResNet1D:
    """Construct a 1D ResNet-18 model."""
    return ResNet1D(
        in_channels=in_channels,
        num_classes=num_classes,
        base_filters=base_filters,
        kernel_size=kernel_size,
        layers=(2, 2, 2, 2),
        dropout=dropout,
    )
