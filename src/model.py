"""
Model blocks.
Defines the EMERGe CNN architecture and its constituent model blocks.
"""

import math
from typing import Any
from dataclasses import dataclass, asdict
from collections.abc import Sequence

import torch

from .config import nt_map, ModelSpec


class OneHotFeats(torch.nn.Module):
    """
    Converts integer-encoded nucleotide sequences into one-hot representations.
    Transforms inputs of shape (batch_size, sequence_length) into tensors of
    shape (batch_size, num_classes, sequence_length) for convolution.
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        sequences: torch.Tensor,
        *,
        num_classes: int = 4
    ) -> torch.Tensor:
        return (
            torch.nn.functional.one_hot(sequences, num_classes=num_classes)
              .float()
              .permute(0, 2, 1)
        )


class ConvStack(torch.nn.Module):
    """
    Constructs a variable-depth stack of one-dimensional convolutional layers
    with ReLU activations. Flattens the resulting feature maps into vectors
    for downstream fully connected layers. Each layer is specified by an
    (out_channels, kernel_size) tuple.
    """
    def __init__(
        self,
        in_channels: int,
        layers: Sequence[tuple[int, int]]
    ):
        super().__init__()
        if not layers:
            raise ValueError("ConvStack needs at least one layer")
        if in_channels < 1:
            raise ValueError("in_channels needs to be > 0")

        convolutions = []
        current_channels = in_channels
        for out_channels, kernel_size in layers:
            if out_channels < 1:
                raise ValueError("out_channels must be positive")
            if kernel_size < 1:
                raise ValueError("kernel_size must be positive")

            convolutions.append(torch.nn.Conv1d(
                in_channels=current_channels,
                out_channels=out_channels,
                kernel_size=kernel_size
            ))
            current_channels = out_channels

        self.convolutions = torch.nn.ModuleList(convolutions)
        self.activations = torch.nn.ModuleList(
            torch.nn.ReLU()
            for _ in self.convolutions
        )
        self.out_channels = current_channels

    def output_length(self, input_length: int) -> int:
        """Computes the sequence length after all convolutional layers."""
        length = input_length
        for conv in self.convolutions:
            kernel_size = conv.kernel_size[0]
            stride = conv.stride[0]
            padding = conv.padding[0]
            dilation = conv.dilation[0]

            length = (
                length
                + 2 * padding
                - dilation * (kernel_size - 1)
                - 1
            ) // stride + 1

        if length < 1:
            raise ValueError(
                f"Convolution stack reduces {input_length} below 1"
            )
        return length

    def output_size(self, input_length: int) -> int:
        """Computes the dim of the flattened convolutional features."""
        return self.out_channels * self.output_length(input_length)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Applies successive convolutions and ReLU activations, then flattens."""
        outputs = inputs

        for convolution, activation in zip(
            self.convolutions,
            self.activations
        ):
            outputs = activation(convolution(outputs))

        return outputs.flatten(start_dim=1)


class OneHead(torch.nn.Module):
    """
    Maps flattened convolutional features to a predicted mean editing fraction
    (mu) through a fully connected hidden layer with ReLU activation and a
    scalar sigmoid output.
    """
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        zero_inflated: bool = False
    ):
        super().__init__()
        self.config = {
            "input_size": input_size,
            "hidden_size": hidden_size
        }
        self.hidden = torch.nn.Sequential(
            torch.nn.Linear(input_size, hidden_size),
            torch.nn.ReLU()
        )
        self.mu_head = torch.nn.Linear(hidden_size, 1)
        self.pi_head = (
            torch.nn.Sequential(
                torch.nn.Linear(hidden_size, 1),
                torch.nn.Sigmoid()
            )
            if zero_inflated else None
        )
        self.activation = torch.nn.Sigmoid()

    def forward(self, filters: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predicts the mean editing fraction from convolutional features."""
        hidden = self.hidden(filters)
        mu = self.activation(self.mu_head(hidden)).squeeze(-1)

        if self.pi_head is None:
            return {"mu": mu}

        pi = self.pi_head(hidden).squeeze(-1)

        return {
            "mu": (1 - pi) * mu,
            "component_mu": mu,
            "pi": pi
        }


LOG_PHI_MAX = math.log(1e4)


class EMERGeConvModel(torch.nn.Module):
    """
    Composes a nucleotide encoder, convolutional feature extractor, and
    prediction head with a globally learned beta-binomial concentration
    parameter.
    Modular construction accommodates alternative architectures,
    including those explored during the archived architecture search.
    """
    def __init__(
        self,
        encoder_block: torch.nn.Module,
        conv_block: torch.nn.Module,
        heads_block: torch.nn.Module,
        phi_init: float | None = 1.0
    ) -> None:
        super().__init__()

        self.encoder_block = encoder_block
        self.conv_block = conv_block
        self.heads_block = heads_block
        self.log_phi = (
            torch.nn.Parameter(
                torch.tensor(math.log(phi_init), dtype=torch.float32)
            )
            if phi_init is not None else None
        )

    def forward(self, sequences: torch.Tensor) -> dict[str, torch.Tensor]: # phi
        """
        Predicts sequence-dependent mean editing fractions (mu) and returns
        the shared concentration parameter (phi), constrained to be positive
        via exp(log_phi).
        """
        encoder_out = self.encoder_block(sequences)
        convs_out = self.conv_block(encoder_out)
        out = self.heads_block(convs_out)
        if self.log_phi is not None:
            out["phi"] = self.log_phi.clamp(max=LOG_PHI_MAX).exp()
        return out


def configure_model(
    f1: int = 32,  # filters in 1st convolutional layer
    k1: int = 4,   # kernel width of 1st convolutional layer
    f2: int = 128, # filters in 2nd convolutional layer
    k2: int = 4,   # kernel width of 2nd convolutional layer
    h: int = 32,   # hidden dense layer width
    phi_init: float = 1.0
) -> ModelSpec:
    """Configures a ModelSpec instance with architecture hyperparameters."""
    return ModelSpec(
        preset_id = f"model_f1-{f1}_k1-{k1}_f2-{f2}_k2-{k2}_onehead-{h}",
        conv_layers = ((f1, k1), (f2, k2)),
        hidden_size = h,
        phi_init = phi_init
    )

def build_model(spec: ModelSpec, sequence_length: int) -> EMERGeConvModel:
    """
    Constructs an EMERGeConvModel from the supplied architecture
    specification and input sequence length. The default architecture
    reflects the configuration selected during architecture search.
    """
    conv = ConvStack(
        in_channels=max(nt_map.values())+1,
        layers=spec.conv_layers
    )
    return EMERGeConvModel(
        encoder_block=OneHotFeats(),
        conv_block=conv,
        heads_block=OneHead(
            input_size=conv.output_size(sequence_length),
            hidden_size=spec.hidden_size,
            zero_inflated=(spec.likelihood == "zibb")
        ),
        phi_init=spec.phi_init
    )
