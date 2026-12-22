"""
Config.
Defines nucleotide encoding conventions, CNN architecture
specifications, and training hyperparameters for EMERGe models.
"""

from typing import Any

from pathlib import Path
from dataclasses import dataclass, asdict


nt_map = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}


@dataclass
class ModelSpec:
    """
    Specifies the CNN architecture and initial concentration
    parameterization.
    """
    preset_id: str
    likelihood: str = "betabinom"
    conv_layers: tuple[tuple[int, int], ...] = ((32, 4), (128, 4))
    hidden_size: int = 32
    phi_init: float | None = 1.0 # population concentration parameter
    # dispersion = 1 / (1+phi)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EMERGeModelHyperparams:
    """
    Defines model architecture (via ModelSpec), frequency-tempered loss
    weighting, optimization settings, and early-stopping criteria.
    """
    seed: int
    alpha: float # governs weighting, weight \propto stratum_count**(-alpha)

    # Model
    model_spec: ModelSpec

    # Training
    max_epochs: int = 10000
    patience: int = 25
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    train_batch_size: int = 1024
    val_batch_size: int = 4096

    # Debug
    max_batches: int | None = None
