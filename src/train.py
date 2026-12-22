"""
Training.
Coordinates EMERGe CNN training, including batchwise optimization,
early stopping, checkpointing, and parallel execution of independent
training folds.
"""

from pathlib import Path
from typing import Any
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from multiprocessing import get_context

import torch
from tqdm import tqdm

from .truth import make_loader, EMERGeDataset, Split
from .model import build_model, LOG_PHI_MAX
from .losses import calculate_betabinom_loss
from .cache import (
    save_ckpt,
    dataset_uid,
    generate_uid,
    get_splits_uid,
    save_splits
)
from .utils import set_seed, get_device
from .paths import CKPT_DIR
from .config import EMERGeModelHyperparams


def check_finite_gradients(model: torch.nn.Module) -> None:
    """Raises an exception if any computed gradients are non-finite."""
    checks = [
        torch.isfinite(param.grad).all()
        for param in model.parameters()
        if param.grad is not None
    ]
    if checks and not torch.stack(checks).all().item():
        raise FloatingPointError("Non-finite gradients detected")

def validate_one_epoch(
    model: torch.nn.Module,
    validator: torch.utils.data.DataLoader,
    verbose: bool = True,
    *,
    position: int = 0
) -> float: # epoch loss
    """
    Computes the mean unweighted negative log-likelihood over the
    early-stopping validation partition.
    Model is in eval mode.
    """
    if len(validator) == 0:
        raise ValueError("need >0 validation examples")

    model.eval()
    loss_total = 0.0
    example_total = 0.0
    device = next(model.parameters()).device

    progress = tqdm(
        validator,
        desc="Validating epoch",
        unit=" batches",
        position=position,
        disable=not verbose
    )
    with torch.no_grad():
        for batch in progress:
            batch = {
                name: tensor.to(device)
                for name, tensor in batch.items()
            }

            forward = model(batch["sequence"])
            loss = calculate_betabinom_loss(
                batch["k"],
                batch["n"],
                forward.get("pi"),
                forward.get("component_mu", forward["mu"]),
                forward.get("phi"),
                log_binom=batch["log_binom"]
            )
            if not torch.isfinite(loss).item():
                raise FloatingPointError(
                    f"Non-finite validation loss: {loss.item()}"
                )

            batch_size = batch["sequence"].shape[0]
            loss_total += loss.item() * batch_size
            example_total += batch_size
            progress.set_postfix(loss=f"{loss_total / example_total:.4f}")

    return loss_total / example_total

def train_one_epoch(
    model: torch.nn.Module,
    trainer: torch.utils.data.DataLoader,
    parameters: EMERGeModelHyperparams,
    optimizer: torch.optim.Optimizer,
    verbose: bool = True,
    *,
    position: int = 0
) -> float: # epoch loss
    """
    Performs one epoch of gradient-based optimization using beta-binomial
    negative log-likelihood, optionally weighted by editing-stratum
    frequency.
    Returns the aggregate training loss across processed batches.
    """
    if len(trainer) == 0:
        raise ValueError("trainer needs >0 examples")

    model.train()
    loss_total = 0.0
    loss_normalizer_total = 0.0
    device = next(model.parameters()).device

    progress = tqdm(
        trainer,
        desc="Training epoch",
        unit=" batches",
        position=position,
        disable=not verbose
    )

    for step, batch in enumerate(progress, start=1):
        batch = {
            name: tensor.to(device)
            for name, tensor in batch.items()
        }

        optimizer.zero_grad()
        forward = model(batch["sequence"])

        loss = calculate_betabinom_loss(
            batch["k"],
            batch["n"],
            forward.get("pi"),
            forward.get("component_mu", forward["mu"]),
            forward.get("phi"),
            sample_weight=batch.get("loss_weight"),
            log_binom=batch["log_binom"]
        )
        if not torch.isfinite(loss).item():
            raise FloatingPointError(
                f"Non-finite training loss at step {step}: {loss.item()}"
            )

        loss.backward()
        check_finite_gradients(model)
        optimizer.step()

        loss_weight = batch.get("loss_weight")
        loss_normalizer = (
            loss_weight.sum().item()
            if loss_weight is not None
            else batch["sequence"].shape[0]
        )
        loss_total += loss.item() * loss_normalizer
        loss_normalizer_total += loss_normalizer
        progress.set_postfix(
            loss=f"{loss_total / loss_normalizer_total:.4f}"
        )

        if (
            parameters.max_batches is not None
            and step >= parameters.max_batches
        ):
            break

    return loss_total / loss_normalizer_total

def train_one_fold(
    data: EMERGeDataset,
    model: torch.nn.Module,
    ckpt_path: Path,
    trainer: torch.utils.data.DataLoader,
    validator: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    parameters: EMERGeModelHyperparams,
    verbose: bool = True,
    *,
    split_uid: str,
    fold: int,
    progress: int = 0
) -> dict[str, Any]:
    """
    Fits a model on one training partition with early stopping based on
    validation loss (governed by patience parameter).
    Checkpoints model parameters whenever validation loss improves by the
    specified minimum delta.

    Restores and returns the best model state and returns the selected epoch,
    complete training history, and checkpoint path.
    """
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    lame_epochs = 0
    history = []

    for epoch in range(1, parameters.max_epochs+1):
        train_loss = train_one_epoch(
            model,
            trainer,
            parameters,
            optimizer,
            verbose=verbose,
            position=progress
        )
        val_loss = validate_one_epoch(
            model,
            validator,
            verbose=verbose,
            position=progress
        )
        phi = (
            model.log_phi.clamp(max=LOG_PHI_MAX).exp().item()
            if model.log_phi is not None else None
        )
        psi = 1 / (phi + 1) if phi is not None else None

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "concentration": phi,
            "overdispersion": psi
        })

        if val_loss < best_val_loss - parameters.min_delta:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            lame_epochs = 0
            save_ckpt(
                path=ckpt_path,
                model_state=best_state,
                parameters=parameters,
                history=history,
                split_uid=split_uid,
                fold=fold,
                sequence_length=data.sequences.shape[1],
                best_epoch=best_epoch
            )
        else:
            lame_epochs += 1

        if lame_epochs >= parameters.patience:
            break

    model.load_state_dict(best_state)
    return {
        "best_epoch": best_epoch,
        "training_history": history,
        "ckpt_path": ckpt_path
    }

def train_job(
    data: EMERGeDataset,
    split: Split,
    parameters: EMERGeModelHyperparams,
    ckpt_path: Path,
    verbose: bool,
    *,
    split_uid: str,
    fold: int
) -> dict[str, Any]:
    """
    Initializes a model, optimizer, and partition-specific DataLoaders
    for an independent training fold. Serves as a worker for train().
    """
    set_seed(parameters.seed)
    sequence_length = data.sequences.shape[1]

    device = get_device()
    model = build_model(
        parameters.model_spec, sequence_length
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=parameters.learning_rate
    )

    trainer = make_loader(
        data,
        split.train_idx,
        batch_size=parameters.train_batch_size,
        shuffle=True,
        alpha=parameters.alpha,
        seed=parameters.seed,
        device=device
    )

    validator = make_loader(
        data,
        split.val_idx,
        batch_size=parameters.val_batch_size,
        device=device
    )

    return train_one_fold(
        data=data,
        model=model,
        ckpt_path=ckpt_path,
        trainer=trainer,
        validator=validator,
        optimizer=optimizer,
        parameters=parameters,
        verbose=verbose,
        split_uid=split_uid,
        fold=fold,
        progress=fold
    )

def train(
    data: EMERGeDataset,
    splits: list[Split],
    parameters: EMERGeModelHyperparams,
    max_workers: int = 1,
    verbose: bool = True,
) -> list[dict[str, Any]]: # list(model state dicts, training histories)
    """
    Coordinates training across one or more supplied data splits,
    either sequentially or using parallel worker processes (max_workers).

    Persists split indices and assigns a deterministic run identifier
    based on the dataset, splits, and hyperparameters. Returns training
    results in fold order.
    """
    if not splits:
        raise ValueError("no splits provided")

    split_uid = get_splits_uid(data, splits)
    save_splits(split_uid, splits)
    run_uid = generate_uid(split_uid, asdict(parameters))

    jobs = [
        dict(
            data=data,
            split=split,
            parameters=parameters,
            ckpt_path=CKPT_DIR / run_uid / f"fold-{fold}.pt",
            split_uid=split_uid,
            fold=fold,
            verbose=verbose
        )
        for fold, split in enumerate(splits)
    ]

    if max_workers == 1:
        return [train_job(**job) for job in jobs]

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=get_context("spawn")
    ) as executor:
        futures = [
            executor.submit(train_job, **job)
            for job in jobs
        ]
        return [future.result() for future in futures]
