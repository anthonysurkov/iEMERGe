"""
Main.
Command-line entry point for the EMERGe CNN analysis pipeline.

Coordinates dataset partitioning, model training, held-out evaluation,
DeepLIFT attribution, and TF-MoDISco motif discovery.

Supports single-split and k-fold analyses, checkpoint reuse, and selective
execution of analysis stages.
"""

import sys
import argparse
import json
from pathlib import Path
from dataclasses import asdict
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .config import EMERGeModelHyperparams
from .model import configure_model
from .truth import EMERGeDataset, make_splits, make_stratified_kfolds
from .train import train
from .eval import evaluate, save_predictions
from .attr import attribute
from .figures.figs import plot_global_attr
from .figures.style import save_fig
from .clust import cluster

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "src"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="iEMERGe analysis")
    parser.add_argument("csv", type=Path, help="EMERGe screen CSV")
    parser.add_argument("--folds", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=10000)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument(
        "--checkpoint-dir", type=Path,
        help="Use an existing run's checkpoints instead of training"
    )
    parser.add_argument(
        "--through", choices=("train", "eval", "attr", "clust"),
        default="eval", help="Last analysis stage to execute (default: eval)"
    )
    parser.add_argument("--reuse-attr", action="store_true")
    args = parser.parse_args(argv)

    data = EMERGeDataset(pd.read_csv(args.csv))

    if args.checkpoint_dir is not None:
        checkpoint_paths = sorted(args.checkpoint_dir.glob("fold-*.pt"))
        if not checkpoint_paths:
            parser.error("No fold checkpoints found in --checkpoint-dir")
    else:
        if args.folds < 1 or args.max_workers < 1 or args.max_epochs < 1:
            parser.error("folds, max-workers and max-epochs must be positive")
        if not 0 <= args.alpha <= 1:
            parser.error("alpha must be between 0 and 1")
        if args.max_batches is not None and args.max_batches < 1:
            parser.error("max-batches must be positive")

        parameters = EMERGeModelHyperparams(
            seed=args.seed,
            alpha=args.alpha,
            model_spec=configure_model(),
            max_epochs=args.max_epochs,
            max_batches=args.max_batches
        )

        if args.folds == 1:
            splits = [make_splits(data, seed=args.seed)]
        else:
            splits = make_stratified_kfolds(
                data, seed=args.seed, n_splits=args.folds
            )

        results = train(
            data, splits, parameters, max_workers=args.max_workers
        )
        checkpoint_paths = [result["ckpt_path"] for result in results]
        del results

    run_dir = checkpoint_paths[0].parent
    print(f"Checkpoints: {run_dir}")

    if args.through == "train":
        return

    outdir = run_dir / "results"
    outdir.mkdir(parents=True, exist_ok=True)

    predictions, scores = evaluate(data, checkpoint_paths)
    save_predictions(predictions, outdir / "predictions.csv")

    with (outdir / "metrics.json").open("w") as f:
        json.dump(asdict(scores), f, indent=2)
    print(f"R²: {scores.r2:.4f} | weighted R²: {scores.r2_w:.4f}")

    if args.through == "eval":
        return

    attr_path = outdir / "attributions.npz"
    if args.reuse_attr:
        result = load_attributions(attr_path)
    else:
        result = attribute(data, checkpoint_paths)
    np.savez_compressed(
        attr_path,
        row_idx=result.row_idx,
        fold_idx=result.fold_idx,
        one_hot=result.one_hot,
        hypothetical=result.hypothetical
    )

    save_fig(plot_global_attr(result), outdir / "global_attr.png")

    if args.through == "clust":

        motifs_path = cluster(result, outdir / "modisco.h5")
        print(f"Motifs: {motifs_path}")


if __name__ == "__main__":
    main()
