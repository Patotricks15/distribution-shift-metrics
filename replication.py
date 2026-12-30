"""Repeated-seed extension of the CIFAR-10 distribution-shift pilot."""
from __future__ import annotations

import argparse
import importlib.metadata
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from common import HASHES, RESULTS, images, save_result
from study import CifarNet, infer, rbf_mmd2, shifted, sliced_wasserstein, tensor_images

SEEDS = (2026, 2027, 2028, 2029, 2030)
CONDITIONS = (
    ("clean", "rotation", 0), ("rotation 10°", "rotation", 10),
    ("rotation 20°", "rotation", 20), ("rotation 30°", "rotation", 30),
    ("dark", "brightness", 0.6), ("bright", "brightness", 1.4),
    ("noise 0.04", "noise", 0.04), ("noise 0.08", "noise", 0.08),
    ("noise 0.12", "noise", 0.12),
)


def train(x: np.ndarray, y: np.ndarray, seed: int, epochs: int) -> CifarNet:
    torch.manual_seed(seed)
    model = CifarNet()
    loader = DataLoader(TensorDataset(tensor_images(x), torch.from_numpy(y)),
                        batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(xb), yb).backward()
            optimizer.step()
        print(f"seed={seed} epoch={epoch + 1}/{epochs}", flush=True)
    return model.eval()


def paired_accuracy_interval(clean: np.ndarray, shifted_correct: np.ndarray,
                             seed: int, n_boot: int = 2000) -> list[float]:
    """Percentile bootstrap interval for shifted minus clean accuracy."""
    clean = np.asarray(clean)
    shifted_correct = np.asarray(shifted_correct)
    if clean.ndim != 1 or clean.shape != shifted_correct.shape or not len(clean) or n_boot < 1:
        raise ValueError("Expected equally sized nonempty vectors and positive n_boot")
    delta = shifted_correct.astype(float) - clean.astype(float)
    indices = np.random.default_rng(seed).integers(0, len(delta), size=(n_boot, len(delta)))
    return [float(v) for v in np.quantile(delta[indices].mean(axis=1), [0.025, 0.975])]


def evaluate(model: CifarNet, x_ref: np.ndarray, x_test: np.ndarray,
             y_test: np.ndarray, seed: int) -> dict:
    _, reference = infer(model, tensor_images(x_ref))
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(64, reference.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    distances = cdist(reference, reference)
    nonzero = distances[distances > 0]
    if not len(nonzero):
        raise ValueError("Reference features are constant")
    sigma = float(np.median(nonzero))
    clean_logits, _ = infer(model, tensor_images(x_test))
    clean_correct = clean_logits.argmax(axis=1) == y_test
    rows = []
    for name, kind, amount in CONDITIONS:
        logits, features = infer(model, tensor_images(shifted(x_test, kind, amount)))
        correct = logits.argmax(axis=1) == y_test
        rows.append({
            "condition": name,
            "accuracy": float(correct.mean()),
            "accuracy_change_vs_clean": float(correct.mean() - clean_correct.mean()),
            "accuracy_change_bootstrap_95": paired_accuracy_interval(clean_correct, correct, seed),
            "sliced_wasserstein": sliced_wasserstein(reference, features, directions),
            "mmd2_biased": rbf_mmd2(reference, features, sigma),
        })
    correlations = {}
    for metric in ("sliced_wasserstein", "mmd2_biased"):
        metric_values = [row[metric] for row in rows]
        errors = [1 - row["accuracy"] for row in rows]
        if len(set(metric_values)) < 2 or len(set(errors)) < 2:
            correlations[metric] = None
        else:
            rho = spearmanr(metric_values, errors).statistic
            correlations[metric] = float(rho) if np.isfinite(rho) else None
    # Hypothetical relabeling changes the target, not the inputs or predictions.
    relabeled_accuracy = float(np.mean(clean_logits.argmax(axis=1) == (y_test + 1) % 10))
    return {"seed": seed, "reference_rbf_sigma": sigma, "rows": rows,
            "spearman_vs_error": correlations,
            "hypothetical_cyclic_relabel_accuracy": relabeled_accuracy}


def plot_results(runs: list[dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    labels = [r["condition"] for r in runs[0]["rows"]]
    x = np.arange(len(labels))
    accuracy = np.array([[r["accuracy"] for r in run["rows"]] for run in runs])
    for values in accuracy:
        axes[0].plot(x, values, color="steelblue", alpha=0.35, marker=".", linewidth=1)
    axes[0].plot(x, accuracy.mean(axis=0), color="black", marker="o", label="Mean")
    axes[0].set_xticks(x, labels, rotation=45, ha="right")
    axes[0].set(ylabel="Accuracy", title="Conditions across seeds")
    axes[0].legend()
    colors = {"clean": "black", "rotation": "tab:blue", "dark": "tab:orange",
              "bright": "tab:orange", "noise": "tab:green"}
    for ax, metric, title in zip(axes[1:], ("sliced_wasserstein", "mmd2_biased"),
                                 ("Sliced Wasserstein", "Biased RBF MMD²"), strict=True):
        for run in runs:
            for row in run["rows"]:
                family = row["condition"].split()[0]
                ax.scatter(row[metric], 1 - row["accuracy"], color=colors[family], alpha=0.65, s=28)
        ax.set(xlabel=title, ylabel="Error", title=f"{title} vs. error")
    for family, color in colors.items():
        if family != "bright":
            axes[2].scatter([], [], color=color, label="brightness" if family == "dark" else family)
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle("CIFAR-10: five overlapping repeated-seed runs")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    folder = args.output / "02-repeated-seeds"
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Result directory is not empty: {folder}")
    torch.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        runs = []
        for seed in SEEDS:
            x, y = images("cifar-train.parquet", "img", 4000, seed)
            x_test, y_test = images("cifar-test.parquet", "img", 600, seed)
            x_train, x_ref, y_train, _ = train_test_split(
                x, y, test_size=600, stratify=y, random_state=seed)
            model = train(x_train, y_train, seed, args.epochs)
            runs.append(evaluate(model, x_ref, x_test, y_test, seed))
        result = {
            "dataset": "CIFAR-10",
            "data_sha256": HASHES,
            "train_n": 3400, "reference_n": 600, "test_n": 600,
            "seeds": SEEDS, "epochs": args.epochs, "threads": args.threads,
            "python": sys.version, "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name) for name in
                         ("numpy", "pandas", "Pillow", "pyarrow", "scikit-learn",
                          "scipy", "matplotlib", "torch", "threadpoolctl")},
            "runs": runs,
        }
        folder = save_result("02-repeated-seeds", result, args.output)
        plot_results(runs, folder / "figure.png")


if __name__ == "__main__":
    main()
