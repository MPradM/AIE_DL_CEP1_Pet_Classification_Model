"""Iteration benchmark runner and plotting utilities."""

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow as tf


def evaluate_iterations(model_builder, train_iter_ds, test_ds, iterations=(100, 200, 300), seed=42):
    records, models_by_iter = [], {}
    for n_iters in iterations:
        tf.keras.utils.set_random_seed(seed)
        model = model_builder()
        hist = model.fit(train_iter_ds, steps_per_epoch=n_iters, epochs=1, verbose=0)
        test_loss, test_acc = model.evaluate(test_ds, verbose=0)
        records.append(
            {
                "iterations": n_iters,
                "train_loss": float(hist.history["loss"][-1]),
                "train_accuracy": float(hist.history["accuracy"][-1]),
                "test_loss": float(test_loss),
                "test_accuracy": float(test_acc),
            }
        )
        models_by_iter[n_iters] = model
    return pd.DataFrame(records), models_by_iter


def plot_benchmark(report_df: pd.DataFrame, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(report_df["iterations"], report_df["test_loss"], marker="o", label="Test Loss")
    axes[0].plot(report_df["iterations"], report_df["train_loss"], marker="s", linestyle="--", label="Train Loss")
    axes[0].set_title("Loss Across Training Iterations")
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Categorical Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(report_df["iterations"], report_df["test_accuracy"], marker="o", label="Test Accuracy")
    axes[1].plot(report_df["iterations"], report_df["train_accuracy"], marker="s", linestyle="--", label="Train Accuracy")
    axes[1].set_title("Accuracy Across Training Iterations")
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig