"""
plot_account_summary.py — account-level summary chart.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_account_summary(table: pd.DataFrame, figure_dir: str) -> None:
    """Plot account-level metrics as bar charts."""
    os.makedirs(figure_dir, exist_ok=True)

    metrics = ["CAGR", "Sharpe", "MDD", "Calmar"]
    for metric in metrics:
        if metric not in table.columns:
            continue
        plt.figure(figsize=(8, 4))
        plt.bar(table["Strategy"], table[metric])
        plt.title(f"Account {metric}")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        output_path = os.path.join(figure_dir, f"account_{metric.lower()}.png")
        plt.savefig(output_path, dpi=150)
        plt.close()
