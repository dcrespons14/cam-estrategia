"""Plots for the overtaking models."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .overtaking import LogisticFit, binned_rates


def plot_logistic(attacks: pd.DataFrame, column: str, fitted: LogisticFit, bins, xlabel: str, title: str = ""):
    """Every attack (0 = no overtake, 1 = overtake), the observed rate per interval and the logistic curve."""
    fig, ax = plt.subplots(figsize=(12, 6))
    rng = np.random.default_rng(0)
    outcome = attacks["overtake"].astype(float)
    # Cada ataque es un punto en 0 (no adelanta) o en 1 (adelanta); los separamos un poco para verlos.
    ax.scatter(attacks[column], outcome + rng.uniform(-0.03, 0.03, len(attacks)), s=10, alpha=0.25,
               color="tab:grey", label="Ataques (0 = no adelanta, 1 = adelanta)")
    rates = binned_rates(attacks[column], outcome, bins)
    sizes = 20 + 2 * rates["attacks"]
    ax.scatter(rates["x"], rates["rate"], s=sizes, color="black", zorder=3,
               label="Proporción de adelantamientos por tramo")
    for row, size in zip(rates.itertuples(), sizes):
        # El número de ataques va justo encima del círculo: su radio en puntos es √s / 2.
        ax.annotate(f"{row.attacks}", (row.x, row.rate), textcoords="offset points",
                    xytext=(0, np.sqrt(size) / 2 + 3), ha="center", va="bottom", fontsize=9, zorder=4)
    x = np.linspace(attacks[column].min(), attacks[column].max(), 300)
    ax.plot(x, fitted.probability(x), lw=3, color="#D96C2C", label="Regresión logística")
    half = fitted.x_for(0.5)
    if x.min() <= half <= x.max():
        ax.axhline(0.5, color="#D96C2C", ls=":", alpha=0.6)
        ax.axvline(half, color="#D96C2C", ls=":", alpha=0.6)
        ax.annotate(f"50 % con {half:+.2f}".replace(".", ","), (half, 0.5), textcoords="offset points",
                    xytext=(8, -18), color="#D96C2C", fontweight="bold")
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probabilidad de adelantar en la vuelta")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return ax
