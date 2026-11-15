"""Plots of reinforcement learning: learning curve and the Q table of one decision."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from ..rl.env import State
from ..rl.monte_carlo import MonteCarloAgent
from .race_plots import BACKGROUND, COMPOUND_COLOURS, OTHER_COLOUR, TEXT_COLOUR, add_legend, apply_dark_theme, finish_axes


def plot_learning_curve(
    history: pd.DataFrame,
    window: int = 500,
    references: dict[str, float] | None = None,
    title: str = "Curva de aprendizaje",
) -> Axes:
    """
    Average reward of the last `window` races during the training and, if the history has
    them, the average points of the strategy learned at each check (without exploring).

    `references` adds horizontal lines, e.g. the average points of the real strategy.
    """
    fig, ax = plt.subplots(figsize=(13, 6), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    rolling = history["reward"].rolling(window, min_periods=window // 5).mean()
    ax.plot(history["episode"], rolling, color="#FF8000", linewidth=2.5, label=f"Entrenamiento: media de {window} carreras")
    if "learned_points" in history:
        ax.step(history["episode"], history["learned_points"], where="post", color="#47C7FC", linewidth=2,
                label="Estrategia aprendida (sin explorar)")
    for (name, value), style in zip((references or {}).items(), ["--", ":", "-."]):
        ax.axhline(value, color=TEXT_COLOUR, linestyle=style, linewidth=1.2, label=name)
    ax.set(title=title, xlabel="Carrera de entrenamiento", ylabel="Recompensa (puntos)")
    finish_axes(ax)
    add_legend(ax, "")
    fig.tight_layout()
    return ax


def plot_q_values(
    agent: MonteCarloAgent,
    state: State,
    min_visits: int = 1,
    title: str = "Tabla Q de una decisión",
) -> Axes:
    """
    Q value of every stint tried in `state` against the stint length, one colour per compound.
    The bigger the point, the more races the stint was tried in.

    Stints tried fewer than `min_visits` times are left out: their average is not reliable.
    The best stint of the table, the one the agent chooses, is marked with a circle.
    """
    rows = [(action, value, agent.n[state, action]) for (key, action), value in agent.q.items()
            if key == state and agent.n[state, action] >= min_visits]
    if not rows:
        raise ValueError(f"El agente no ha probado ninguna acción en el estado {state}.")
    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    for compound in sorted({action[0] for action, _, _ in rows}, key="SMH".find):
        points = [(action[1], value, visits) for action, value, visits in rows if action[0] == compound]
        ax.scatter([laps for laps, _, _ in points], [value for _, value, _ in points],
                   s=[8 + 12 * np.log1p(visits) for _, _, visits in points], alpha=0.8,
                   color=COMPOUND_COLOURS.get(compound, OTHER_COLOUR), label=compound)
    (compound, laps), value, visits = max(rows, key=lambda row: row[1])
    ax.plot(laps, value, "o", markersize=14, markerfacecolor="none", markeredgecolor=TEXT_COLOUR, markeredgewidth=2)
    ax.annotate(f"{compound}, {laps} vueltas: {value:.1f} puntos ({visits} carreras)", (laps, value),
                xytext=(-12, 10), textcoords="offset points", ha="right", color=TEXT_COLOUR)
    ax.set(title=title, xlabel="Vueltas del stint", ylabel="Q: puntos medios")
    finish_axes(ax)
    add_legend(ax, "Compuesto")
    fig.tight_layout()
    return ax
