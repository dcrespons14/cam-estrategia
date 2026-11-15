import matplotlib.pyplot as plt
from statistics import stdev

from ..monte_carlo import MonteCarloResult, POINTS_BY_POSITION


def plot_monte_carlo_exp(result: MonteCarloResult, by_actual: bool = False):
    """Plot means ± one sample standard deviation, clipped to valid outcomes."""
    strategies = result.group_by_actual_activations() if by_actual else result.strategies
    labels = [", ".join(map(str, item.activation_laps)) or "Sin\nactivar" for item in strategies]
    x = list(range(len(strategies)))
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for ax, samples, means, limits in (
        (axes[0], [item.points for item in strategies], [item.mean_points for item in strategies], (0, 25)),
        (axes[1], [item.final_positions for item in strategies], [item.mean_position for item in strategies], (1, result.race_config.total_drivers)),
    ):
        deviations = [stdev(values) if len(values) > 1 else 0.0 for values in samples]
        lower = [max(limits[0], value - sd) for value, sd in zip(means, deviations)]
        upper = [min(limits[1], value + sd) for value, sd in zip(means, deviations)]
        ax.fill_between(x, lower, upper,
                        alpha=0.2, color="tab:blue", label="Media ± 1 σ")
        ax.plot(x, means, "o-", color="tab:blue", label="Media")
        ax.legend()
    axes[1].set_ylabel("Posición final media")
    axes[1].invert_yaxis()
    axes[0].set_title("Agrupación por activación real; muestras variables" if by_actual else "Resultados por estrategia prevista")
    axes[0].set_ylabel("Puntos medios por carrera")
    axes[1].set_xlabel("Vueltas reales de activación" if by_actual else "Vueltas previstas de activación del Attack Mode")
    axes[1].set_xticks(x, labels)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(f"Monte Carlo · salida P{result.starting_position} · SC {'on' if result.sc else 'off'} · {len(result.scenario_seeds):,} carreras por estrategia prevista")
    fig.tight_layout()
    return axes


def plot_monte_carlo_dist(
    result: MonteCarloResult,
    activation_lap: int | tuple[int, ...] | list[int | tuple[int, ...]],
    by_actual: bool = False,
):
    """Plot empirical probabilities for every possible points/position outcome.

    An integer selects one activation lap, a tuple a complete plan, and a list
    selects multiple plans. Each selected strategy is normalized separately;
    outcomes not observed in its simulations have probability zero.
    """
    from collections import Counter
    from matplotlib.ticker import PercentFormatter

    selections = activation_lap if isinstance(activation_lap, list) else [activation_lap]
    plans = list(dict.fromkeys((lap,) if isinstance(lap, int) else tuple(lap) for lap in selections))
    if not plans:
        raise ValueError("Selecciona al menos una vuelta o plan.")
    strategies = result.group_by_actual_activations() if by_actual else result.strategies
    lookup = {item.activation_laps: item for item in strategies}
    for plan in plans:
        if plan not in lookup or not lookup[plan].final_positions:
            raise ValueError(f"No hay carreras para el plan {plan} con by_actual={by_actual}.")

    positions = list(range(1, result.race_config.total_drivers + 1))
    points = sorted({POINTS_BY_POSITION[p - 1] if p <= len(POINTS_BY_POSITION) else 0
                     for p in positions}, reverse=True)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    width = 0.8 / len(plans)
    colors = plt.get_cmap("tab10")
    for ax, attr, outcomes, label in (
        (axes[0], "points", points, "Puntos por carrera"),
        (axes[1], "final_positions", positions, "Posición final"),
    ):
        for index, plan in enumerate(plans):
            values = getattr(lookup[plan], attr)
            counts = Counter(values)
            probabilities = [counts[value] / len(values) for value in outcomes]
            offset = (index - (len(plans) - 1) / 2) * width
            name = ", ".join(map(str, plan)) or "Sin activar"
            ax.bar([i + offset for i in range(len(outcomes))], probabilities,
                   width=width, color=colors(index % 10),
                   label=f"AM {name} (n={len(values):,})")
        ax.set_xticks(range(len(outcomes)), outcomes)
        ax.set(xlabel=label, ylabel="Probabilidad", ylim=(0, None))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend()
    fig.suptitle(
        f"Probabilidades Monte Carlo · salida P{result.starting_position} · "
        f"SC {'on' if result.sc else 'off'} · "
        f"activaciones {'reales' if by_actual else 'previstas'}"
    )
    fig.tight_layout()
    return axes


def plot_monte_carlo_distribution(
    result: MonteCarloResult,
    activation_lap: int | tuple[int, ...] | list[int | tuple[int, ...]],
    by_actual: bool = False,
    kde: bool = False,
    bandwidth: float | None = None,
    compact: bool = False,
):
    """Overlay plans: integer=one lap, tuple=one plan, list=multiple plans.

    Gaussian KDE uses Scott's bandwidth, with a 0.5-unit minimum for discrete
    data and constant/singleton samples. An explicit bandwidth overrides it.
    Each Gaussian kernel is truncated and renormalized to valid outcomes.
    """
    from collections import Counter
    from math import erf, exp, isfinite, pi, sqrt

    if type(kde) is not bool:
        raise ValueError("kde must be True or False.")
    if bandwidth is not None and (not isfinite(bandwidth) or bandwidth <= 0):
        raise ValueError("bandwidth must be a positive finite number.")
    selections = activation_lap if isinstance(activation_lap, list) else [activation_lap]
    plans = list(dict.fromkeys((lap,) if isinstance(lap, int) else tuple(lap) for lap in selections))
    if not plans:
        raise ValueError("Selecciona al menos una vuelta o plan.")
    strategies = result.group_by_actual_activations() if by_actual else result.strategies
    lookup = {item.activation_laps: item for item in strategies}
    for plan in plans:
        if plan not in lookup or not lookup[plan].final_positions:
            raise ValueError(f"No hay carreras para el plan {plan} con by_actual={by_actual}.")

    fig, axes = plt.subplots(2, 1, figsize=(6.2, 5.6) if compact else (12, 8))
    colors = plt.get_cmap("tab10")
    for ax, attr, low, high, label in (
        (axes[0], "points", 0, 25, "Puntos por carrera"),
        (axes[1], "final_positions", 1, result.race_config.total_drivers,
         "Posición"),
    ):
        left, right = (low, high) if kde else (low - 0.5, high + 0.5)
        for index, plan in enumerate(plans):
            values = getattr(lookup[plan], attr)
            count = len(values)
            color = colors(index % 10)
            name = ", ".join(map(str, plan)) or "Sin activar"
            legend = f"AM {name} (n={count:,})"
            if kde:
                sd = stdev(values) if count > 1 else 0.0
                h = bandwidth if bandwidth is not None else max(0.5, sd * count ** (-0.2))
                xs = [low + (high - low) * i / 1200 for i in range(1201)]
                frequencies = Counter(values)
                masses = {value: 0.5 * (erf((high - value) / (h * sqrt(2)))
                                       - erf((low - value) / (h * sqrt(2))))
                          for value in frequencies}
                ys = [sum(n * exp(-0.5 * ((x - value) / h) ** 2) / masses[value]
                          for value, n in frequencies.items()) / (count * h * sqrt(2 * pi))
                      for x in xs]
                ax.plot(xs, ys, color=color, linewidth=2, label=legend)
                ax.fill_between(xs, ys, color=color, alpha=0.10)
            else:
                edges = [value - 0.5 for value in range(low, high + 2)]
                ax.hist(values, bins=edges, weights=[100 / count] * count,
                        histtype="stepfilled", color=color, alpha=0.15)
                ax.hist(values, bins=edges, weights=[100 / count] * count,
                        histtype="step", color=color, linewidth=2, label=legend)
        ax.set(xlabel=label, ylabel="Densidad" if kde else "Carreras (%)", xlim=(left, right))
        if attr == "points":
            ax.invert_xaxis()
        ax.set_xticks(sorted({low, high, *range(5, high + 1, 5)}) if compact else range(low, high + 1))
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        if compact:
            from matplotlib.ticker import MaxNLocator
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(labelsize=9)
            ax.xaxis.label.set_size(10)
            ax.yaxis.label.set_size(9)
            ax.spines[["top", "right"]].set_visible(False)
        else:
            ax.legend()
    fig.suptitle(
        f"Salida P{result.starting_position} · SC {'on' if result.sc else 'off'} · "
        f"activaciones {'reales' if by_actual else 'previstas'} · {'KDE' if kde else 'Histogramas'}"
    )
    if compact:
        fig._suptitle.set_fontsize(10)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.55, 0.93),
                   ncol=min(len(labels), 3), frameon=False, fontsize=9)
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.10, top=0.82, hspace=0.48)
    else:
        fig.tight_layout()
    return axes
