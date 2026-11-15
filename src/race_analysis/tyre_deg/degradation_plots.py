"""Plots for the tyre degradation analysis."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .degradation import DegradationFit, usable_laps
from .pace import RacePace

COMPOUND_COLOURS = {"SOFT": "#E10600", "MEDIUM": "#F2C300", "HARD": "#7A7A7A"}
YEAR_COLOURS = ("#193649", "#237F90", "#D96C2C", "#7A7A7A")
MODEL_COLOURS = {"lineal": "#193649", "polinómico": "#237F90", "por fases": "#D96C2C"}
# (fondo, curva) de cada fase
PHASE_COLOURS = {"Calentamiento": ("#DCEBF7", "#2F6DB5"), "Estable": ("#EEF1F3", "#193649"),
                 "Caída": ("#FBE1CF", "#D96C2C")}


def plot_stints(laps: pd.DataFrame, title: str = ""):
    """Fuel-corrected lap time against tyre life; excluded laps in grey."""
    fig, ax = plt.subplots(figsize=(12, 6))
    excluded = laps[laps["reason"] != ""]
    ax.scatter(excluded["tyre_life"], excluded["fuel_corrected"], marker="x", s=18,
               color="lightgrey", label="Vueltas descartadas")
    for compound, group in laps[laps["reason"] == ""].groupby("compound"):
        ax.scatter(group["tyre_life"], group["fuel_corrected"], s=14, alpha=0.7,
                   color=COMPOUND_COLOURS.get(compound, "tab:blue"), label=compound.capitalize())
    valid = laps.loc[laps["reason"] == "", "fuel_corrected"]
    if len(valid):
        ax.set_ylim(valid.min() - 0.5, valid.quantile(0.99) + 1.5)
    ax.set_xlabel("Vida del neumático (vueltas)")
    ax.set_ylabel("Tiempo por vuelta corregido por combustible (s)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return ax


def plot_fits(laps: pd.DataFrame, fits: dict[str, DegradationFit], title: str = ""):
    """Lap times relative to each stint's offset, with every fitted model."""
    fig, ax = plt.subplots(figsize=(12, 6))
    reference = next(iter(fits.values()))
    relative = reference.relative_times(laps)
    ax.scatter(laps["tyre_life"], relative, s=14, alpha=0.3,
               color="tab:grey", label="Vueltas (sin el nivel de cada stint)")
    means = life_means(laps, relative)
    ax.plot(means.index, means.values, "D", ms=5, color="black", label="Media por vida del neumático")
    life = np.arange(laps["tyre_life"].min(), laps["tyre_life"].max() + 1)
    for name, fitted in fits.items():
        # Cada modelo estima sus propios niveles de stint: desplazamos su curva para
        # dibujarla sobre la misma nube de puntos que el modelo de referencia.
        shift = np.mean(laps["stint_id"].map(fitted.stint_offsets) - laps["stint_id"].map(reference.stint_offsets))
        ax.plot(life, fitted.delta(life) + shift, lw=2.5, color=MODEL_COLOURS.get(name), label=name.capitalize())
        for lap in fitted.breakpoints or ():
            if lap is not None:
                ax.axvline(lap, color=MODEL_COLOURS.get(name), ls=":", alpha=0.6)
    ax.set_ylim(relative.quantile(0.01) - 0.3, relative.quantile(0.99) + 0.3)
    ax.set_xlabel("Vida del neumático (vueltas)")
    ax.set_ylabel("Pérdida respecto a la primera vuelta lanzada (s)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    return ax


def life_means(laps: pd.DataFrame, relative: pd.Series, min_laps: int = 5) -> pd.Series:
    """Mean relative time for every tyre life with at least ``min_laps`` laps."""
    groups = relative.groupby(laps["tyre_life"])
    return groups.mean()[groups.size() >= min_laps]


def plot_phases(laps: pd.DataFrame, fitted: DegradationFit, title: str = ""):
    """Phases model: each phase shaded, with its slope, over the laps it explains."""
    fig, ax = plt.subplots(figsize=(12, 6))
    relative = fitted.relative_times(laps)
    ax.scatter(laps["tyre_life"], relative, s=14, alpha=0.25, color="tab:grey",
               label="Vueltas (sin el nivel de cada stint)")
    means = life_means(laps, relative, min_laps=3)
    ax.plot(means.index, means.values, "D", ms=5, color="black", label="Media por vida del neumático")
    low, high = relative.quantile(0.01) - 0.3, relative.quantile(0.99) + 0.5
    for phase in fitted.phases:
        light, dark = PHASE_COLOURS[phase.name]
        ax.axvspan(phase.start, phase.end, color=light, alpha=0.6, lw=0)
        life = np.linspace(phase.start, phase.end, 50)
        slope = f"{phase.slope:+.3f}".replace(".", ",")
        ax.plot(life, fitted.delta(life), lw=3.5, color=dark,
                label=f"{phase.name}: vueltas {phase.start:.0f}-{phase.end:.0f}, {slope} s/vuelta")
        if phase.end - phase.start >= 0.12 * (fitted.max_life - fitted.min_life):
            ax.text((phase.start + phase.end) / 2, high - 0.08, phase.name,
                    ha="center", va="top", fontsize=12, fontweight="bold", color=dark)
    ax.set_xlim(fitted.min_life - 0.5, fitted.max_life + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(low, high)
    ax.set_xlabel("Vida del neumático (vueltas)")
    ax.set_ylabel("Pérdida respecto a la primera vuelta lanzada (s)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return ax


def plot_track_evolution(laps: pd.DataFrame, paces: dict[int, RacePace], min_laps: int = 5, title: str = ""):
    """Track evolution of every year: what is left of each lap time after the pace model.

    The pace model without its track evolution term (base pace + compound + degradation)
    leaves, lap after lap, the effect of the track. The dots are the mean of every race
    lap and the lines, the fitted track evolution of each year.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    data = usable_laps(laps)
    for colour, (year, pace) in zip(YEAR_COLOURS, paces.items()):
        group = data[data["year"] == year]
        residual = group["fuel_corrected"].to_numpy() - pace.predict(
            group["driver_number"], group["compound"], group["tyre_life"])
        by_lap = pd.Series(residual, index=group["lap_number"].to_numpy()).groupby(level=0)
        means = by_lap.mean()[by_lap.size() >= min_laps]
        ax.plot(means.index, means.values, "o", ms=4, alpha=0.6, color=colour)
        lap = np.arange(1, group["lap_number"].max() + 1)
        evolution = f"{pace.track_evolution:+.4f}".replace(".", ",")
        ax.plot(lap, pace.track_evolution * lap, lw=2.5, color=colour, label=f"{year}: {evolution} s/vuelta")
    ax.axhline(0, color="black", lw=0.8, alpha=0.5)
    ax.set_xlabel("Vuelta de carrera")
    ax.set_ylabel("Efecto de la pista en el tiempo por vuelta (s)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(title="Evolución de la pista")
    fig.tight_layout()
    return ax


def plot_degradation_summary(summary: pd.DataFrame):
    """Linear degradation per lap for every year and compound."""
    table = summary.pivot(index="year", columns="compound", values="Degradación (s/vuelta)")
    table = table[[name for name in COMPOUND_COLOURS if name in table.columns]]
    ax = table.plot.bar(figsize=(10, 5), rot=0,
                        color=[COMPOUND_COLOURS[name] for name in table.columns], edgecolor="black")
    ax.set_xlabel("")
    ax.set_ylabel("Degradación lineal (s/vuelta)")
    ax.set_title("Degradación por compuesto y año")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Compuesto")
    ax.figure.tight_layout()
    return ax
