"""Plots of the F1 race model: base pace, tyres, positions, race trace, tyre strategies and traffic."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from ..engine.result import RaceResult
from ..models import tyre_deg as tyre_delta

BACKGROUND = "#121314"
TEXT_COLOUR = "#EEEEEE"
GRID_COLOUR = "#FFFFFF"
OTHER_COLOUR = "#888888"

# Colores de los compuestos, como en las retransmisiones.
COMPOUND_COLOURS = {"S": "#FF3333", "M": "#FFD12E", "H": "#F0F0F0"}

# Colores de los equipos en 2025. El segundo piloto de cada equipo va con línea discontinua.
TEAM_COLOURS = {
    "NOR": ("#FF8000", "-"), "PIA": ("#FF8000", "--"),
    "LEC": ("#E8002D", "-"), "HAM": ("#E8002D", "--"),
    "RUS": ("#27F4D2", "-"), "ANT": ("#27F4D2", "--"),
    "VER": ("#3671C6", "-"), "TSU": ("#3671C6", "--"),
    "HAD": ("#6692FF", "-"), "LAW": ("#6692FF", "--"),
    "ALO": ("#229971", "-"), "STR": ("#229971", "--"),
    "GAS": ("#FF87BC", "-"), "COL": ("#FF87BC", "--"),
    "ALB": ("#64C4FF", "-"), "SAI": ("#64C4FF", "--"),
    "OCO": ("#B6BABD", "-"), "BEA": ("#B6BABD", "--"),
    "HUL": ("#52E252", "-"), "BOR": ("#52E252", "--"),
}


def driver_style(driver: str) -> tuple[str, str]:
    """Colour and line style of a driver (grey for unknown drivers)."""
    return TEAM_COLOURS.get(driver, (OTHER_COLOUR, "-"))


def plot_base_pace(base_pace: dict[str, float], title: str = "Ritmo base") -> Axes:
    """Base pace of every driver as the difference with the fastest one (fastest on top)."""
    pace = sorted(base_pace.items(), key=lambda item: item[1])
    fastest = pace[0][1]
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    differences = [value - fastest for _, value in pace]
    ax.barh(range(len(pace)), differences, color=[driver_style(driver)[0] for driver, _ in pace])
    for row, ((_, value), difference) in enumerate(zip(pace, differences)):
        # Al lado de cada barra, el ritmo base en segundos.
        ax.annotate(f"{value:.3f} s", (difference, row), xytext=(5, 0), textcoords="offset points",
                    va="center", color=TEXT_COLOUR, fontsize=9)
    ax.set(title=title, xlabel="Diferencia con el más rápido (s/vuelta)", xlim=(0, max(differences) * 1.2 or 1))
    ax.set_yticks(range(len(pace)), [driver for driver, _ in pace])
    ax.invert_yaxis()
    finish_axes(ax)
    fig.tight_layout()
    return ax


def plot_tyre_model(tyre_deg: dict, max_life: int = 40, title: str = "Modelo de neumáticos") -> Axes:
    """Time lost with respect to a new tyre of the reference compound, for every compound.

    Each compound is given by its polynomial coefficients ([offset, c1, c2, ...]) or by a
    function of the tyre life (e.g. RacePace.tyre_curves(), which also works with phases).
    """
    fig, ax = plt.subplots(figsize=(10, 6), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    life = np.arange(1, max_life + 1)
    for compound, curve in tyre_deg.items():
        values = curve(life) if callable(curve) else tyre_delta(curve, life)
        # "S" o "SOFT": el color sale de la inicial del compuesto.
        ax.plot(life, values, color=COMPOUND_COLOURS.get(compound[0], OTHER_COLOUR), linewidth=2.5, label=compound)
    ax.set(title=title, xlabel="Vida del neumático (vueltas)", ylabel="Diferencia con el medio nuevo (s)",
           xlim=(1, max_life))
    finish_axes(ax)
    add_legend(ax, "Compuesto", outside=False)
    fig.tight_layout()
    return ax


def tyre_points(rows) -> tuple[list[int], list[str]]:
    """Laps where a car puts on a set of tyres (0 = the start) and the compound of each set."""
    next_compound = rows["compound"].shift(-1)
    stops = rows["pit"].to_numpy() & next_compound.notna().to_numpy()
    return [0, *rows["lap"][stops]], [rows["compound"].iloc[0], *next_compound[stops]]


def plot_positions(result: RaceResult, title: str = "F1 sim - Posiciones") -> Axes:
    """Position of every car on every lap, with its tyres and the SC and VSC laps.

    The dots show the compound at the start and the one put on at every stop.
    """
    laps = result.laps
    grid = result.race_config.grid
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    plot_neutralisations(ax, laps)

    for driver in result.final_order:
        rows = laps[laps["driver"] == driver].sort_values("lap")
        colour, line_style = driver_style(driver)
        # La vuelta 0 es la parrilla de salida.
        position = dict(zip([0, *rows["lap"]], [grid.index(driver) + 1, *rows["position"]]))
        ax.plot(list(position), list(position.values()), color=colour, linestyle=line_style, linewidth=2,
                label=driver)
        tyre_laps, compounds = tyre_points(rows)
        ax.scatter(tyre_laps, [position[lap] for lap in tyre_laps], s=55, zorder=4, edgecolors=BACKGROUND,
                   color=[COMPOUND_COLOURS.get(compound, OTHER_COLOUR) for compound in compounds])

    ax.set(title=title, xlabel="Vuelta", ylabel="Posición", xlim=(0, result.race_config.total_laps),
           ylim=(len(grid) + 0.5, 0.5))
    ax.set_yticks(range(1, len(grid) + 1))
    finish_axes(ax)
    add_legend(ax, "Orden final")
    fig.tight_layout()
    return ax


def plot_race_trace(result: RaceResult, drivers=None, title: str = "F1 sim - Diferencia con el ritmo medio") -> Axes:
    """Race trace: time of every car with respect to a car running at the average pace.

    The average pace is the mean of every lap of the plotted cars (``drivers``, all of them
    by default). Positive when the car is ahead of that reference: a line going up means the
    car is faster than the average, and the steps down are the pit stops. The dots show the
    compound at the start and the one put on at every stop.
    """
    laps = result.laps
    drivers = drivers or result.final_order
    average_lap = laps.loc[laps["driver"].isin(drivers), "lap_time"].mean()
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    plot_neutralisations(ax, laps)
    for driver in drivers:
        rows = laps[laps["driver"] == driver].sort_values("lap")
        colour, line_style = driver_style(driver)
        # La vuelta 0 es la salida: el retraso de cada coche según su posición en la parrilla.
        start = rows["race_time"].iloc[0] - rows["lap_time"].iloc[0]
        lap = [0, *rows["lap"]]
        trace = dict(zip(lap, np.array(lap) * average_lap - np.array([start, *rows["race_time"]])))
        ax.plot(lap, list(trace.values()), color=colour, linestyle=line_style, linewidth=2, label=driver)
        tyre_laps, compounds = tyre_points(rows)
        ax.scatter(tyre_laps, [trace[lap] for lap in tyre_laps], s=45, zorder=4, edgecolors=BACKGROUND,
                   color=[COMPOUND_COLOURS.get(compound, OTHER_COLOUR) for compound in compounds])
    ax.axhline(0, color=TEXT_COLOUR, linewidth=0.8, alpha=0.6)
    ax.set(title=title, xlabel="Vuelta", xlim=(0, result.race_config.total_laps),
           ylabel="Diferencia con el ritmo medio (s)")
    finish_axes(ax)
    add_legend(ax, "Orden final")
    fig.tight_layout()
    return ax


def plot_tyre_strategies(result: RaceResult, title: str = "F1 sim - Estrategias") -> Axes:
    """One bar per car, coloured by compound, in final order."""
    laps = result.laps
    fig, ax = plt.subplots(figsize=(14, 8), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    for row, driver in enumerate(result.final_order):
        rows = laps[laps["driver"] == driver].sort_values("lap")
        # Un stint empieza en la primera vuelta y en la vuelta siguiente a cada parada.
        starts = [int(rows["lap"].min())] + [lap + 1 for lap in rows.loc[rows["pit"], "lap"] if lap < rows["lap"].max()]
        ends = [start - 1 for start in starts[1:]] + [int(rows["lap"].max())]
        for start, end in zip(starts, ends):
            compound = rows.loc[rows["lap"] == start, "compound"].iloc[0]
            ax.barh(row, end - start + 1, left=start - 1, height=0.7, edgecolor=BACKGROUND,
                    color=COMPOUND_COLOURS.get(compound, OTHER_COLOUR))
    ax.set(title=title, xlabel="Vuelta", xlim=(0, result.race_config.total_laps))
    ax.set_yticks(range(len(result.final_order)), result.final_order)
    ax.invert_yaxis()
    finish_axes(ax)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in COMPOUND_COLOURS.values()]
    legend = ax.legend(handles, COMPOUND_COLOURS, title="Compuesto", bbox_to_anchor=(1.02, 1), loc="upper left",
                       frameon=False, labelcolor=TEXT_COLOUR)
    legend.get_title().set_color(TEXT_COLOUR)
    fig.tight_layout()
    return ax


def plot_time_lost(result: RaceResult, title: str = "F1 sim - Tiempo perdido en tráfico") -> Axes:
    """Seconds lost behind other cars (lap time - free lap time) by every car."""
    laps = result.laps
    lost = (laps["lap_time"] - laps["free_lap_time"]).groupby(laps["driver"]).sum()
    lost = lost.reindex(result.final_order)
    fig, ax = plt.subplots(figsize=(12, 7), facecolor=BACKGROUND)
    apply_dark_theme(ax)
    ax.barh(range(len(lost)), lost.to_numpy(), color=[driver_style(driver)[0] for driver in lost.index])
    ax.set(title=title, xlabel="Tiempo perdido (s)")
    ax.set_yticks(range(len(lost)), lost.index)
    ax.invert_yaxis()
    finish_axes(ax)
    fig.tight_layout()
    return ax


def plot_neutralisations(ax: Axes, laps) -> None:
    """Shade the Safety Car (yellow) and VSC (orange) laps."""
    if "neutralisation" not in laps:
        return
    by_lap = laps.groupby("lap")["neutralisation"].first()
    for kind, colour in (("SC", "#FFD43B"), ("VSC", "#FF9F1C")):
        flagged = by_lap[by_lap == kind].index
        for index, lap in enumerate(flagged):
            ax.axvspan(lap - 1, lap, facecolor=colour, alpha=0.18, edgecolor="none", zorder=0,
                       label=kind if index == 0 else "_nolegend_")


def apply_dark_theme(ax: Axes) -> None:
    """Set background, text and border colours."""
    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.xaxis.label.set_color(TEXT_COLOUR)
    ax.yaxis.label.set_color(TEXT_COLOUR)
    ax.title.set_color(TEXT_COLOUR)
    for spine in ax.spines.values():
        spine.set_color("#555555")


def finish_axes(ax: Axes) -> None:
    """Grid lines and no top or right border."""
    ax.title.set_color(TEXT_COLOUR)
    ax.grid(color=GRID_COLOUR, alpha=0.2, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def add_legend(ax: Axes, title: str, outside: bool = True) -> None:
    """Legend outside the plot (or inside, for small plots)."""
    options = {"bbox_to_anchor": (1.02, 1), "loc": "upper left"} if outside else {"loc": "upper left"}
    legend = ax.legend(title=title, frameon=False, labelcolor=TEXT_COLOUR, **options)
    legend.get_title().set_color(TEXT_COLOUR)
