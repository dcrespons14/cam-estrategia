import matplotlib.pyplot as plt
from itertools import groupby
from matplotlib.axes import Axes

from ..config import RaceConfig
from ..engine.car import Car
from ..engine.result import RaceResult


BACKGROUND = "#121314"
TEXT_COLOUR = "#EEEEEE"
ATTACK_COLOUR = "#FF4FB8"


def plot_race(
    result: RaceResult,
    title: str = "FE sim - Race positions",
) -> Axes:
    """Plot positions and AM periods from a single simulation result."""

    history = result.history
    positions_by_lap = calculate_positions(history)

    fig, ax = plt.subplots(figsize=(14, 8), facecolor=BACKGROUND)

    apply_dark_theme(ax)
    plot_attack_modes(ax, positions_by_lap, result.cars, result.race_config)
    plot_driver_lines(ax, history, positions_by_lap, result.cars)
    plot_activations(ax, positions_by_lap, result.cars)
    for index, (_, group) in enumerate(
        groupby(enumerate(result.sc_laps), key=lambda item: item[1] - item[0])
    ):
        laps = [lap for _, lap in group]
        ax.axvspan(laps[0] - 1, laps[-1], facecolor="#FFD43B", alpha=0.15,
                   edgecolor="none", linewidth=0, zorder=0,
                   label="SC" if index == 0 else "_nolegend_")
    configure_axes(ax, len(history) - 1, len(history[0]), title)
    add_legend(ax)

    fig.tight_layout()
    return ax


def calculate_positions(
    history: list[tuple[int, ...]],
) -> list[dict[int, int]]:
    """Map each car number to its position at every recorded lap."""

    return [
        {
            car_number: position
            for position, car_number in enumerate(order, start=1)
        }
        for order in history
    ]


def apply_dark_theme(ax: Axes) -> None:
    """Set background, text and border colours."""

    ax.set_facecolor(BACKGROUND)
    ax.tick_params(colors=TEXT_COLOUR)
    ax.xaxis.label.set_color(TEXT_COLOUR)
    ax.yaxis.label.set_color(TEXT_COLOUR)
    ax.title.set_color(TEXT_COLOUR)

    for spine in ax.spines.values():
        spine.set_color("#555555")


def plot_driver_lines(
    ax: Axes,
    history: list[tuple[int, ...]],
    positions_by_lap: list[dict[int, int]],
    cars: list[Car],
) -> None:
    """Draw driver lines in final classification order."""

    laps = range(len(history))
    cars_by_number = {car.car_number: car for car in cars}

    for car_number in (car.car_number for car in cars):
        car = cars_by_number[car_number]

        positions = [
            lap_positions[car_number]
            for lap_positions in positions_by_lap
        ]

        ax.plot(
            laps,
            positions,
            label=car.driver,
            color=car.colour,
            linestyle=car.line_style,
            linewidth=2,
        )


def plot_activations(
    ax: Axes,
    positions_by_lap: list[dict[int, int]],
    cars: list[Car],
) -> None:
    """Draw a pink triangle at each activation."""

    final_lap = len(positions_by_lap) - 1

    for car in cars:
        for lap in car.activation_laps:
            if not 1 <= lap <= final_lap:
                continue

            ax.scatter(
                lap,
                positions_by_lap[lap][car.car_number],
                marker="^",
                s=65,
                color=ATTACK_COLOUR,
                edgecolors=BACKGROUND,
                linewidths=0.7,
                zorder=4,
                label="_nolegend_",
            )


def plot_attack_modes(
    ax: Axes,
    positions_by_lap: list[dict[int, int]],
    cars: list[Car],
    race_config: RaceConfig,
) -> None:
    """Highlight the segments covering laps spent in Attack Mode."""

    final_lap = len(positions_by_lap) - 1

    for car in cars:
        for activation_lap in car.activation_laps:
            if not 1 <= activation_lap < final_lap:
                continue

            end_lap = min(
                activation_lap + race_config.duration,
                final_lap,
            )

            laps = range(activation_lap, end_lap + 1)
            positions = [
                positions_by_lap[lap][car.car_number]
                for lap in laps
            ]

            ax.plot(
                laps,
                positions,
                color=ATTACK_COLOUR,
                linewidth=9,
                alpha=0.5,
                solid_capstyle="butt",
                zorder=1,
                label="_nolegend_",
            )


def configure_axes(
    ax: Axes,
    total_laps: int,
    total_drivers: int,
    title: str,
) -> None:
    """Configure labels, limits, ticks and grid lines."""

    ax.set(
        title=title,
        xlabel="Lap",
        ylabel="Position",
        xlim=(0, total_laps),
        ylim=(total_drivers + 0.5, 0.5),
    )

    ax.set_yticks(range(1, total_drivers + 1))
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.grid(color="#FFFFFF", alpha=0.2, linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)


def add_legend(ax: Axes) -> None:
    """Place the legend outside the plot."""

    legend = ax.legend(
        title="Final order",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        frameon=False,
        labelcolor=TEXT_COLOUR,
    )

    legend.get_title().set_color(TEXT_COLOUR)
