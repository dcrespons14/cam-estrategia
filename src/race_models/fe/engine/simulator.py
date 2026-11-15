from .car import Car
from ..config import RaceConfig
from .grid import create_grid
from .result import RaceResult
from .safety_car import generate_sc_laps, resolve_activations


def simulate_race(
    race_config: RaceConfig,
    seed: int | None = None,
    sc: bool = False,
) -> RaceResult:
    """
    Simulate a full race.

    Return position history, the actual cars and race configuration.

    With seed=None, sample new random activation plans on each call.
    Use an integer seed to reproduce the same race with the same configuration.
    """

    if type(sc) is not bool:
        raise ValueError("sc must be True or False.")
    grid = create_grid(
        race_config=race_config,
        seed=seed
    )

    sc_laps = generate_sc_laps(race_config.total_laps, seed) if sc else ()
    for car in grid:
        car.planned_activation_laps = car.activation_laps
        car.activation_laps = resolve_activations(
            car.activation_laps, sc_laps, race_config.total_laps, race_config.duration
        )
    history = [tuple(car.car_number for car in grid)]

    for current_lap in range(1, race_config.total_laps + 1):
        update_power_modes(grid, current_lap, race_config)
        if current_lap not in sc_laps:
            apply_activation_losses(grid, current_lap, race_config)
            apply_overtakes(grid, race_config)

        history.append(
            tuple(car.car_number for car in grid)
        )

    # Stable partition: unactivated cars go last, preserving both groups' order.
    grid.sort(key=lambda car: car.activations_used == 0)
    return RaceResult(history=history, cars=grid, race_config=race_config, sc_laps=sc_laps)


def update_power_modes(
    grid: list[Car],
    current_lap: int,
    race_config: RaceConfig
) -> None:
    """Update power modes and count activations for the current lap."""

    for car in grid:
        car.is_in_attack_mode = any(
            activation_lap < current_lap <= activation_lap + race_config.duration
            for activation_lap in car.activation_laps
        )

        car.activations_used = sum(
            activation_lap <= current_lap
            for activation_lap in car.activation_laps
        )


def apply_overtakes(
        grid: list[Car],
        race_config: RaceConfig
) -> None:
    """Resolve lap overtakes."""

    for _ in range(race_config.overtakes_per_lap):
        swap_positions = []

        for car_idx in range(1, len(grid)):
            car = grid[car_idx]
            car_ahead = grid[car_idx - 1]

            if car.is_in_attack_mode and not car_ahead.is_in_attack_mode:
                swap_positions.append(car_idx)

        for car_idx in swap_positions:
            grid[car_idx - 1], grid[car_idx] = (
                grid[car_idx],
                grid[car_idx - 1]
            )


def apply_activation_losses(
        grid: list[Car],
        current_lap: int,
        race_config: RaceConfig
) -> None:
    """Apply activation losses to cars that activate on current lap."""

    activating = {
        car.car_number
        for car in grid
        if current_lap in car.activation_laps
    }

    for _ in range(race_config.activation_loss):
        swap_positions = []

        for car_idx in range(len(grid) - 1):
            car = grid[car_idx]
            car_behind = grid[car_idx + 1]

            if (
                car.car_number in activating
                and car_behind.car_number not in activating
            ):
                swap_positions.append(car_idx)

        for car_idx in swap_positions:
            grid[car_idx], grid[car_idx + 1] = (
                grid[car_idx + 1],
                grid[car_idx]
            )
