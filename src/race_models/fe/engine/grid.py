from dataclasses import replace
from random import Random

from .car import Car
from ..config import GRID, RaceConfig


def create_grid(
    race_config: RaceConfig,
    seed: int | None = None,
) -> list[Car]:
    """Copy the starting grid and assign activation plans."""

    fixed_plans = (
        {} if race_config.fixed_activations is None
        else race_config.fixed_activations
    )

    validate_grid_inputs(race_config, fixed_plans)

    rng = Random(seed)
    grid = []

    for car in GRID:
        if car.car_number in fixed_plans:
            plan = fixed_plans[car.car_number]
        else:
            plan = generate_activation_plan(race_config, rng)

        grid.append(
            replace(
                car,
                activation_laps=tuple(plan),
                activations_used=0,
                is_in_attack_mode=False,
            )
        )

    return grid


def validate_grid_inputs(
    race_config: RaceConfig,
    fixed_plans: dict[int, tuple[int, ...]],
) -> None:
    """Validate grid configuration and fixed activation plans."""

    if race_config.total_drivers != len(GRID):
        raise ValueError("Driver count must match the configured grid.")

    car_numbers = {car.car_number for car in GRID}

    if len(car_numbers) != len(GRID):
        raise ValueError("Car numbers must be unique.")

    if not set(fixed_plans).issubset(car_numbers):
        raise ValueError("Unknown car number in fixed activations.")

    count = race_config.activations
    duration = race_config.duration

    if type(count) is not int or count < 1:
        raise ValueError("Activation count must be a positive integer.")

    if type(duration) is not int or duration < 1:
        raise ValueError("Duration must be a positive integer.")

    sampling_end = race_config.total_laps - duration * (count - 1)
    if len(fixed_plans) < len(GRID):
        sampling_end -= duration

    if sampling_end - 2 < count:
        raise ValueError("Not enough laps for the requested activations.")

    for plan in fixed_plans.values():
        validate_activation_plan(plan, race_config)


def validate_activation_plan(
    plan: tuple[int, ...],
    race_config: RaceConfig,
) -> None:
    """Check activation count, lap range and spacing."""

    if len(plan) != race_config.activations:
        raise ValueError("Incorrect number of activations.")

    if any(
        type(lap) is not int or not 3 <= lap <= race_config.total_laps
        for lap in plan
    ):
        raise ValueError(
            "Activation laps must be integers from 3 to the final lap."
        )

    if any(
        following - previous <= race_config.duration
        for previous, following in zip(plan, plan[1:])
    ):
        raise ValueError(
            "Activations must be ordered and cannot overlap."
        )


def generate_activation_plan(
    race_config: RaceConfig,
    rng: Random,
) -> tuple[int, ...]:
    """Sample plans from lap 3, leaving time to complete every activation."""

    sampling_end = (
        race_config.total_laps
        - race_config.duration * race_config.activations
    )

    sampled_laps = sorted(
        rng.sample(
            range(3, sampling_end + 1),
            race_config.activations,
        )
    )

    return tuple(
        lap + index * race_config.duration
        for index, lap in enumerate(sampled_laps)
    )
