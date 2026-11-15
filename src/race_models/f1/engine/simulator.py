import numpy as np
import pandas as pd

from ..config import RaceConfig
from ..models import RaceModel
from .car import Car
from .overtaking import resolve_lap
from .result import RaceResult
from .strategy import Stint, Stop, stints_from_stops, validate_strategy


def simulate_race(
    race_config: RaceConfig,
    strategies: dict[str, list[Stint]],
    seed: int | None = None,
) -> RaceResult:
    """
    Simulate a full race lap by lap.

    Every car runs at its own theoretical pace (base pace + tyre degradation) and loses
    `pit_loss` seconds on the last lap of every stint except the final one. A car that
    catches the car ahead attacks it and the overtaking model decides whether it gets
    past; if not, it is held up behind (see `resolve_lap`). The three models come from
    `race_config` (base_pace, tyre_deg and overtaking_lr).

    With seed=None, every call gives a different race.
    Use an integer seed to reproduce the same race with the same configuration.
    """

    model = RaceModel(base_pace=race_config.base_pace, tyre_deg=race_config.tyre_deg,
                      overtaking_lr=race_config.overtaking_lr)
    rng = np.random.default_rng(seed)
    cars = create_cars(model, race_config, strategies)
    rows = []

    for current_lap in range(1, race_config.total_laps + 1):
        rows.extend(simulate_lap(cars, current_lap, race_config, model, rng))

    cars.sort(key=lambda car: car.race_time)
    return RaceResult(
        laps=pd.DataFrame(rows),
        final_order=tuple(car.driver for car in cars),
        race_config=race_config,
    )


def simulate_lap(
    cars: list[Car],
    current_lap: int,
    race_config: RaceConfig,
    model: RaceModel,
    rng: np.random.Generator,
    pace: dict[str, float] | None = None,
) -> list[dict]:
    """
    Simulate one lap: the cars complete it and the rows of the lap come back in race order.

    `cars` is sorted by race time at the start of the lap. `pace` is the theoretical lap time
    of every car; if it is not given, it comes from the model.
    """

    cars.sort(key=lambda car: car.race_time)  # orden al empezar la vuelta
    if pace is None:
        pace = {car.driver: float(model.lap_time(car.driver, car.compound, car.tyre_life)) for car in cars}
    pitting = {car.driver: car.pits_this_lap for car in cars}
    outcomes = resolve_lap(cars, pace, pitting, current_lap, race_config, model, rng)

    lap_rows = []
    for car in cars:
        outcome = outcomes[car.driver]
        lap_rows.append({
            "lap": current_lap, "driver": car.driver, "compound": car.compound,
            "tyre_life": car.tyre_life, "pit": pitting[car.driver],
            "free_lap_time": outcome.free_lap_time, "lap_time": outcome.lap_time,
            "attack": outcome.attack, "defender": outcome.defender,
            "probability": outcome.probability, "overtake": outcome.overtake,
        })
        car.complete_lap(outcome.lap_time)
        lap_rows[-1]["race_time"] = car.race_time

    return classify_lap(lap_rows)


def simulate_strategy(
    race_config: RaceConfig,
    strategies: dict[str, list[Stint]],
    driver: str,
    starting_tyre: str,
    stops: list[Stop],
    seed: int | None = 42,
) -> RaceResult:
    """
    Simulate a race changing only the strategy of one driver.

    The other drivers keep their strategy from `strategies`. The new strategy is the
    starting compound and the stops: starting_tyre="S", stops=[("M", 24)] starts on softs
    and puts on mediums at the stop on lap 24.
    """

    stints = stints_from_stops(starting_tyre, stops, race_config.total_laps)
    return simulate_race(race_config, {**strategies, driver: stints}, seed=seed)


def create_cars(
    model: RaceModel,
    race_config: RaceConfig,
    strategies: dict[str, list[Stint]],
) -> list[Car]:
    """Cars in grid order, each one starting `start_gap` seconds behind the car ahead."""

    unknown = [driver for driver in strategies if driver not in race_config.grid]
    if unknown:
        raise ValueError(f"Estrategias de pilotos que no están en la parrilla: {', '.join(unknown)}.")
    missing = [driver for driver in race_config.grid if driver not in strategies]
    if missing:
        raise ValueError(f"Faltan las estrategias de: {', '.join(missing)}.")

    cars = []
    for grid_position, driver in enumerate(race_config.grid):
        if driver not in model.base_pace:
            raise ValueError(f"{driver} está en la parrilla pero no tiene ritmo base.")
        stints = tuple(strategies[driver])
        validate_strategy(driver, stints, race_config.total_laps, model.tyre_deg)
        cars.append(Car(driver=driver, stints=stints, race_time=grid_position * race_config.start_gap))
    return cars


def classify_lap(lap_rows: list[dict]) -> list[dict]:
    """Sort the cars by race time and add position, gap to the leader and interval."""

    ordered = sorted(lap_rows, key=lambda row: row["race_time"])
    leader_time = ordered[0]["race_time"]
    for position, row in enumerate(ordered, start=1):
        row["position"] = position
        row["gap_to_leader"] = row["race_time"] - leader_time
        row["interval"] = row["race_time"] - ordered[position - 2]["race_time"] if position > 1 else 0.0
    return ordered
