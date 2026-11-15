"""Interaction between cars during one lap: attacks, overtakes and being held up."""
from dataclasses import dataclass

import numpy as np

from ..config import RaceConfig
from ..models import RaceModel
from .car import Car


@dataclass
class LapOutcome:
    """What happened to one car on one lap."""

    free_lap_time: float                # tiempo con pista libre (ritmo + degradación + boxes)
    lap_time: float                     # tiempo real, tras atascos y adelantamientos
    attack: bool = False                # empezó la vuelta a menos de attack_gap del de delante
    defender: str | None = None         # coche atacado
    probability: float = float("nan")   # probabilidad de adelantar según el modelo
    overtake: bool = False              # el ataque terminó en adelantamiento


def resolve_lap(
    cars: list[Car],
    pace: dict[str, float],
    pitting: dict[str, bool],
    current_lap: int,
    race_config: RaceConfig,
    model: RaceModel,
    rng: np.random.Generator,
) -> dict[str, LapOutcome]:
    """
    Resolve one lap, from the leader backwards.

    `cars` is the order at the start of the lap and `pace` the theoretical lap time of each
    car (base pace + tyre degradation, without the pit stop).

    - A car that stops this lap goes through the pit lane: it does not attack and nobody
      attacks it.
    - Any other car starting less than `attack_gap` behind the car ahead attacks it (except
      on lap 1). The overtake is drawn with the probability of the overtaking model.
    - A car can never get closer than `min_gap` to the car ahead without overtaking it:
      if it is faster, it is held up behind.
    """

    outcomes = {}
    finish = {}       # piloto -> tiempo acumulado al terminar la vuelta
    on_track = []     # coches ya resueltos que no paran (orden de llegada)

    for car in cars:
        free_lap_time = pace[car.driver] + (race_config.pit_loss if pitting[car.driver] else 0.0)
        outcome = LapOutcome(free_lap_time=free_lap_time, lap_time=free_lap_time)
        outcomes[car.driver] = outcome
        free_finish = car.race_time + free_lap_time

        if pitting[car.driver] or not on_track:
            finish[car.driver] = free_finish
            if not pitting[car.driver]:
                on_track.append(car)
            continue

        # El defensor es el coche que termina la vuelta justo delante.
        on_track.sort(key=lambda other: finish[other.driver])
        defender = on_track[-1]
        gap = car.race_time - defender.race_time

        if current_lap > 1 and gap < race_config.attack_gap:
            outcome.attack = True
            outcome.defender = defender.driver
            # Positiva si el atacante es más rápido: la misma variable que en el modelo de 4.3.
            delta_pace = pace[defender.driver] - pace[car.driver]
            outcome.probability = float(model.overtaking_probability(delta_pace))
            outcome.overtake = bool(rng.random() < outcome.probability)

        if outcome.overtake:
            # Un solo adelantamiento por vuelta: el atacante tampoco puede pasar al siguiente.
            ahead = finish[on_track[-2].driver] + race_config.min_gap if len(on_track) > 1 else -np.inf
            finish[car.driver] = max(free_finish, ahead)
            # El adelantado pierde el tiempo necesario para quedar detrás.
            finish[defender.driver] = max(finish[defender.driver], finish[car.driver] + race_config.min_gap)
            outcomes[defender.driver].lap_time = finish[defender.driver] - defender.race_time
        else:
            # Sin adelantar, no puede acercarse más de min_gap al de delante.
            finish[car.driver] = max(free_finish, finish[defender.driver] + race_config.min_gap)

        outcome.lap_time = finish[car.driver] - car.race_time
        on_track.append(car)

    return outcomes
