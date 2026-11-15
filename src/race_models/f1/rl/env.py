"""
Race environment for reinforcement learning: one driver decides its strategy stint by stint.

The other drivers keep a fixed strategy, as in `simulate_race`. The learning driver decides
at the start and at every stop. Every action is a stint, (compound, laps), the same as in
the strategies of `simulate_race`: ("H", 30) puts on hards and stops after 30 laps.
The reward comes at the chequered flag: the F1 points of the final position, or
`NO_TWO_COMPOUNDS_PENALTY` if the car has not used two compounds, as the rules require.
"""
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..config import RaceConfig
from ..models import RaceModel
from ..engine.car import Car
from ..engine.result import RaceResult
from ..engine.simulator import create_cars, simulate_lap
from ..engine.strategy import Stint

# Puntos de la F1 para los diez primeros.
POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}
NO_TWO_COMPOUNDS_PENALTY = -25.0  # recompensa si no usa dos compuestos (descalificación)


class State(NamedTuple):
    """
    What the learning driver knows when it decides. It is the key of the Q table.

    The stops matter: reaching lap 42 after one stop or after two is not the same race,
    because every stop costs ~20 s. Without them, the agent mixes up both situations.
    """

    lap: int                     # primera vuelta del stint que va a decidir (1 en la salida)
    compounds_used: str          # compuestos usados hasta ahora, p. ej. "HS" ("" en la salida)
    stops: int = 0               # paradas hechas hasta ahora
    position: int | None = None  # posición al salir de boxes (solo con position_in_state)

    def __repr__(self) -> str:
        # Sin position_in_state la posición siempre es None: no se imprime.
        text = f"State(lap={self.lap}, compounds_used={self.compounds_used!r}, stops={self.stops}"
        return text + (f", position={self.position})" if self.position is not None else ")")


@dataclass
class DecidingCar(Car):
    """Car whose stints are decided during the race instead of being fixed at the start."""

    current_compound: str = ""
    stopping: bool = False       # para al final de esta vuelta

    @property
    def compound(self) -> str:
        return self.current_compound

    @property
    def pits_this_lap(self) -> bool:
        return self.stopping

    def complete_lap(self, lap_time: float) -> None:
        self.race_time += lap_time
        if self.stopping:
            self.stopping = False
            self.tyre_life = 1   # el compuesto nuevo lo decide el agente en la parada
        else:
            self.tyre_life += 1


class StrategyEnv:
    """
    A race where `driver` learns its strategy and the rest keep theirs from `strategies`.

    Rules for the actions: every stint lasts at least `min_stint` laps, and there are at
    most `max_stops` stops. The two compounds are not forced: the agent has to learn them
    from the penalty. The state is the lap, the compounds used and the stops made.
    With position_in_state=True, the state also has the position of the
    car when it leaves the pits, so the agent can choose the next stint depending on it.

    Use: `state = env.reset(seed)`, then `state, reward, done = env.step(action)` with one of
    `env.legal_actions()` until `done`. `env.result()` gives the whole race (RaceResult).
    """

    def __init__(
        self,
        race_config: RaceConfig,
        strategies: dict[str, list[Stint]],
        driver: str,
        min_stint: int = 5,
        max_stops: int = 3,
        position_in_state: bool = False,
    ):
        if driver not in race_config.grid:
            raise ValueError(f"{driver} no está en la parrilla.")
        self.race_config = race_config
        self.driver = driver
        self.min_stint = min_stint
        self.max_stops = max_stops
        self.position_in_state = position_in_state
        self.model = RaceModel(base_pace=race_config.base_pace, tyre_deg=race_config.tyre_deg,
                               overtaking_lr=race_config.overtaking_lr)
        self.compounds = tuple(race_config.tyre_deg)
        # Estrategia provisional para el piloto que aprende: solo sirve para crear los coches.
        placeholder = [(self.compounds[0], race_config.total_laps - 1), (self.compounds[1], 1)]
        self.rival_strategies = {**strategies, driver: strategies.get(driver, placeholder)}
        # Tiempos de vuelta precalculados: el modelo no cambia y así cada carrera va más rápida.
        laps = race_config.total_laps
        self.lap_times = {
            (name, compound): self.model.stint_lap_times(name, compound, laps).tolist()
            for name in race_config.grid for compound in self.compounds
        }
        self.reset()

    def reset(self, seed: int | None = None) -> State:
        """Start a new race. The first action is the first stint."""
        self.rng = np.random.default_rng(seed)
        self.cars = create_cars(self.model, self.race_config, self.rival_strategies)
        index = next(i for i, car in enumerate(self.cars) if car.driver == self.driver)
        self.car = DecidingCar(driver=self.driver, stints=(), race_time=self.cars[index].race_time)
        self.cars[index] = self.car
        self.lap = 1           # siguiente vuelta que se va a correr
        self.stints = []       # stints ya decididos
        self.rows = []
        self.done = False
        return self.state()

    def state(self) -> State:
        position = self.position() if self.position_in_state and self.stints else None
        used = "".join(sorted({compound for compound, _ in self.stints}, key="SMH".find))
        stops = len(self.stints) - self.done  # al acabar la carrera, el último stint no acaba en parada
        return State(self.lap, used, stops, position)

    def legal_actions(self) -> list[Stint]:
        """Stints allowed now: every compound, with any length that follows the rules."""
        if self.done:
            return []
        laps_left = self.race_config.total_laps - self.lap + 1  # vueltas que quedan, esta incluida
        lengths = [laps_left]  # hasta el final
        if len(self.stints) < self.max_stops:
            # Parar después: el stint siguiente también tiene que tener min_stint vueltas.
            lengths = [*range(self.min_stint, laps_left - self.min_stint + 1), laps_left]
        return [(compound, laps) for compound in self.compounds for laps in lengths]

    def step(self, action: Stint) -> tuple[State, float, bool]:
        """Run the stint of the action. Returns (new state, reward, race finished)."""
        if action not in self.legal_actions():
            raise ValueError(f"Stint no permitido en la vuelta {self.lap}: {action}.")
        compound, laps = action
        self.stints.append(action)
        self.car.current_compound = compound
        last_lap = self.lap + laps - 1
        for current_lap in range(self.lap, last_lap + 1):
            # En la última vuelta del stint entra en boxes, salvo que sea el final de la carrera.
            self.car.stopping = current_lap == last_lap and last_lap < self.race_config.total_laps
            pace = {car.driver: self.lap_times[car.driver, car.compound][car.tyre_life - 1] for car in self.cars}
            self.rows.extend(simulate_lap(self.cars, current_lap, self.race_config, self.model, self.rng, pace))
        self.lap = last_lap + 1

        if self.lap > self.race_config.total_laps:
            self.done = True
            return self.state(), self.final_reward(), True
        return self.state(), 0.0, False

    def run_strategy(self, stints: list[Stint], seed: int | None = None) -> float:
        """Run a whole race with fixed stints, e.g. [("S", 24), ("M", 23), ("S", 24)]. Returns the reward."""
        self.reset(seed)
        reward = 0.0
        for stint in stints:
            _, reward, _ = self.step(stint)
        if not self.done:
            raise ValueError(f"Los stints suman {self.lap - 1} vueltas y la carrera tiene {self.race_config.total_laps}.")
        return reward

    def position(self) -> int:
        return 1 + sum(car.race_time < self.car.race_time for car in self.cars)

    def final_reward(self) -> float:
        """Points of the final position, or the penalty without two compounds."""
        if len({compound for compound, _ in self.stints}) < 2:
            return NO_TWO_COMPOUNDS_PENALTY
        return float(POINTS.get(self.position(), 0))

    def strategy_name(self) -> str:
        """Strategy of the learning driver so far, written as "S - M24 - S47"."""
        names, lap = [], 0
        for index, (compound, laps) in enumerate(self.stints):
            names.append(compound if index == 0 else f"{compound}{lap}")
            lap += laps
        return " - ".join(names)

    def result(self) -> RaceResult:
        """The race simulated so far, with the same tables and plots as `simulate_race`."""
        order = sorted(self.cars, key=lambda car: car.race_time)
        return RaceResult(laps=pd.DataFrame(self.rows), final_order=tuple(car.driver for car in order),
                          race_config=self.race_config)
