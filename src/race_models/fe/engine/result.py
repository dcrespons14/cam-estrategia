from dataclasses import dataclass

from .car import Car
from ..config import RaceConfig


@dataclass
class RaceResult:
    """Position history, final car states and configuration of one race.

    History includes the starting grid at index zero. Cars retain the
    activation plans used in this race and are ordered by final position.
    """

    history: list[tuple[int, ...]]
    cars: list[Car]
    race_config: RaceConfig
    sc_laps: tuple[int, ...] = ()

    @property
    def final_order(self) -> tuple[int, ...]:
        """Classification after penalties; history retains the on-track order."""
        return tuple(car.car_number for car in self.cars)
