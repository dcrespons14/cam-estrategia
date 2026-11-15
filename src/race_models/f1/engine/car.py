from dataclasses import dataclass

from .strategy import Stint


@dataclass
class Car:
    """Mutable state of a car during the race."""

    driver: str
    stints: tuple[Stint, ...]
    stint_index: int = 0     # stint actual
    tyre_life: int = 1       # vueltas con el neumático actual, esta incluida (1 = primera vuelta)
    race_time: float = 0.0   # tiempo acumulado desde la salida (s)

    @property
    def compound(self) -> str:
        return self.stints[self.stint_index][0]

    @property
    def pits_this_lap(self) -> bool:
        """True on the last lap of every stint except the final one (the in-lap)."""
        is_last_stint = self.stint_index == len(self.stints) - 1
        return not is_last_stint and self.tyre_life == self.stints[self.stint_index][1]

    def complete_lap(self, lap_time: float) -> None:
        """Add the lap time and move to the next lap (with new tyres after a stop)."""
        stops = self.pits_this_lap
        self.race_time += lap_time
        if stops:
            self.stint_index += 1
            self.tyre_life = 1
        else:
            self.tyre_life += 1
