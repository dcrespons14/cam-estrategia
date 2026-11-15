from dataclasses import dataclass

import pandas as pd

from ..config import RaceConfig


@dataclass(frozen=True)
class RaceResult:
    """Lap-by-lap history of a simulated race."""

    # Una fila por coche y vuelta: lap, position, driver, compound, tyre_life, pit,
    # free_lap_time, lap_time, attack, defender, probability, overtake, race_time,
    # gap_to_leader, interval. lap_time - free_lap_time es el tiempo perdido en tráfico.
    laps: pd.DataFrame
    final_order: tuple[str, ...]
    race_config: RaceConfig

    def classification(self) -> pd.DataFrame:
        """Final classification: total time, gap to the winner, stops and strategy ("S - M22 - S46")."""
        last_lap = self.laps[self.laps["lap"] == self.race_config.total_laps]
        stops = self.laps.groupby("driver")["pit"].sum().rename("stops")
        strategy = pd.Series({driver: self.strategy(driver) for driver in last_lap["driver"]}, name="strategy")
        table = last_lap[["position", "driver", "race_time", "gap_to_leader"]].join(stops, on="driver")
        return table.join(strategy, on="driver").sort_values("position").reset_index(drop=True)

    def strategy(self, driver: str) -> str:
        """Strategy of a driver: starting compound and, for every stop, the new compound and the lap."""
        rows = self.laps[self.laps["driver"] == driver].sort_values("lap")
        next_compound = rows["compound"].shift(-1)
        stops = rows[rows["pit"] & next_compound.notna()]
        return " - ".join([rows["compound"].iloc[0],
                           *(f"{next_compound[index]}{lap}" for index, lap in zip(stops.index, stops["lap"]))])

    def overtakes(self) -> pd.DataFrame:
        """Every overtake on track: lap, attacker, defender and its probability."""
        passes = self.laps[self.laps["overtake"]]
        table = passes[["lap", "driver", "defender", "probability"]].rename(columns={"driver": "attacker"})
        return table.sort_values(["lap", "probability"]).reset_index(drop=True)
