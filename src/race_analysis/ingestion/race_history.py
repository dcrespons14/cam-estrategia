"""Lap-by-lap history of a real race, in the same format as a simulated race.

With it, the plots of the race model (race_models.f1.analysis.race_plots) also work with
the real race, so the simulation and the real thing can be compared side by side.
"""
import numpy as np
import pandas as pd

from race_models.f1.config import RaceConfig
from race_models.f1.engine.result import RaceResult

from .openf1 import RaceData

# Nombres de los compuestos en OpenF1 -> nombres cortos del modelo de carrera.
COMPOUND_NAMES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H", "INTERMEDIATE": "I", "WET": "W"}


def _tyres_by_lap(stints: pd.DataFrame) -> pd.DataFrame:
    """Compound, tyre life and pit stop of every lap of every car, from the OpenF1 stints."""
    rows = []
    for _, driver in stints.sort_values("stint_number").groupby("driver_number"):
        last_stint = driver["stint_number"].max()
        for stint in driver.itertuples():
            for lap in range(int(stint.lap_start), int(stint.lap_end) + 1):
                rows.append({
                    "driver_number": stint.driver_number, "lap": lap,
                    "compound": COMPOUND_NAMES.get(stint.compound, stint.compound),
                    "tyre_life": int(stint.tyre_age_at_start) + lap - int(stint.lap_start) + 1,
                    # Para en la última vuelta de cada stint, salvo en el último.
                    "pit": lap == stint.lap_end and stint.stint_number != last_stint,
                })
    return pd.DataFrame(rows)


def neutralisations(race_control: pd.DataFrame) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Leader laps with Safety Car and with VSC, from the race control messages."""
    laps = {"SC": set(), "VSC": set()}
    current, start = None, None
    messages = race_control.dropna(subset=["lap_number"]).sort_values("date") if len(race_control) else race_control
    for message, lap in zip(messages.get("message", []), messages.get("lap_number", [])):
        text, lap = str(message).upper(), int(lap)
        if current is None and "SAFETY CAR DEPLOYED" in text:
            current, start = ("VSC" if "VIRTUAL" in text else "SC"), lap
        elif current is not None and ("SAFETY CAR IN THIS LAP" in text or "VIRTUAL SAFETY CAR ENDING" in text):
            laps[current].update(range(start, lap + 1))
            current = None
    if current is not None and len(messages):
        laps[current].update(range(start, int(messages["lap_number"].max()) + 1))
    return tuple(sorted(laps["SC"])), tuple(sorted(laps["VSC"]))


def real_race_result(race: RaceData, positions: pd.DataFrame, acronyms: dict[int, str],
                     attacks: pd.DataFrame | None = None) -> RaceResult:
    """RaceResult of a real race.

    ``positions`` is the OpenF1 position table (OvertakingData.positions), used for the
    starting grid. ``attacks`` (from attack_situations) marks the valid overtakes on track.
    Real laps have no free lap time, so free_lap_time is NaN and plot_time_lost does not apply.
    The extra column ``neutralisation`` ('SC', 'VSC' or '') lets the plots shade those laps.
    """
    laps = race.laps.dropna(subset=["date_start"]).copy()
    laps["start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    laps = laps.sort_values(["driver_number", "lap_number"])
    # Una vuelta termina cuando empieza la siguiente; la última, al sumar su duración.
    end = laps.groupby("driver_number")["start"].shift(-1)
    end = end.fillna(laps["start"] + pd.to_timedelta(laps["lap_duration"], unit="s"))
    laps["race_time"] = (end - laps["start"].min()).dt.total_seconds()
    laps = laps.dropna(subset=["race_time"]).rename(columns={"lap_number": "lap"})
    laps["lap_time"] = laps.groupby("driver_number")["race_time"].diff().fillna(laps["race_time"])

    laps = laps.merge(_tyres_by_lap(race.stints), on=["driver_number", "lap"], how="left")
    laps["pit"] = laps["pit"].fillna(False).astype(bool)
    laps["driver"] = laps["driver_number"].map(acronyms)

    passes = set()
    if attacks is not None and len(attacks):
        valid = attacks[attacks["overtake"]]
        passes = set(zip(valid["lap_number"], valid["attacker"]))
    laps["overtake"] = [(lap, number) in passes for lap, number in zip(laps["lap"], laps["driver_number"])]
    laps["attack"] = False
    laps["defender"] = None
    laps["probability"] = np.nan
    laps["free_lap_time"] = np.nan
    # Vueltas con Safety Car o VSC, para marcarlas en las gráficas.
    sc_laps, vsc_laps = neutralisations(race.race_control)
    laps["neutralisation"] = ["SC" if lap in sc_laps else "VSC" if lap in vsc_laps else "" for lap in laps["lap"]]

    # Posición, diferencia con el líder e intervalo al terminar cada vuelta.
    laps = laps.sort_values(["lap", "race_time"])
    laps["position"] = laps.groupby("lap").cumcount() + 1
    laps["gap_to_leader"] = laps["race_time"] - laps.groupby("lap")["race_time"].transform("min")
    laps["interval"] = laps.groupby("lap")["race_time"].diff().fillna(0.0)

    columns = ["lap", "position", "driver", "compound", "tyre_life", "pit", "neutralisation", "free_lap_time", "lap_time",
               "attack", "defender", "probability", "overtake", "race_time", "gap_to_leader", "interval"]
    laps = laps[columns].reset_index(drop=True)

    # Orden final: más vueltas primero y, con las mismas vueltas, menos tiempo.
    last = laps.sort_values("lap").groupby("driver").last()
    final_order = tuple(last.sort_values(["lap", "race_time"], ascending=[False, True]).index)
    first_positions = positions.sort_values("date").groupby("driver_number").first().sort_values("position")
    grid = tuple(acronyms[number] for number in first_positions.index if acronyms.get(number) in final_order)
    return RaceResult(laps=laps, final_order=final_order,
                      race_config=RaceConfig(total_laps=race.total_laps, grid=grid))
