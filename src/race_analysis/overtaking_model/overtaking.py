"""Overtaking data and logistic regression.

An *attack* is a lap that a car starts less than ``max_gap`` seconds behind the car ahead,
in green-flag conditions and with neither car entering or leaving the pits. The attack is
successful if the car behind overtakes that same car during the lap.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..ingestion.openf1 import RaceData, get
from ..tyre_deg.pace import RacePace

# Motivos de exclusión de la preparación de vueltas que no impiden un ataque: una vuelta
# lenta suele serlo, precisamente, por ir detrás de otro coche.
ATTACK_REASONS = ("", "vuelta lenta")


@dataclass(frozen=True)
class OvertakingData:
    """Overtakes, race positions and intervals of one race."""

    overtakes: pd.DataFrame
    positions: pd.DataFrame
    intervals: pd.DataFrame
    # Todos los adelantamientos registrados por OpenF1, con el motivo (`reason`) por el que
    # se usan o no en el modelo. Solo lo rellena find_overtakes.
    registered: pd.DataFrame | None = None


def download_overtaking_data(race: RaceData, cache_dir=None) -> OvertakingData:
    """Download the overtakes registered by OpenF1 in a race, with the positions and intervals."""
    tables = {name: pd.DataFrame(get(name, cache_dir, session_key=race.session_key))
              for name in ("overtakes", "position", "intervals")}
    for table in tables.values():
        if len(table):
            table["date"] = pd.to_datetime(table["date"], utc=True, format="ISO8601")
    return OvertakingData(tables["overtakes"], tables["position"], tables["intervals"])


def find_overtakes(race: RaceData, laps: pd.DataFrame, max_gap: float = 1.5, cache_dir=None) -> OvertakingData:
    """Valid on-track overtakes of a race: the ones that come from an attack situation.

    OpenF1 registers every change of position. We discard the ones at the start, in the
    pits, under a neutralisation, caused by a retirement or outside an attack situation
    (the attacker started the lap more than ``max_gap`` seconds behind, or the overtaken
    car was not the one just ahead). ``overtakes`` keeps only the valid ones, and
    ``registered`` all of them with the reason.
    """
    data = download_overtaking_data(race, cache_dir)
    attacks = pd.DataFrame(_attacks(race, laps, data, max_gap))
    registered = data.overtakes.copy()
    registered["reason"] = classify_overtakes(race, laps, data, attacks)["reason"].to_numpy() if len(registered) else []
    return OvertakingData(registered[registered["reason"] == "válido"].reset_index(drop=True),
                          data.positions, data.intervals, registered)


def lap_windows(laps: pd.DataFrame) -> pd.DataFrame:
    """Start and end time of every lap of every car (a lap ends when the next one starts)."""
    windows = laps.dropna(subset=["date_start"]).copy()
    windows["start"] = pd.to_datetime(windows["date_start"], utc=True, format="ISO8601")
    windows = windows.sort_values(["driver_number", "lap_number"])
    following = windows.groupby("driver_number")["start"].shift(-1)
    windows["end"] = following.fillna(windows["start"] + pd.to_timedelta(windows["lap_time"], unit="s"))
    return windows


def _lap_at(windows: pd.DataFrame, driver: int, moment: pd.Timestamp):
    rows = windows[(windows["driver_number"] == driver) & (windows["start"] <= moment) & (windows["end"] > moment)]
    return rows.iloc[0] if len(rows) else None


def _usable_for_attack(lap) -> bool:
    return lap is not None and lap["reason"] in ATTACK_REASONS and not lap["out_lap"] and not lap["in_lap"]


def _positions_at(positions: pd.DataFrame, moment: pd.Timestamp) -> dict[int, int]:
    """Race position of every car at a given moment (last position message before it)."""
    known = positions[positions["date"] <= moment].sort_values("date").groupby("driver_number").last()
    return known["position"].astype(int).to_dict()


def _attacks(race: RaceData, laps: pd.DataFrame, data: OvertakingData, max_gap: float) -> list[dict]:
    """Attack situations of a race, with the tyres of both cars and the outcome (no pace model needed)."""
    windows = lap_windows(laps)
    last_lap = windows.groupby("driver_number")["lap_number"].max()
    intervals = data.intervals.dropna(subset=["interval"]).sort_values("date")
    intervals = intervals[pd.to_numeric(intervals["interval"], errors="coerce").notna()]
    rows = []
    for attacker_lap in windows.itertuples():
        attacker_row = windows.loc[attacker_lap.Index]
        if not _usable_for_attack(attacker_row):
            continue
        moment = attacker_lap.start
        gaps = intervals[(intervals["driver_number"] == attacker_lap.driver_number)
                         & (intervals["date"] <= moment) & (intervals["date"] > moment - pd.Timedelta(seconds=30))]
        if gaps.empty or float(gaps["interval"].iloc[-1]) > max_gap:
            continue
        order = _positions_at(data.positions, moment)
        position = order.get(attacker_lap.driver_number)
        defenders = [driver for driver, value in order.items() if value == (position or 0) - 1]
        if not defenders:
            continue
        defender = defenders[0]
        defender_lap = _lap_at(windows, defender, moment)
        # El defensor no puede estar entrando o saliendo de boxes ni a punto de abandonar.
        if not _usable_for_attack(defender_lap):
            continue
        if last_lap[defender] < race.total_laps - 1 and defender_lap["lap_number"] >= last_lap[defender] - 1:
            continue
        passes = data.overtakes[(data.overtakes["overtaking_driver_number"] == attacker_lap.driver_number)
                                & (data.overtakes["overtaken_driver_number"] == defender)
                                & (data.overtakes["date"] >= moment) & (data.overtakes["date"] < attacker_lap.end)]
        rows.append({
            "year": race.year, "lap_number": attacker_lap.lap_number,
            "attacker": attacker_lap.driver_number, "defender": defender,
            "gap": float(gaps["interval"].iloc[-1]),
            "attacker_compound": attacker_lap.compound, "defender_compound": defender_lap["compound"],
            "attacker_tyre_life": attacker_lap.tyre_life, "defender_tyre_life": defender_lap["tyre_life"],
            # Positivo: el neumático del atacante es mejor.
            "delta_tyre_life": defender_lap["tyre_life"] - attacker_lap.tyre_life,
            "overtake": len(passes) > 0,
        })
    return rows


def attack_situations(race: RaceData, laps: pd.DataFrame, pace: RacePace, data: OvertakingData,
                      max_gap: float = 1.5) -> pd.DataFrame:
    """One row per attack, with tyre and theoretical pace differences and the outcome."""
    attacks = pd.DataFrame(_attacks(race, laps, data, max_gap))
    if attacks.empty:
        return attacks
    attacker_time = pace.predict(attacks["attacker"], attacks["attacker_compound"], attacks["attacker_tyre_life"])
    defender_time = pace.predict(attacks["defender"], attacks["defender_compound"], attacks["defender_tyre_life"])
    # Positivo: el coche del atacante es más rápido, en teoría.
    attacks.insert(attacks.columns.get_loc("overtake"), "delta_pace", defender_time - attacker_time)
    return attacks.dropna(subset=["delta_pace"]).reset_index(drop=True)


def classify_overtakes(race: RaceData, laps: pd.DataFrame, data: OvertakingData,
                       attacks: pd.DataFrame) -> pd.DataFrame:
    """Every OpenF1 overtake with the reason why it is (or is not) used in the model."""
    windows = lap_windows(laps)
    last_lap = windows.groupby("driver_number")["lap_number"].max()
    successful = set(zip(attacks.loc[attacks["overtake"], "lap_number"], attacks.loc[attacks["overtake"], "attacker"],
                         attacks.loc[attacks["overtake"], "defender"])) if len(attacks) else set()
    rows = []
    for overtake in data.overtakes.itertuples():
        attacker = _lap_at(windows, overtake.overtaking_driver_number, overtake.date)
        defender = _lap_at(windows, overtake.overtaken_driver_number, overtake.date)
        if attacker is None or defender is None:
            reason = "sin vuelta asociada"
        elif attacker["lap_number"] <= 1:
            reason = "salida"
        elif attacker["in_lap"] or attacker["out_lap"] or defender["in_lap"] or defender["out_lap"]:
            reason = "boxes"
        elif attacker["reason"] in ("neutralización", "relanzamiento") or defender["reason"] in ("neutralización", "relanzamiento"):
            reason = "neutralización"
        elif (last_lap[overtake.overtaken_driver_number] < race.total_laps - 1
              and defender["lap_number"] >= last_lap[overtake.overtaken_driver_number] - 1):
            reason = "abandono"
        elif (attacker["lap_number"], overtake.overtaking_driver_number, overtake.overtaken_driver_number) in successful:
            reason = "válido"
        else:
            reason = "fuera de una situación de ataque"
        rows.append({"year": race.year, "reason": reason})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class LogisticFit:
    """P(overtake) = 1 / (1 + exp(-(intercept + slope * x)))."""

    intercept: float
    slope: float
    samples: int
    log_loss: float

    def probability(self, x) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.intercept + self.slope * np.asarray(x, dtype=float))))

    def x_for(self, probability: float) -> float:
        """Value of x that gives a certain probability (e.g. 0.5)."""
        return (np.log(probability / (1 - probability)) - self.intercept) / self.slope


def fit_logistic(x, y, iterations: int = 50) -> LogisticFit:
    """Logistic regression with one variable, fitted by maximum likelihood (Newton's method)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones_like(x), x])
    beta = np.zeros(2)
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-design @ beta))
        gradient = design.T @ (y - p)
        hessian = design.T @ (design * (p * (1 - p))[:, None])
        step = np.linalg.solve(hessian, gradient)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = np.clip(1 / (1 + np.exp(-design @ beta)), 1e-12, 1 - 1e-12)
    loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return LogisticFit(intercept=float(beta[0]), slope=float(beta[1]), samples=len(x), log_loss=loss)


def binned_rates(x, y, bins) -> pd.DataFrame:
    """Observed overtaking rate in each interval of x, with the number of attacks."""
    frame = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)})
    frame["bin"] = pd.cut(frame["x"], bins)
    table = frame.groupby("bin", observed=True).agg(x=("x", "mean"), rate=("y", "mean"), attacks=("y", "size"))
    return table.reset_index()
