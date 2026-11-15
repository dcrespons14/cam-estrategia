"""Theoretical race pace of every car: base pace + compound offset + tyre degradation.

For one race, every valid lap is explained as

    fuel-corrected lap time = base pace of the car + compound offset + f_compound(tyre life)

The base pace is the car's own pace in that race (car, driver and set-up together), so
two cars can be compared at any lap even if they are on different tyres. The degradation
f of each compound can be any of the models of degradation.py: linear, polynomial or
phases. With the linear model, f = slope * (tyre life - 1).

Several editions of the same race can be fitted together (fit_pooled_race_pace): one base
pace per car and year, the same tyres every year and a track evolution term per year.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .degradation import DegradationFit, basis, describe, fit, usable_laps

# Compuesto de referencia: su diferencia es 0 y los demás se miden respecto a él.
REFERENCE_COMPOUND = "MEDIUM"


@dataclass(frozen=True)
class RacePace:
    """Fitted pace model of one race."""

    year: int
    base_pace: dict[int, float]        # piloto -> tiempo por vuelta con el compuesto de referencia nuevo (s)
    compound_offset: dict[str, float]  # compuesto -> diferencia respecto al de referencia (s)
    degradation: dict[str, float]      # compuesto -> pendiente del término lineal (s/vuelta)
    rmse: float
    # Evolución de la pista (s por vuelta de carrera, además del combustible). Es igual para
    # todos los coches en la misma vuelta, así que no cambia las diferencias entre ellos y no
    # entra en predict.
    track_evolution: float = 0.0
    # Forma de la degradación de cada compuesto (lineal, polinómica o por fases). Si está
    # vacía, la degradación es lineal con la pendiente de `degradation`.
    tyre_shapes: dict[str, DegradationFit] = field(default_factory=dict)

    def tyre_delta(self, compound: str, tyre_life) -> np.ndarray:
        """Time of a compound with respect to a new tyre of the reference compound (s)."""
        life = np.atleast_1d(np.asarray(tyre_life, dtype=float))
        shape = self.tyre_shapes.get(compound)
        loss = shape.delta(life) if shape is not None else self.degradation[compound] * (life - 1)
        return self.compound_offset[compound] + loss

    def tyre_curves(self) -> dict:
        """One function of the tyre life per compound (from softest to hardest), for plotting the tyre model."""
        order = ["SOFT", "MEDIUM", "HARD"]
        compounds = sorted(self.compound_offset, key=lambda name: order.index(name) if name in order else len(order))
        return {compound: (lambda life, compound=compound: self.tyre_delta(compound, life)) for compound in compounds}

    def predict(self, driver_number, compound, tyre_life) -> np.ndarray:
        """Theoretical fuel-corrected lap time (NaN for unknown drivers or compounds)."""
        drivers = pd.Series(np.atleast_1d(driver_number))
        compounds = np.atleast_1d(np.asarray(compound, dtype=object))
        life = np.atleast_1d(np.asarray(tyre_life, dtype=float))
        life = np.broadcast_to(life, compounds.shape) if life.size == 1 else life
        tyres = np.full(len(compounds), np.nan)
        for name in set(compounds):
            if name in self.compound_offset:
                rows = compounds == name
                tyres[rows] = self.tyre_delta(name, life[rows])
        return drivers.map(self.base_pace).to_numpy(dtype=float) + tyres


def _fit_pace(data: pd.DataFrame, track_evolution: bool = False, model: str = "lineal", degree: int = 2,
              breakpoints: dict | None = None):
    """Least squares with one base pace per (year, driver) and tyre parameters shared by all laps.

    With ``track_evolution``, each year also gets a slope per race lap. Without it, the
    track getting faster (or slower) is wrongly credited to the compounds used late in the race.
    """
    breakpoints = breakpoints or {}
    cars = sorted(set(zip(data["year"], data["driver_number"])))
    car_of_lap = list(zip(data["year"], data["driver_number"]))
    compounds = sorted(data["compound"].unique())
    others = [name for name in compounds if name != REFERENCE_COMPOUND]
    years = sorted(data["year"].unique()) if track_evolution else []
    life = data["tyre_life"].to_numpy(dtype=float)
    lap = data["lap_number"].to_numpy(dtype=float)
    # Columnas: un nivel por piloto (y año), una diferencia por compuesto (salvo el de
    # referencia), la forma de la degradación de cada compuesto (una columna por coeficiente)
    # y, si se pide, una pendiente por vuelta de carrera para cada año (evolución de la pista).
    columns = [np.array([lap_car == car for lap_car in car_of_lap], dtype=float) for car in cars]
    columns += [(data["compound"] == name).to_numpy(dtype=float) for name in others]
    shape_sizes = []
    for name in compounds:
        shape = basis(model, life, degree, breakpoints.get(name)) * (data["compound"] == name).to_numpy()[:, None]
        columns += list(shape.T)
        shape_sizes.append(shape.shape[1])
    columns += [(data["year"] == year).to_numpy(dtype=float) * lap for year in years]
    design = np.column_stack(columns)
    target = data["fuel_corrected"].to_numpy()
    solution, *_ = np.linalg.lstsq(design, target, rcond=None)
    residuals = target - design @ solution
    values = iter(solution)
    base = {(int(year), int(driver)): float(next(values)) for year, driver in cars}
    offsets = {REFERENCE_COMPOUND: 0.0, **{name: float(next(values)) for name in others}}
    coefficients = {name: tuple(float(next(values)) for _ in range(size)) for name, size in zip(compounds, shape_sizes)}
    evolution = {int(year): float(next(values)) for year in years}
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    shapes = {}
    for name in compounds:
        rows = data[data["compound"] == name]
        shape = DegradationFit(model=model, coefficients=coefficients[name], stint_offsets={}, rmse=rmse,
                               laps=len(rows), stints=rows["stint_id"].nunique(), degree=degree,
                               breakpoints=breakpoints.get(name), min_life=int(rows["tyre_life"].min()),
                               max_life=int(rows["tyre_life"].max()))
        shapes[name] = replace(shape, params=describe(shape))
    slopes = {name: values[0] for name, values in coefficients.items()}
    return base, offsets, slopes, shapes, evolution, rmse


def fit_race_pace(laps: pd.DataFrame, min_stint_laps: int = 6) -> RacePace:
    """Fit the pace model (linear degradation) to the valid laps of a single race."""
    data = usable_laps(laps, min_stint_laps)
    if data["year"].nunique() != 1:
        raise ValueError("El modelo de ritmo se ajusta carrera a carrera. "
                         "Para varios años con los mismos neumáticos, usa fit_pooled_race_pace.")
    base, offsets, slopes, shapes, _, rmse = _fit_pace(data)
    return RacePace(
        year=int(data["year"].iloc[0]), base_pace={driver: value for (_, driver), value in base.items()},
        compound_offset=offsets, degradation=slopes, rmse=rmse, tyre_shapes=shapes,
    )


def fit_pooled_race_pace(laps: pd.DataFrame, model: str = "lineal", degree: int = 2, min_stint_laps: int = 6,
                         track_evolution: bool = True) -> dict[int, RacePace]:
    """Fit several editions of the same race at once, assuming the tyres are the same every year.

    Every year has its own base pace per car (cars, drivers and track change) and, with
    ``track_evolution``, its own track evolution per race lap. The compound offsets and
    degradation are shared: a compound with few laps in one year (e.g. the soft in
    Mexico 2023 and 2024) borrows the information of the other years.

    ``model`` is the degradation model of every compound: "lineal", "polinómico" (of
    ``degree``) or "por fases". With phases, the warm-up and cliff of each compound are
    first chosen compound by compound, as in degradation.fit.
    Returns one RacePace per year, all with the same tyre parameters.
    """
    data = usable_laps(laps, min_stint_laps)
    breakpoints = None
    if model == "por fases":
        breakpoints = {name: fit(group, "por fases").breakpoints for name, group in data.groupby("compound")}
    base, offsets, slopes, shapes, evolution, rmse = _fit_pace(data, track_evolution, model, degree, breakpoints)
    return {
        int(year): RacePace(
            year=int(year), base_pace={driver: value for (car_year, driver), value in base.items() if car_year == year},
            compound_offset=offsets, degradation=slopes, rmse=rmse, track_evolution=evolution.get(int(year), 0.0),
            tyre_shapes=shapes,
        )
        for year in sorted(data["year"].unique())
    }
