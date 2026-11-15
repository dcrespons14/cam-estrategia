"""Empirical tyre degradation models: linear, polynomial and phases (piecewise linear).

All models share the same idea: lap time = stint offset + f(tyre life).
Each stint has its own offset (driver, car, track evolution...), while the shape f
of the degradation is common to every stint of the same compound. f(1) = 0, so f is
the time lost with respect to the first flying lap of the tyre (the out-lap is tyre life 0).
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

MODELS = ("lineal", "polinómico", "por fases")
PHASE_NAMES = ("Calentamiento", "Estable", "Caída")


@dataclass(frozen=True)
class Phase:
    """One phase of a phases model: tyre lives [start, end) and its slope."""

    name: str
    start: float
    end: float
    slope: float


@dataclass(frozen=True)
class DegradationFit:
    """A fitted degradation model."""

    model: str
    coefficients: tuple[float, ...]
    stint_offsets: dict[str, float]
    rmse: float
    laps: int
    stints: int
    degree: int = 2
    # Modelo por fases: (fin del calentamiento, inicio de la caída). None si la fase no existe.
    breakpoints: tuple[int | None, int | None] | None = None
    min_life: int = 1
    max_life: int = 0
    params: dict[str, float] = field(default_factory=dict)

    @property
    def parameters(self) -> int:
        """Number of shape parameters, breakpoints included (stint offsets excluded)."""
        return len(self.coefficients) + sum(value is not None for value in self.breakpoints or ())

    @property
    def phases(self) -> list[Phase]:
        """Phases found by the phases model, in order."""
        if self.model != "por fases":
            return []
        warm_up, cliff = self.breakpoints
        stable = self.coefficients[0]
        extra = iter(self.coefficients[1:])
        result = []
        start = self.min_life
        if warm_up is not None:
            result.append(Phase(PHASE_NAMES[0], self.min_life, warm_up, stable - next(extra)))
            start = warm_up
        result.append(Phase(PHASE_NAMES[1], start, cliff if cliff is not None else self.max_life, stable))
        if cliff is not None:
            result.append(Phase(PHASE_NAMES[2], cliff, self.max_life, stable + next(extra)))
        return result

    def delta(self, tyre_life) -> np.ndarray:
        """Time lost (s) at each tyre life with respect to tyre life 1."""
        life = np.atleast_1d(np.asarray(tyre_life, dtype=float))
        return basis(self.model, life, self.degree, self.breakpoints) @ np.array(self.coefficients)

    def relative_times(self, laps: pd.DataFrame) -> pd.Series:
        """Fuel-corrected lap times without each stint's offset, comparable across stints."""
        return laps["fuel_corrected"] - laps["stint_id"].map(self.stint_offsets)


def basis(model: str, tyre_life: np.ndarray, degree: int = 2,
          breakpoints: tuple[int | None, int | None] | None = None) -> np.ndarray:
    """Columns of the shape function, all equal to zero at tyre life 1."""
    life = np.asarray(tyre_life, dtype=float)
    t = life - 1
    if model == "lineal":
        return t[:, None]
    if model == "polinómico":
        return np.column_stack([t ** power for power in range(1, degree + 1)])
    if model == "por fases":
        warm_up, cliff = breakpoints or (None, None)
        columns = [t]
        if warm_up is not None:
            # Tiempo extra que se pierde antes de que el neumático entre en temperatura.
            columns.append(np.maximum(0, warm_up - life) - (warm_up - 1))
        if cliff is not None:
            # A partir de la caída, la pendiente aumenta.
            columns.append(np.maximum(0, life - cliff))
        return np.column_stack(columns)
    raise ValueError(f"Modelo desconocido: {model}. Opciones: {', '.join(MODELS)}.")


def _least_squares(laps: pd.DataFrame, shape: np.ndarray):
    """Fit shape coefficients plus one offset per stint.

    Restar la media de cada stint (a los tiempos y a las columnas) elimina los niveles de
    los stints y da los mismos coeficientes que ajustarlos todos a la vez, pero mucho más rápido.
    """
    stint_ids = laps["stint_id"].to_numpy()
    target = laps["fuel_corrected"].to_numpy()
    names, index = np.unique(stint_ids, return_inverse=True)
    counts = np.bincount(index)

    def demean(values):
        sums = np.zeros((len(names),) + values.shape[1:])
        np.add.at(sums, index, values)
        return values - (sums / counts.reshape((-1,) + (1,) * (values.ndim - 1)))[index]

    coefficients, *_ = np.linalg.lstsq(demean(shape), demean(target), rcond=None)
    remainder = target - shape @ coefficients
    offsets = np.bincount(index, weights=remainder) / counts
    residuals = remainder - offsets[index]
    return coefficients, dict(zip(names, offsets)), float(np.sqrt(np.mean(residuals ** 2)))


def bic(rmse: float, laps: int, parameters: int) -> float:
    """Bayesian information criterion: error plus a penalty for every extra parameter."""
    return laps * np.log(max(rmse ** 2, 1e-12)) + parameters * np.log(laps)


def usable_laps(laps: pd.DataFrame, min_stint_laps: int = 6, new_tyres_only: bool = False,
                green_stops_only: bool = False) -> pd.DataFrame:
    """Valid laps of stints with at least ``min_stint_laps`` valid laps.

    With ``new_tyres_only``, only stints started on new tyres: then tyre life is also the
    number of laps since leaving the pits, which is what matters for the warm-up. With
    `green_stops_only`, only stints that start with a green-flag pit stop, so their first laps
    are not affected by the race start or by a Safety Car restart.
    """
    valid = laps[laps["reason"] == ""]
    if new_tyres_only:
        valid = valid[valid["new_tyre"]]
    if green_stops_only:
        valid = valid[valid["green_stop"]]
    counts = valid.groupby("stint_id")["lap_number"].transform("size")
    return valid[counts >= min_stint_laps]


def _phase_candidates(life: np.ndarray, warm_up: range, min_phase_laps: int, min_stable_laps: int):
    """Breakpoint combinations with enough laps in every phase."""
    last = int(life.max())
    warm_ups = [None] + [end for end in warm_up if np.sum(life < end) >= min_phase_laps]
    cliffs = [None] + [start for start in range(2, last + 1)
                       if np.sum(life >= start) >= min_phase_laps and len(np.unique(life[life >= start])) >= 4]
    for end in warm_ups:
        for start in cliffs:
            stable_from = end if end is not None else life.min()
            if start is not None and start - stable_from < min_stable_laps:
                continue
            yield end, start


def _valid_phases(coefficients: np.ndarray, breakpoints, min_cliff_increase: float) -> bool:
    """Phases must look like the real thing: warm-up gains time, the cliff loses time faster."""
    warm_up, cliff = breakpoints
    stable, extra = coefficients[0], list(coefficients[1:])
    if warm_up is not None and stable - extra.pop(0) >= 0:
        return False  # en el calentamiento el neumático gana rendimiento: pendiente negativa
    if cliff is not None:
        increase = extra.pop(0)
        if stable < 0 or increase < max(min_cliff_increase, stable):
            return False  # en la caída la pendiente al menos se duplica, tras una fase estable que pierde tiempo
    return True


def fit(laps: pd.DataFrame, model: str, degree: int = 2, warm_up: range = range(1, 3),
        min_phase_laps: int = 15, min_stable_laps: int = 5, min_cliff_increase: float = 0.05) -> DegradationFit:
    """Fit a degradation model to the valid laps of one compound.

    The warm-up lasts at most the out-lap and the first flying lap (`warm_up`).
    The phases model tries every combination of warm-up and cliff (each one may not
    exist) and keeps the one with the lowest BIC, so a phase is only added when it
    improves the fit enough to pay for its extra parameters.
    """
    if laps.empty:
        raise ValueError("No hay vueltas para ajustar el modelo.")
    life = laps["tyre_life"].to_numpy()
    candidates = [None]
    if model == "por fases":
        candidates = list(_phase_candidates(life, warm_up, min_phase_laps, min_stable_laps))
    best = None
    for breakpoints in candidates:
        coefficients, offsets, rmse = _least_squares(laps, basis(model, life, degree, breakpoints))
        if breakpoints is not None and not _valid_phases(coefficients, breakpoints, min_cliff_increase):
            continue
        parameters = len(coefficients) + sum(value is not None for value in breakpoints or ())
        score = bic(rmse, len(laps), parameters)
        if best is None or score < best[0]:
            best = (score, coefficients, offsets, rmse, breakpoints)
    _, coefficients, offsets, rmse, breakpoints = best
    result = DegradationFit(
        model=model, coefficients=tuple(float(value) for value in coefficients), stint_offsets=offsets,
        rmse=rmse, laps=len(laps), stints=len(offsets), degree=degree, breakpoints=breakpoints,
        min_life=int(life.min()), max_life=int(life.max()),
    )
    return replace(result, params=describe(result))


def describe(fit_result: DegradationFit) -> dict[str, float]:
    """Readable parameters of a fitted model."""
    c = fit_result.coefficients
    if fit_result.model == "lineal":
        return {"degradación (s/vuelta)": c[0]}
    if fit_result.model == "polinómico":
        return {f"coeficiente t^{power}": value for power, value in enumerate(c, 1)}
    params = {}
    for phase in fit_result.phases:
        params[f"pendiente {phase.name.lower()} (s/vuelta)"] = phase.slope
    warm_up, cliff = fit_result.breakpoints
    if warm_up is not None:
        params["fin del calentamiento (vuelta)"] = warm_up
    if cliff is not None:
        params["inicio de la caída (vuelta)"] = cliff
    return params


def validation_rmse(laps: pd.DataFrame, model: str, **options) -> float:
    """Leave-one-stint-out error: each stint is predicted with a model fitted on the others.

    Only the offset of the predicted stint is estimated from its own laps, so a model
    that just memorises the data (overfitting) gets a worse validation error.
    """
    errors = []
    for stint_id, stint in laps.groupby("stint_id"):
        training = laps[laps["stint_id"] != stint_id]
        if training["stint_id"].nunique() < 2:
            continue
        fitted = fit(training, model, **options)
        shape = fitted.delta(stint["tyre_life"])
        offset = np.mean(stint["fuel_corrected"] - shape)
        errors.extend(stint["fuel_corrected"] - offset - shape)
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def compare_models(laps: pd.DataFrame, models=MODELS, degree: int = 2) -> tuple[pd.DataFrame, dict[str, DegradationFit]]:
    """Fit every model to the same laps and return a comparison table and the fits."""
    fits = {model: fit(laps, model, degree=degree) for model in models}
    table = pd.DataFrame([
        {
            "Modelo": model,
            "Parámetros": item.parameters,
            "RMSE ajuste (s)": item.rmse,
            "RMSE validación (s)": validation_rmse(laps, model, degree=degree),
            "Pérdida a 20 vueltas (s)": float(item.delta([20])[0]),
        }
        for model, item in fits.items()
    ])
    return table, fits


def summary_by_group(laps: pd.DataFrame, by=("year", "compound"), min_stint_laps: int = 6,
                     min_stints: int = 3) -> pd.DataFrame:
    """Linear degradation and data volume for every group (e.g. year and compound)."""
    rows = []
    for key, group in usable_laps(laps, min_stint_laps).groupby(list(by)):
        if group["stint_id"].nunique() < min_stints:
            continue
        linear = fit(group, "lineal")
        rows.append({**dict(zip(by, key)), "Stints": linear.stints, "Vueltas": linear.laps,
                     "Vida máx.": int(group["tyre_life"].max()),
                     "Degradación (s/vuelta)": linear.coefficients[0], "RMSE (s)": linear.rmse})
    return pd.DataFrame(rows)
