"""
Building blocks of the F1 race model: car pace, tyre degradation and overtaking
probability.

Coefficients always go from lowest to highest power:
- tyre_deg[compound] = [c0, c1, c2, ...] ->  c0 + c1·t + c2·t² + ...   with t = tyre life - 1
- overtaking_lr = [b0, b1, b2, ...]      ->  P = 1 / (1 + exp(-(b0 + b1·x + b2·x² + ...)))

c0 is the difference of the compound with respect to the reference one (0 for the reference).
x is the theoretical pace difference, defender - attacker (s/lap): positive when the attacker
is faster. It is the same variable used to fit the overtaking model.
"""

from dataclasses import dataclass

import numpy as np

# Nombres de los compuestos en OpenF1 -> nombres cortos del modelo de carreras.
COMPOUND_NAMES = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}


def polynomial(coefficients, x) -> np.ndarray:
    """c0 + c1·x + c2·x² + ... (coefficients from the lowest power)."""
    x = np.asarray(x, dtype=float)
    return sum(coefficient * x ** power for power, coefficient in enumerate(coefficients))


def tyre_deg(coefficients, tyre_life) -> np.ndarray:
    """Time lost (s) with respect to a new tyre of the reference compound.

    Tyre life 1 is the first lap of the stint, so t = tyre life - 1 is 0 on that lap.
    """
    return polynomial(coefficients, np.asarray(tyre_life, dtype=float) - 1)


def overtaking_probability(coefficients, delta_pace) -> np.ndarray:
    """Probability that an attack ends in an overtake (logistic regression)."""
    return 1 / (1 + np.exp(-polynomial(coefficients, delta_pace)))


@dataclass(frozen=True)
class RaceModel:
    """The three models that describe a race: car pace, tyres and overtaking."""

    base_pace: dict[str, float]       # piloto -> ritmo base (s): compuesto de referencia nuevo
    tyre_deg: dict[str, list[float]]  # compuesto -> coeficientes de degradación
    overtaking_lr: list[float]        # coeficientes de adelantamiento

    def __post_init__(self):
        if not self.base_pace:
            raise ValueError("base_pace está vacío: introducir el ritmo de al menos un piloto.")
        for compound, coefficients in self.tyre_deg.items():
            if len(coefficients) == 0:
                raise ValueError(f"El compuesto {compound} no tiene coeficientes de degradación.")
        if len(self.overtaking_lr) == 0:
            raise ValueError("overtaking_lr no tiene coeficientes.")

    def _driver_pace(self, driver: str) -> float:
        if driver not in self.base_pace:
            raise ValueError(f"Piloto desconocido: {driver}. Opciones: {', '.join(self.base_pace)}.")
        return self.base_pace[driver]

    def _compound_coefficients(self, compound: str) -> list[float]:
        if compound not in self.tyre_deg:
            raise ValueError(f"Compuesto desconocido: {compound}. Opciones: {', '.join(self.tyre_deg)}.")
        return self.tyre_deg[compound]

    def lap_time(self, driver: str, compound: str, tyre_life) -> np.ndarray:
        """Lap time (s) of a driver on a compound with a given tyre life."""
        return self._driver_pace(driver) + tyre_deg(self._compound_coefficients(compound), tyre_life)

    def stint_lap_times(self, driver: str, compound: str, laps: int, start_life: int = 1) -> np.ndarray:
        """Lap times of a whole stint. Use ``start_life > 1`` for used tyres."""
        tyre_life = np.arange(start_life, start_life + laps)
        return self.lap_time(driver, compound, tyre_life)

    def overtaking_probability(self, delta_pace) -> np.ndarray:
        """Probability of overtaking for a pace difference (defender - attacker, s/lap)."""
        return overtaking_probability(self.overtaking_lr, delta_pace)


def base_pace_from_race_pace(race_pace, acronyms: dict[int, str]) -> dict[str, float]:
    """Base pace of a fitted RacePace, with the drivers' acronyms instead of their numbers."""
    return {acronyms.get(number, str(number)): pace for number, pace in race_pace.base_pace.items()}


def tyre_deg_from_race_pace(race_pace, names: dict[str, str] = COMPOUND_NAMES) -> dict[str, list[float]]:
    """Tyre model of a fitted RacePace: [compound offset, c1, c2, ...] for every compound.

    Works with the linear and polynomial degradation models. The phases model is not a
    polynomial, so it cannot be used in the race model.
    """
    tyre_deg = {}
    for compound, slope in race_pace.degradation.items():
        shape = getattr(race_pace, "tyre_shapes", {}).get(compound)
        if shape is not None and shape.model == "por fases":
            raise ValueError("El modelo por fases no es un polinomio: usa el lineal o el polinómico.")
        coefficients = list(shape.coefficients) if shape is not None else [slope]
        tyre_deg[names.get(compound, compound)] = [race_pace.compound_offset[compound], *coefficients]
    return tyre_deg
