"""Settings of an F1 race simulation: the three models, the circuit, the rules and the starting grid."""
from dataclasses import dataclass, field

# Parrilla de salida del GP de México 2025. Sin Lawson (salía 15.º): abandonó en las
# primeras vueltas y no hay vueltas suyas para estimar su ritmo.
GRID: tuple[str, ...] = (
    "NOR", "LEC", "HAM", "RUS", "VER", "ANT", "PIA", "HAD", "BEA", "TSU",
    "OCO", "SAI", "HUL", "ALO", "BOR", "ALB", "GAS", "STR", "COL",
)


@dataclass(frozen=True)
class RaceConfig:
    """Everything a race needs except the strategies, which is what we change between simulations.

    The three models come from the data (see race_models.f1.models):
    - base_pace: driver -> lap time with a new tyre of the reference compound (s).
    - tyre_deg: compound -> [offset, c1, c2, ...], from the lowest power to the highest.
    - overtaking_lr: coefficients of the logistic regression, [b0, b1, ...].
    They are not printed with the configuration, so that it only shows the race settings.
    """

    base_pace: dict[str, float] = field(default_factory=dict, repr=False)
    tyre_deg: dict[str, list[float]] = field(default_factory=dict, repr=False)
    overtaking_lr: list[float] = field(default_factory=list, repr=False)
    total_laps: int = 71            # vueltas de la carrera (México)
    pit_loss: float = 22.7          # tiempo perdido en una parada, vueltas de entrada y salida incluidas (s)
    start_gap: float = 0.5          # separación entre dos posiciones de la parrilla (s), mayor que min_gap
    attack_gap: float = 1.5         # a menos de esta distancia el coche de detrás ataca (s)
    min_gap: float = 0.4            # distancia a la que se queda un coche tras un ataque fallido (s)
    grid: tuple[str, ...] = GRID    # orden de salida
