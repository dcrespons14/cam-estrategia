from dataclasses import dataclass

from .engine.car import Car


@dataclass(frozen=True)
class RaceConfig:
    """Race settings, including all Attack Mode rules and fixed plans."""

    total_laps: int = 25        # Race laps
    total_drivers: int = 20     # Number of drivers
    activations: int = 1        # Number of Attack Mode activations
    duration: int = 4           # Laps in each Attack Mode period
    overtakes_per_lap: int = 2  # Overtakes per lap in Attack Mode
    activation_loss: int = 1    # Positions lost when activating
    fixed_activations: dict[int, tuple[int, ...]] | None = None  # Car number -> activation laps


# Formula E Season 12 grid
GRID: tuple[Car, ...] = (
    Car(car_number=94, driver="WEH", colour="#BE85FF", line_style="-"),
    Car(car_number=27, driver="DEN", colour="#FFFFFF", line_style="-"),
    Car(car_number=9, driver="EVA", colour="#A6ADB8", line_style="-"),
    Car(car_number=1, driver="ROW", colour="#FF75C3", line_style="-"),
    Car(car_number=48, driver="MOR", colour="#FF4D57", line_style="--"),
    Car(car_number=13, driver="DAC", colour="#A6ADB8", line_style="--"),
    Car(car_number=21, driver="DEV", colour="#FF4D57", line_style="-"),
    Car(car_number=37, driver="CAS", colour="#45A3FF", line_style="--"),
    Car(car_number=51, driver="MUE", colour="#BE85FF", line_style="--"),
    Car(car_number=16, driver="BUE", colour="#00DB88", line_style="-"),
    Car(car_number=77, driver="BAR", colour="#FFB52E", line_style="--"),
    Car(car_number=25, driver="JEV", colour="#45A3FF", line_style="-"),
    Car(car_number=3, driver="MAR", colour="#FFF34D", line_style="--"),
    Car(car_number=28, driver="DRU", colour="#FFFFFF", line_style="--"),
    Car(car_number=33, driver="TIC", colour="#FFF34D", line_style="-"),
    Car(car_number=14, driver="ERI", colour="#00DB88", line_style="--"),
    Car(car_number=11, driver="DIG", colour="#AEFF35", line_style="-"),
    Car(car_number=7, driver="GUE", colour="#FFB52E", line_style="-"),
    Car(car_number=23, driver="NAT", colour="#FF75C3", line_style="--"),
    Car(car_number=22, driver="MAL", colour="#AEFF35", line_style="--"),
)