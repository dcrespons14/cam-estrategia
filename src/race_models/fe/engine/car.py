from dataclasses import dataclass


@dataclass
class Car:
    """Mutable state of a car during the race."""
    car_number: int
    driver: str
    colour: str
    line_style: str = "-"
    activation_laps: tuple[int, ...] = ()
    activations_used: int = 0
    is_in_attack_mode: bool = False
    planned_activation_laps: tuple[int, ...] = ()
