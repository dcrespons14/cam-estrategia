"""Race strategies: a list of stints (compound, laps) for every driver.

A strategy can also be written as the starting compound and its stops (compound, lap).
Its name says the same thing: "S - M22 - S46" starts on softs, puts on mediums at the
stop on lap 22 and softs at the stop on lap 46.
"""
import warnings

Stint = tuple[str, int]  # (compuesto, vueltas del stint)
Stop = tuple[str, int]   # (compuesto que se pone, vuelta en la que para)


def validate_strategy(driver: str, stints, total_laps: int, compounds) -> None:
    """Check that a strategy can be simulated.

    Errors: no stints, unknown compounds, stints without laps or laps that do not add up
    to the race distance. Warning: only one compound, which the rules do not allow.
    """
    if not stints:
        raise ValueError(f"La estrategia de {driver} no tiene stints.")
    for compound, laps in stints:
        if compound not in compounds:
            raise ValueError(f"Compuesto desconocido en la estrategia de {driver}: {compound}. "
                             f"Opciones: {', '.join(compounds)}.")
        if laps < 1:
            raise ValueError(f"La estrategia de {driver} tiene un stint de {laps} vueltas.")
    total = sum(laps for _, laps in stints)
    if total != total_laps:
        raise ValueError(f"La estrategia de {driver} suma {total} vueltas y la carrera tiene {total_laps}.")
    if len({compound for compound, _ in stints}) < 2:
        warnings.warn(f"{driver} usa un solo compuesto: el reglamento obliga a usar al menos dos.",
                      stacklevel=3)


def pit_laps(stints) -> list[int]:
    """Laps on which the car stops: the last lap of every stint except the final one."""
    laps, total = [], 0
    for _, stint_laps in stints[:-1]:
        total += stint_laps
        laps.append(total)
    return laps


def stints_from_stops(starting_tyre: str, stops, total_laps: int) -> list[Stint]:
    """Stints of a strategy given as the starting compound and its stops.

    stints_from_stops("S", [("M", 22), ("S", 46)], 71) -> [("S", 22), ("M", 24), ("S", 25)]
    """
    laps = [lap for _, lap in stops]
    if laps != sorted(set(laps)) or (laps and (laps[0] < 1 or laps[-1] >= total_laps)):
        raise ValueError(f"Las vueltas de parada tienen que ir de menor a mayor, entre 1 y {total_laps - 1}: {laps}.")
    compounds = [starting_tyre, *(compound for compound, _ in stops)]
    starts, ends = [0, *laps], [*laps, total_laps]
    return [(compound, end - start) for compound, start, end in zip(compounds, starts, ends)]


def strategy_name(stints) -> str:
    """Short name of a strategy: [("S", 22), ("M", 24), ("S", 25)] -> "S - M22 - S46"."""
    stops = [f"{compound}{lap}" for (compound, _), lap in zip(stints[1:], pit_laps(stints))]
    return " - ".join([stints[0][0], *stops])
