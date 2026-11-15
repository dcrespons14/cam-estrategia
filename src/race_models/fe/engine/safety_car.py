from random import Random


def sc_probability(lap: int, total_laps: int) -> float:
    return 0.08 if lap <= 5 or lap > total_laps - 5 else 0.02


def generate_sc_laps(total_laps: int, seed: int | None) -> tuple[int, ...]:
    """Sample SC starts on green laps; each event includes its starting lap."""
    rng = Random(None if seed is None else f"safety-car:{seed}")
    laps = []
    lap = 1
    while lap <= total_laps:
        if rng.random() < sc_probability(lap, total_laps):
            laps.extend(range(lap, min(lap + 3, total_laps + 1)))
            lap += 3
        else:
            lap += 1
    return tuple(laps)


def resolve_activations(plan, sc_laps, total_laps, duration) -> tuple[int, ...]:
    """Delay pending activations until green and until the previous AM ends."""
    actual = []
    for planned in plan:
        lap = max(planned, actual[-1] + duration + 1 if actual else planned)
        while lap in sc_laps and lap <= total_laps:
            lap += 1
        if lap > total_laps:
            break
        actual.append(lap)
    return tuple(actual)
