"""Clean race laps for tyre degradation analysis."""
import pandas as pd

from .openf1 import RaceData

SECTORS = ["duration_sector_1", "duration_sector_2", "duration_sector_3"]

# Solo para detectar vueltas lentas: quitamos la tendencia del combustible con la estimación
# habitual (0,05 s por vuelta de combustible). La corrección de verdad se hace en el cuaderno.
SLOW_LAP_FUEL_TREND = 0.05

EXCLUSION_REASONS = (
    "sin tiempo", "primera vuelta", "salida de boxes", "entrada a boxes", "neutralización", "relanzamiento",
    "vuelta lenta",
)


def neutralised_periods(race_control: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Time windows under Safety Car, Virtual Safety Car or red flag.

    Cada periodo empieza con el mensaje de despliegue (o la bandera roja) y termina con el
    siguiente "TRACK CLEAR" o bandera verde, cuando la carrera vuelve a estar en verde.
    """
    if race_control.empty or "date" not in race_control:
        return []
    periods, start = [], None
    messages = race_control.assign(date=pd.to_datetime(race_control["date"], utc=True, format="ISO8601"))
    for row in messages.sort_values("date").itertuples():
        text = str(getattr(row, "message", "")).upper()
        flag = str(getattr(row, "flag", "")).upper()
        scope = str(getattr(row, "scope", "")).upper()
        if start is None and (("SAFETY CAR" in text and "DEPLOYED" in text) or flag == "RED"):
            start = row.date
        elif start is not None and (flag in ("CLEAR", "GREEN", "CHEQUERED") and scope in ("TRACK", "NAN")
                                    or "TRACK CLEAR" in text):
            periods.append((start, row.date))
            start = None
    if start is not None:
        periods.append((start, pd.Timestamp.max.tz_localize("UTC")))
    return periods


def neutralised_laps(race_control: pd.DataFrame) -> set[int]:
    """Leader lap numbers affected by a Safety Car or Virtual Safety Car, including the restart lap.

    Solo se usa como alternativa cuando una vuelta no tiene la hora de inicio: el número de
    vuelta de los mensajes es el del líder, no el de cada coche.
    """
    laps, start = set(), None
    messages = race_control.dropna(subset=["lap_number"]).sort_values("date") if len(race_control) else race_control
    for message, lap in zip(messages.get("message", []), messages.get("lap_number", [])):
        text, lap = str(message).upper(), int(lap)
        if "SAFETY CAR DEPLOYED" in text and start is None:
            start = lap
        elif start is not None and ("SAFETY CAR IN THIS LAP" in text or "VIRTUAL SAFETY CAR ENDING" in text):
            laps.update(range(start, lap + 2))
            start = None
    if start is not None:
        laps.update(range(start, int(messages["lap_number"].max()) + 1))
    return laps


def neutralised_under_flags(laps: pd.DataFrame, race_control: pd.DataFrame) -> pd.Series:
    """True for every lap that overlaps a Safety Car, VSC or red flag period, car by car.

    Usamos la hora de inicio y la duración de cada vuelta, así que también se descartan las
    vueltas de los coches que van por detrás (o doblados) cuando sale el Safety Car.
    """
    start = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601")
    end = start + pd.to_timedelta(laps["lap_time"], unit="s")
    flagged = pd.Series(False, index=laps.index)
    for period_start, period_end in neutralised_periods(race_control):
        flagged |= (start < period_end) & (end > period_start)
    # Sin hora de inicio, recurrimos al número de vuelta de los mensajes (el del líder).
    missing = start.isna() | end.isna()
    flagged |= missing & laps["lap_number"].isin(neutralised_laps(race_control))
    return flagged


def slow_field_laps(laps: pd.DataFrame, threshold: float = 1.05) -> set[int]:
    """Laps in which the whole field is slow (Safety Car, red flag, rain...), with the lap after.

    Complementa a los mensajes de dirección de carrera, que no siempre marcan todas las
    neutralizaciones: si la mediana del pelotón en una vuelta es mucho más lenta que la
    mediana de la carrera, la vuelta no sirve para medir la degradación.
    """
    # La vuelta 1 (salida desde parado) siempre es lenta para todos: no cuenta.
    laps = laps[laps["lap_number"] > 1].dropna(subset=["lap_duration"])
    if "is_pit_out_lap" in laps:
        laps = laps[~laps["is_pit_out_lap"].fillna(False).astype(bool)]
    medians = laps.groupby("lap_number")["lap_duration"].median()
    slow = medians.index[medians > threshold * medians.median()]
    return {int(lap) + offset for lap in slow for offset in (0, 1)}


def correct_out_laps(data: pd.DataFrame, out_laps: pd.Series, references: pd.Series,
                     reference_laps: int = 3) -> pd.Series:
    """Out-lap times without the time spent in the pit lane (NaN where it cannot be corrected).

    La salida de boxes solo afecta a un sector (normalmente el 1). Los otros dos sectores son
    tiempos reales con el neumático recién montado. El sector de la salida lo estimamos con el
    de las siguientes vueltas del stint, escalado por lo que la vuelta de salida gana o pierde
    en los otros dos sectores.
    """
    corrected = pd.Series(float("nan"), index=data.index)
    if not out_laps.any() or data[SECTORS].isna().all().any():
        return corrected
    reference = {}
    for index in data.index[out_laps]:
        stint = data.index[(data["stint_id"] == data.at[index, "stint_id"])
                           & (data["lap_number"] > data.at[index, "lap_number"]) & references]
        following = data.loc[stint].nsmallest(reference_laps, "lap_number")
        if len(following) == reference_laps:
            reference[index] = following[SECTORS].median()
    if not reference:
        return corrected
    reference = pd.DataFrame(reference).T
    out = data.loc[reference.index, SECTORS]
    # El sector de la salida de boxes es el que más tiempo pierde en la vuelta de salida.
    pit_sector = (out - reference).median().idxmax()
    others = [sector for sector in SECTORS if sector != pit_sector]
    ratio = out[others].sum(axis=1) / reference[others].sum(axis=1)
    corrected.loc[reference.index] = reference[pit_sector] * ratio + out[others].sum(axis=1)
    return corrected


def clean_data(race: RaceData, slow_margin: float = 1.0, out_lap_margin: float = 3.0,
               restart_laps: int = 2) -> pd.DataFrame:
    """Return one row per lap with tyre information and exclusion reason.

    Valid laps have an empty ``reason``. The fuel correction is not done here: the column
    ``laps_remaining`` (laps of fuel still on board) lets the notebook compute
    ``fuel_corrected = lap_time - FUEL_EFFECT * laps_remaining``.
    """
    rows = []
    # Algunos stints de OpenF1 no tienen la vuelta de inicio o la edad del neumático: no sirven.
    stints = race.stints.dropna(subset=["lap_start", "tyre_age_at_start", "compound"])
    for stint in stints.itertuples():
        driver_stints = race.stints[race.stints["driver_number"] == stint.driver_number]
        last_stint = stint.stint_number == driver_stints["stint_number"].max()
        lap_end = int(stint.lap_end) if pd.notna(stint.lap_end) else race.total_laps
        for lap_number in range(int(stint.lap_start), lap_end + 1):
            rows.append({
                "driver_number": stint.driver_number,
                "stint": stint.stint_number,
                "compound": stint.compound,
                "lap_number": lap_number,
                # Vida del neumático: vueltas completadas antes de empezar esta vuelta. Con un
                # neumático nuevo, la vuelta de salida de boxes es la 0 y la primera lanzada, la 1.
                "tyre_life": int(stint.tyre_age_at_start) + lap_number - int(stint.lap_start),
                "new_tyre": int(stint.tyre_age_at_start) == 0,
                "in_lap": lap_number == lap_end and not last_stint,
            })
    tyres = pd.DataFrame(rows)
    laps = race.laps.reindex(columns=["driver_number", "lap_number", "date_start", "lap_duration",
                                      "is_pit_out_lap", *SECTORS])
    data = tyres.merge(laps, on=["driver_number", "lap_number"], how="inner")
    data = data.rename(columns={"lap_duration": "lap_time"})
    data.insert(0, "year", race.year)
    data["stint_id"] = (data["year"].astype(str) + "-" + data["driver_number"].astype(str)
                        + "-" + data["stint"].astype(str))
    data = data.sort_values(["stint_id", "lap_number"]).reset_index(drop=True)

    neutralised = neutralised_under_flags(data, race.race_control) | data["lap_number"].isin(slow_field_laps(race.laps))
    out_lap = data["is_pit_out_lap"].fillna(False).astype(bool)
    reason = pd.Series("", index=data.index)
    checks = [
        ("sin tiempo", data["lap_time"].isna()),
        ("primera vuelta", data["lap_number"] == 1),
        ("entrada a boxes", data["in_lap"]),
        ("neutralización", neutralised),
    ]
    # Tras una neutralización, los neumáticos se han enfriado: las vueltas del relanzamiento
    # tampoco sirven para medir la degradación. Se cuentan para cada coche.
    restart = pd.Series(False, index=data.index)
    for driver, laps_of_driver in data[neutralised].groupby("driver_number")["lap_number"]:
        following = {lap + offset for lap in laps_of_driver for offset in range(1, restart_laps + 1)}
        restart |= (data["driver_number"] == driver) & data["lap_number"].isin(following - set(laps_of_driver))
    checks.append(("relanzamiento", restart))
    for label, mask in checks:
        reason[(reason == "") & mask] = label

    # Vuelta de salida de boxes (vida 0): quitamos el tiempo del pit lane para poder usarla.
    corrected = correct_out_laps(data, out_lap & (reason == ""), (reason == "") & ~out_lap)
    reason[out_lap & (reason == "") & corrected.isna()] = "salida de boxes"
    data["pit_exit_loss"] = (data["lap_time"] - corrected).where(corrected.notna())
    data.loc[corrected.notna(), "lap_time"] = corrected.dropna()
    # Vueltas de combustible que quedan a bordo al empezar la vuelta, para corregir su efecto.
    data["laps_remaining"] = race.total_laps - data["lap_number"]
    # Tráfico, errores o problemas: vueltas más de `slow_margin` segundos más lentas que la
    # mediana de las vueltas de alrededor del mismo stint, sin la tendencia del combustible.
    trend_free = data["lap_time"] - SLOW_LAP_FUEL_TREND * data["laps_remaining"]
    candidates = trend_free.where(reason.loc[data.index] == "")
    local = candidates.groupby(data["stint_id"]).transform(
        lambda times: times.rolling(5, center=True, min_periods=3).median())
    # La vuelta de salida es más lenta por el neumático frío (lo que queremos medir), así
    # que su margen es mayor.
    margin = pd.Series(slow_margin, index=data.index).where(~out_lap, out_lap_margin)
    slow = (reason.loc[data.index] == "") & (trend_free > local + margin)
    reason.loc[slow[slow].index] = "vuelta lenta"
    data["reason"] = reason.loc[data.index]
    data["out_lap"] = out_lap
    # Stints que empiezan con una parada en bandera verde (vuelta de salida válida): sus
    # primeras vueltas sí reflejan el calentamiento del neumático.
    green = data.loc[out_lap & (data["reason"] == ""), "stint_id"]
    data["green_stop"] = data["stint_id"].isin(green)
    return (data.drop(columns=["is_pit_out_lap", *SECTORS])
            .sort_values(["driver_number", "lap_number"]).reset_index(drop=True))


def exclusion_summary(laps: pd.DataFrame) -> pd.DataFrame:
    """Count valid and excluded laps by reason and year."""
    labels = laps["reason"].replace("", "válida")
    table = pd.crosstab(labels, laps["year"])
    order = ["válida", *EXCLUSION_REASONS]
    return table.reindex([label for label in order if label in table.index])
