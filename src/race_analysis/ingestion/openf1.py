"""Download race data from the public OpenF1 API (https://openf1.org)."""
from dataclasses import dataclass
import json
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

BASE_URL = "https://api.openf1.org/v1/"
# OpenF1 admite unas 3 peticiones por segundo: si vamos más rápido responde 429 y hay que
# esperar mucho más. Por eso dejamos siempre este tiempo entre dos peticiones.
MIN_INTERVAL = 0.4

# Respuestas ya descargadas en esta sesión de Python: repetir una consulta no la descarga de nuevo.
_downloaded: dict[str, list[dict]] = {}
_last_request = 0.0


@dataclass(frozen=True)
class RaceData:
    """Raw OpenF1 tables for one race."""

    year: int
    circuit: str
    session_key: int
    total_laps: int
    laps: pd.DataFrame
    stints: pd.DataFrame
    race_control: pd.DataFrame


def _download(url: str) -> list[dict]:
    """Download one URL, keeping MIN_INTERVAL between requests and retrying after a 429."""
    global _last_request
    request = urllib.request.Request(url, headers={"User-Agent": "race-models"})
    for attempt in range(8):
        time.sleep(max(0.0, _last_request + MIN_INTERVAL - time.monotonic()))
        _last_request = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            # 404: OpenF1 no tiene datos para esa consulta (por ejemplo, carreras anteriores a 2023).
            if error.code == 404:
                return []
            # 429: demasiadas peticiones seguidas. Esperamos y volvemos a intentarlo.
            if error.code != 429 or attempt == 7:
                raise
            time.sleep(float(error.headers.get("Retry-After") or min(30, 2 ** attempt)))
    return []


def get(endpoint: str, cache_dir: Path | None = None, **params) -> list[dict]:
    """Return an OpenF1 endpoint as a list of records.

    Every response is kept in memory during the session. With ``cache_dir`` it is also saved
    to disk, which only helps on your own computer (a Colab session starts empty every time).
    """
    query = urllib.parse.urlencode(sorted(params.items()))
    url = f"{BASE_URL}{endpoint}?{query}"
    if url in _downloaded:
        return _downloaded[url]
    path = Path(cache_dir) / f"{endpoint}_{query.replace('=', '-').replace('&', '_')}.json" if cache_dir else None
    if path is not None and path.exists():
        records = json.loads(path.read_text(encoding="utf-8"))
    else:
        records = _download(url)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(records), encoding="utf-8")
    _downloaded[url] = records
    return records


def load_race(year: int, country: str, cache_dir: Path | None = None, circuit: str | None = None) -> RaceData:
    """Load laps, stints and race control messages of a Grand Prix race.

    ``circuit`` (OpenF1 ``circuit_short_name``, e.g. "Miami") selects the race when a
    country hosts several Grands Prix in the same year.
    """
    # Una sola consulta con las carreras de todos los años del país: así, cargar varios
    # años del mismo Gran Premio solo pide la lista de sesiones una vez.
    sessions = [item for item in get("sessions", cache_dir, country_name=country, session_name="Race")
                if item["year"] == year and (circuit is None or item["circuit_short_name"] == circuit)]
    if not sessions:
        raise ValueError(f"No hay carrera de {country} en {year} en OpenF1 (sus datos empiezan en 2023).")
    session = sessions[0]
    key = session["session_key"]
    laps = pd.DataFrame(get("laps", cache_dir, session_key=key))
    return RaceData(
        year=year,
        circuit=session["circuit_short_name"],
        session_key=key,
        total_laps=int(laps["lap_number"].max()),
        laps=laps,
        stints=pd.DataFrame(get("stints", cache_dir, session_key=key)),
        race_control=pd.DataFrame(get("race_control", cache_dir, session_key=key)),
    )
