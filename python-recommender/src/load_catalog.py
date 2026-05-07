import csv
from pathlib import Path


FEATURE_FIELDS = ("danceability", "energy", "valence", "tempo", "popularity")
TEXT_FIELDS = ("track_id", "track_name", "artists", "track_genre")


def _as_float(row, field_name):
    raw = (row.get(field_name) or "").strip()
    if not raw:
        return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def _normalize_text(value):
    return (value or "").strip()


def normalize_track(row):
    track_id = _normalize_text(row.get("track_id"))

    return {
        "track_id": track_id,
        "spotify_uri": f"spotify:track:{track_id}" if track_id else "",
        "track_name": _normalize_text(row.get("track_name")),
        "artists": _normalize_text(row.get("artists")),
        "track_genre": _normalize_text(row.get("track_genre")),
        "danceability": _as_float(row, "danceability"),
        "energy": _as_float(row, "energy"),
        "valence": _as_float(row, "valence"),
        "tempo": _as_float(row, "tempo"),
        "popularity": _as_float(row, "popularity"),
    }


def load_tracks(csv_path):
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = [normalize_track(row) for row in reader]

    return [row for row in rows if row["track_name"] and row["artists"]]
