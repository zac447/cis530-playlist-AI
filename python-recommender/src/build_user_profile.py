from collections import Counter


NUMERIC_FIELDS = ("danceability", "energy", "valence", "tempo", "popularity")


def build_user_profile(user_history):
    if not user_history:
        raise ValueError("User history is required to build a profile.")

    totals = {field: 0.0 for field in NUMERIC_FIELDS}
    genre_counts = Counter()
    artist_counts = Counter()
    known_song_keys = set()

    for track in user_history:
        for field in NUMERIC_FIELDS:
            totals[field] += float(track.get(field, 0.0) or 0.0)

        genre = (track.get("track_genre") or "").strip().lower()
        artist = (track.get("artists") or "").strip().lower()
        song_key = (
            (track.get("track_name") or "").strip().lower(),
            artist,
        )

        if genre:
            genre_counts[genre] += 1
        if artist:
            artist_counts[artist] += 1
        known_song_keys.add(song_key)

    track_count = float(len(user_history))

    averages = {
        field: totals[field] / track_count
        for field in NUMERIC_FIELDS
    }

    return {
        "averages": averages,
        "genre_counts": genre_counts,
        "artist_counts": artist_counts,
        "known_song_keys": known_song_keys,
    }
