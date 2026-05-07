NUMERIC_FIELDS = ("danceability", "energy", "valence", "tempo", "popularity")
FEATURE_WEIGHTS = {
    "danceability": 0.22,
    "energy": 0.22,
    "valence": 0.18,
    "tempo": 0.18,
    "popularity": 0.20,
}


def _scale_difference(field_name, user_value, candidate_value):
    if field_name == "tempo":
        return min(abs(user_value - candidate_value) / 100.0, 1.0)
    if field_name == "popularity":
        return min(abs(user_value - candidate_value) / 100.0, 1.0)
    return min(abs(user_value - candidate_value), 1.0)


def score_candidate(candidate, user_profile, artist_usage=None):
    artist_usage = artist_usage or {}
    averages = user_profile["averages"]
    genre_counts = user_profile["genre_counts"]
    artist_counts = user_profile["artist_counts"]
    known_song_keys = user_profile["known_song_keys"]

    artist = (candidate.get("artists") or "").strip().lower()
    genre = (candidate.get("track_genre") or "").strip().lower()
    song_key = (
        (candidate.get("track_name") or "").strip().lower(),
        artist,
    )

    feature_similarity = 0.0
    for field_name in NUMERIC_FIELDS:
        difference = _scale_difference(
            field_name,
            float(averages.get(field_name, 0.0) or 0.0),
            float(candidate.get(field_name, 0.0) or 0.0),
        )
        feature_similarity += FEATURE_WEIGHTS[field_name] * (1.0 - difference)

    genre_bonus = min(genre_counts.get(genre, 0) * 0.08, 0.24) if genre else 0.0
    artist_bonus = min(artist_counts.get(artist, 0) * 0.05, 0.15) if artist else 0.0
    known_song_penalty = 0.55 if song_key in known_song_keys else 0.0
    repeated_artist_penalty = min(artist_usage.get(artist, 0) * 0.18, 0.36) if artist else 0.0
    novelty_bonus = max(0.0, (65.0 - float(candidate.get("popularity", 0.0) or 0.0)) / 100.0) * 0.08

    score = (
        feature_similarity
        + genre_bonus
        + artist_bonus
        + novelty_bonus
        - known_song_penalty
        - repeated_artist_penalty
    )

    return {
        "track_id": candidate.get("track_id", ""),
        "spotify_uri": candidate.get("spotify_uri", ""),
        "track_name": candidate["track_name"],
        "artists": candidate["artists"],
        "track_genre": candidate["track_genre"],
        "score": round(score, 4),
        "components": {
            "feature_similarity": round(feature_similarity, 4),
            "genre_bonus": round(genre_bonus, 4),
            "artist_bonus": round(artist_bonus, 4),
            "novelty_bonus": round(novelty_bonus, 4),
            "known_song_penalty": round(known_song_penalty, 4),
            "repeated_artist_penalty": round(repeated_artist_penalty, 4),
        },
    }


def recommend_tracks(catalog, user_profile, top_k=10):
    ranked = []
    artist_usage = {}

    remaining = list(catalog)

    while remaining and len(ranked) < top_k:
        best_candidate = None
        best_score = None

        for candidate in remaining:
            scored = score_candidate(candidate, user_profile, artist_usage)
            if best_score is None or scored["score"] > best_score["score"]:
                best_candidate = candidate
                best_score = scored

        if best_candidate is None or best_score is None or best_score["score"] <= 0:
            break

        ranked.append(best_score)
        artist = (best_candidate.get("artists") or "").strip().lower()
        if artist:
            artist_usage[artist] = artist_usage.get(artist, 0) + 1
        remaining.remove(best_candidate)

    return ranked
