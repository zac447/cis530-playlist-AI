import argparse
import csv
import random
import statistics
from pathlib import Path

from build_user_profile import build_user_profile
from load_catalog import load_tracks
from recommend import recommend_tracks


DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "kaggledata" / "dataset.csv"
NUMERIC_FIELDS = ("danceability", "energy", "valence", "tempo", "popularity")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the Zactify feature-based recommender against a popularity-only baseline."
    )
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to the candidate song CSV.")
    parser.add_argument("--cases", type=int, default=20, help="Number of sampled user profiles to evaluate.")
    parser.add_argument("--history-size", type=int, default=5, help="Tracks sampled to form each user profile.")
    parser.add_argument("--top-k", type=int, default=10, help="Recommendations generated per profile.")
    parser.add_argument("--seed", type=int, default=530, help="Random seed for reproducible sampling.")
    parser.add_argument(
        "--permutations",
        type=int,
        default=10000,
        help="Random sign-flip permutations used for one-sided paired p-values.",
    )
    parser.add_argument(
        "--csv-out",
        default="",
        help="Optional path for writing per-case metric results as CSV.",
    )
    return parser.parse_args()


def normalized_difference(field_name, user_value, candidate_value):
    scale = 100.0 if field_name in ("tempo", "popularity") else 1.0
    return min(abs(float(user_value) - float(candidate_value)) / scale, 1.0)


def profile_similarity(track, user_profile):
    similarities = []
    for field_name in NUMERIC_FIELDS:
        user_value = float(user_profile["averages"].get(field_name, 0.0) or 0.0)
        candidate_value = float(track.get(field_name, 0.0) or 0.0)
        similarities.append(1.0 - normalized_difference(field_name, user_value, candidate_value))
    return statistics.mean(similarities)


def known_song_keys(tracks):
    return {
        (
            (track.get("track_name") or "").strip().lower(),
            (track.get("artists") or "").strip().lower(),
        )
        for track in tracks
    }


def popularity_baseline(catalog, user_history, top_k):
    known = known_song_keys(user_history)
    candidates = [
        track for track in catalog
        if (
            (track.get("track_name") or "").strip().lower(),
            (track.get("artists") or "").strip().lower(),
        ) not in known
    ]
    ranked = sorted(candidates, key=lambda track: float(track.get("popularity", 0.0) or 0.0), reverse=True)
    return ranked[:top_k]


def index_catalog(catalog):
    by_track_id = {}
    by_name_artist = {}

    for track in catalog:
        track_id = track.get("track_id", "")
        if track_id:
            by_track_id[track_id] = track

        key = (
            (track.get("track_name") or "").strip().lower(),
            (track.get("artists") or "").strip().lower(),
        )
        by_name_artist[key] = track

    return by_track_id, by_name_artist


def resolve_recommendations(scored_recommendations, by_track_id, by_name_artist):
    resolved = []

    for recommendation in scored_recommendations:
        track = by_track_id.get(recommendation.get("track_id", ""))
        if track is None:
            key = (
                (recommendation.get("track_name") or "").strip().lower(),
                (recommendation.get("artists") or "").strip().lower(),
            )
            track = by_name_artist.get(key)
        if track is not None:
            resolved.append(track)

    return resolved


def playlist_metrics(recommendations, user_profile):
    if not recommendations:
        return {
            "profile_similarity": 0.0,
            "genre_match_rate": 0.0,
            "artist_diversity": 0.0,
            "mean_popularity": 0.0,
            "composite_relevance": 0.0,
        }

    user_genres = set(user_profile["genre_counts"].keys())
    artists = [(track.get("artists") or "").strip().lower() for track in recommendations]
    profile_similarities = [profile_similarity(track, user_profile) for track in recommendations]
    genre_matches = [
        1.0 if (track.get("track_genre") or "").strip().lower() in user_genres else 0.0
        for track in recommendations
    ]
    mean_popularity = statistics.mean(float(track.get("popularity", 0.0) or 0.0) for track in recommendations)
    profile_similarity_mean = statistics.mean(profile_similarities)
    genre_match_rate = statistics.mean(genre_matches)
    artist_diversity = len(set(artists)) / len(artists)

    return {
        "profile_similarity": profile_similarity_mean,
        "genre_match_rate": genre_match_rate,
        "artist_diversity": artist_diversity,
        "mean_popularity": mean_popularity,
        "composite_relevance": (
            (0.60 * profile_similarity_mean)
            + (0.25 * genre_match_rate)
            + (0.15 * artist_diversity)
        ),
    }


def paired_permutation_p_value(differences, permutations, rng):
    observed = statistics.mean(differences)
    if observed <= 0:
        return 1.0

    count = 0
    for _ in range(permutations):
        permuted_mean = statistics.mean(
            difference if rng.random() < 0.5 else -difference
            for difference in differences
        )
        if permuted_mean >= observed:
            count += 1

    return (count + 1) / (permutations + 1)


def group_tracks_by_genre(catalog, minimum_tracks):
    by_genre = {}
    for track in catalog:
        genre = (track.get("track_genre") or "").strip().lower()
        if genre:
            by_genre.setdefault(genre, []).append(track)
    return {
        genre: tracks
        for genre, tracks in by_genre.items()
        if len(tracks) >= minimum_tracks
    }


def evaluate(catalog, cases, history_size, top_k, seed, permutations):
    rng = random.Random(seed)
    permutation_rng = random.Random(seed + 1)
    by_track_id, by_name_artist = index_catalog(catalog)
    by_genre = group_tracks_by_genre(catalog, history_size + top_k)
    eligible_genres = sorted(by_genre)

    if not eligible_genres:
        raise ValueError("No genres contain enough tracks for evaluation.")

    rows = []

    for case_index in range(1, cases + 1):
        genre = rng.choice(eligible_genres)
        user_history = rng.sample(by_genre[genre], history_size)
        user_profile = build_user_profile(user_history)

        proposed_scored = recommend_tracks(catalog, user_profile, top_k=top_k)
        proposed = resolve_recommendations(proposed_scored, by_track_id, by_name_artist)
        baseline = popularity_baseline(catalog, user_history, top_k=top_k)

        proposed_metrics = playlist_metrics(proposed, user_profile)
        baseline_metrics = playlist_metrics(baseline, user_profile)

        row = {
            "case": case_index,
            "sampled_genre": genre,
        }
        for metric_name, value in baseline_metrics.items():
            row[f"baseline_{metric_name}"] = value
        for metric_name, value in proposed_metrics.items():
            row[f"proposed_{metric_name}"] = value
        rows.append(row)

    metric_names = [
        "composite_relevance",
        "profile_similarity",
        "genre_match_rate",
        "artist_diversity",
        "mean_popularity",
    ]

    summary = []
    for metric_name in metric_names:
        baseline_values = [row[f"baseline_{metric_name}"] for row in rows]
        proposed_values = [row[f"proposed_{metric_name}"] for row in rows]
        differences = [
            proposed_value - baseline_value
            for proposed_value, baseline_value in zip(proposed_values, baseline_values)
        ]
        p_value = paired_permutation_p_value(differences, permutations, permutation_rng)
        summary.append({
            "metric": metric_name,
            "baseline_mean": statistics.mean(baseline_values),
            "proposed_mean": statistics.mean(proposed_values),
            "mean_difference": statistics.mean(differences),
            "p_value_one_sided": p_value,
        })

    return rows, summary


def write_csv(path, rows):
    if not rows:
        return

    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(summary, cases, history_size, top_k, seed, permutations):
    print("Zactify recommender evaluation")
    print(f"- evaluation cases: {cases}")
    print(f"- user-history tracks per case: {history_size}")
    print(f"- recommendations per case: {top_k}")
    print(f"- random seed: {seed}")
    print(f"- paired permutation samples: {permutations}")
    print("")
    print("| Metric | Popularity baseline | Proposed recommender | Mean difference | One-sided p-value |")
    print("|---|---:|---:|---:|---:|")
    for row in summary:
        print(
            f"| {row['metric']} "
            f"| {row['baseline_mean']:.4f} "
            f"| {row['proposed_mean']:.4f} "
            f"| {row['mean_difference']:.4f} "
            f"| {row['p_value_one_sided']:.6f} |"
        )


def main():
    args = parse_args()
    catalog = load_tracks(args.catalog)
    rows, summary = evaluate(
        catalog=catalog,
        cases=args.cases,
        history_size=args.history_size,
        top_k=args.top_k,
        seed=args.seed,
        permutations=args.permutations,
    )

    if args.csv_out:
        write_csv(args.csv_out, rows)

    print_summary(
        summary=summary,
        cases=args.cases,
        history_size=args.history_size,
        top_k=args.top_k,
        seed=args.seed,
        permutations=args.permutations,
    )


if __name__ == "__main__":
    main()
