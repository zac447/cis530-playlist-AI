import argparse
import csv
import heapq
import math
import random
import statistics
from pathlib import Path

from build_user_profile import build_user_profile
from load_catalog import load_tracks
from recommend import FEATURE_WEIGHTS, NUMERIC_FIELDS, recommend_tracks


DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "kaggledata" / "dataset.csv"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run baseline, ablation, and seed-robustness evaluations for the playlist recommender."
    )
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to the Kaggle song catalog CSV.")
    parser.add_argument("--seeds", default="530,531,532,533,534", help="Comma-separated random seeds.")
    parser.add_argument("--cases-per-seed", type=int, default=20, help="Sampled user profiles per seed.")
    parser.add_argument("--history-size", type=int, default=5, help="Tracks used to construct each user profile.")
    parser.add_argument("--top-k", type=int, default=10, help="Recommendations per evaluation case.")
    parser.add_argument("--permutations", type=int, default=10000, help="Permutation samples for p-values.")
    parser.add_argument("--out-dir", default="python-recommender/data/evaluation_suite", help="Output directory.")
    return parser.parse_args()


def track_key(track):
    return (
        (track.get("track_name") or "").strip().lower(),
        (track.get("artists") or "").strip().lower(),
    )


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


def feature_score(track, user_profile):
    score = 0.0
    for field_name in NUMERIC_FIELDS:
        user_value = float(user_profile["averages"].get(field_name, 0.0) or 0.0)
        candidate_value = float(track.get(field_name, 0.0) or 0.0)
        score += FEATURE_WEIGHTS[field_name] * (
            1.0 - normalized_difference(field_name, user_value, candidate_value)
        )
    return score


def candidate_pool(catalog, user_history):
    known = {track_key(track) for track in user_history}
    return [track for track in catalog if track_key(track) not in known]


def top_by_score(candidates, top_k, score_fn):
    return heapq.nlargest(top_k, candidates, key=score_fn)


def popularity_baseline(catalog, user_history, user_profile, top_k):
    del user_profile
    candidates = candidate_pool(catalog, user_history)
    return top_by_score(candidates, top_k, lambda track: float(track.get("popularity", 0.0) or 0.0))


def genre_popularity_baseline(catalog, user_history, user_profile, top_k):
    candidates = candidate_pool(catalog, user_history)
    user_genres = set(user_profile["genre_counts"].keys())
    genre_candidates = [
        track for track in candidates
        if (track.get("track_genre") or "").strip().lower() in user_genres
    ]
    if len(genre_candidates) >= top_k:
        candidates = genre_candidates
    return top_by_score(candidates, top_k, lambda track: float(track.get("popularity", 0.0) or 0.0))


def feature_only(catalog, user_history, user_profile, top_k):
    candidates = candidate_pool(catalog, user_history)
    return top_by_score(candidates, top_k, lambda track: feature_score(track, user_profile))


def feature_plus_genre(catalog, user_history, user_profile, top_k):
    candidates = candidate_pool(catalog, user_history)
    user_genres = set(user_profile["genre_counts"].keys())

    def score(track):
        genre = (track.get("track_genre") or "").strip().lower()
        return feature_score(track, user_profile) + (0.24 if genre in user_genres else 0.0)

    return top_by_score(candidates, top_k, score)


def index_catalog(catalog):
    by_track_id = {}
    by_name_artist = {}
    for track in catalog:
        track_id = track.get("track_id", "")
        if track_id:
            by_track_id[track_id] = track
        by_name_artist[track_key(track)] = track
    return by_track_id, by_name_artist


def resolve_recommendations(scored_recommendations, by_track_id, by_name_artist):
    resolved = []
    for recommendation in scored_recommendations:
        track = by_track_id.get(recommendation.get("track_id", ""))
        if track is None:
            track = by_name_artist.get(track_key(recommendation))
        if track is not None:
            resolved.append(track)
    return resolved


def full_zactify(catalog, user_history, user_profile, top_k, indexes):
    del user_history
    by_track_id, by_name_artist = indexes
    scored = recommend_tracks(catalog, user_profile, top_k=top_k)
    return resolve_recommendations(scored, by_track_id, by_name_artist)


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
    similarities = [profile_similarity(track, user_profile) for track in recommendations]
    genre_matches = [
        1.0 if (track.get("track_genre") or "").strip().lower() in user_genres else 0.0
        for track in recommendations
    ]

    profile_similarity_mean = statistics.mean(similarities)
    genre_match_rate = statistics.mean(genre_matches)

    artist_diversity = len(set(artists)) / len(artists)

    return {
        "profile_similarity": profile_similarity_mean,
        "genre_match_rate": genre_match_rate,
        "artist_diversity": artist_diversity,
        "mean_popularity": statistics.mean(float(track.get("popularity", 0.0) or 0.0) for track in recommendations),
        "composite_relevance": (
            (0.60 * profile_similarity_mean)
            + (0.25 * genre_match_rate)
            + (0.15 * artist_diversity)
        ),
    }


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


def normal_survival(value):
    return 0.5 * math.erfc(value / math.sqrt(2.0))


def average_ranks(values):
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    index = 0

    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1

        average_rank = (index + 1 + end) / 2.0
        for ordered_index in range(index, end):
            original_index = ordered[ordered_index][0]
            ranks[original_index] = average_rank

        index = end

    return ranks


def wilcoxon_signed_rank_p_value(differences):
    nonzero = [difference for difference in differences if difference != 0.0]
    n = len(nonzero)
    if n == 0:
        return 1.0

    absolute_differences = [abs(difference) for difference in nonzero]
    ranks = average_ranks(absolute_differences)
    positive_rank_sum = sum(
        rank for rank, difference in zip(ranks, nonzero)
        if difference > 0.0
    )

    expected = n * (n + 1) / 4.0
    variance = n * (n + 1) * (2 * n + 1) / 24.0
    if variance <= 0.0:
        return 1.0

    z_score = (positive_rank_sum - expected - 0.5) / math.sqrt(variance)
    return normal_survival(z_score)


def confidence_interval_95(values):
    if len(values) < 2:
        return 0.0
    return 1.96 * statistics.stdev(values) / math.sqrt(len(values))


def mean(values):
    return statistics.mean(values) if values else 0.0


def evaluate_all(catalog, seeds, cases_per_seed, history_size, top_k, permutations):
    indexes = index_catalog(catalog)
    by_genre = group_tracks_by_genre(catalog, history_size + top_k)
    eligible_genres = sorted(by_genre)
    if not eligible_genres:
        raise ValueError("No genres contain enough tracks for evaluation.")

    systems = {
        "popularity_baseline": popularity_baseline,
        "genre_popularity_baseline": genre_popularity_baseline,
        "feature_only_ablation": feature_only,
        "feature_genre_ablation": feature_plus_genre,
    }

    case_rows = []
    system_metric_rows = []

    for seed in seeds:
        rng = random.Random(seed)
        for case_number in range(1, cases_per_seed + 1):
            genre = rng.choice(eligible_genres)
            user_history = rng.sample(by_genre[genre], history_size)
            user_profile = build_user_profile(user_history)
            case_id = f"{seed}-{case_number:02d}"

            outputs = {
                name: system(catalog, user_history, user_profile, top_k)
                for name, system in systems.items()
            }
            outputs["full_zactify"] = full_zactify(catalog, user_history, user_profile, top_k, indexes)

            for system_name, recommendations in outputs.items():
                metrics = playlist_metrics(recommendations, user_profile)
                row = {
                    "seed": seed,
                    "case": case_number,
                    "case_id": case_id,
                    "sampled_genre": genre,
                    "system": system_name,
                }
                row.update(metrics)
                system_metric_rows.append(row)

            case_rows.append({
                "seed": seed,
                "case": case_number,
                "case_id": case_id,
                "sampled_genre": genre,
            })

    metric_names = [
        "composite_relevance",
        "profile_similarity",
        "genre_match_rate",
        "artist_diversity",
        "mean_popularity",
    ]
    comparisons = [
        ("full_zactify", "popularity_baseline"),
        ("full_zactify", "genre_popularity_baseline"),
        ("full_zactify", "feature_only_ablation"),
        ("full_zactify", "feature_genre_ablation"),
    ]

    by_system = {}
    for row in system_metric_rows:
        by_system.setdefault(row["system"], []).append(row)

    summary_rows = []
    for system_name, rows in sorted(by_system.items()):
        for metric_name in metric_names:
            values = [row[metric_name] for row in rows]
            summary_rows.append({
                "system": system_name,
                "metric": metric_name,
                "mean": mean(values),
                "ci95": confidence_interval_95(values),
            })

    comparison_rows = []
    permutation_rng = random.Random(999)
    by_system_case = {
        (row["system"], row["case_id"]): row
        for row in system_metric_rows
    }
    case_ids = [row["case_id"] for row in case_rows]

    for proposed_name, baseline_name in comparisons:
        for metric_name in metric_names:
            differences = [
                by_system_case[(proposed_name, case_id)][metric_name]
                - by_system_case[(baseline_name, case_id)][metric_name]
                for case_id in case_ids
            ]
            comparison_rows.append({
                "proposed": proposed_name,
                "baseline": baseline_name,
                "metric": metric_name,
                "proposed_mean": mean(
                    by_system_case[(proposed_name, case_id)][metric_name]
                    for case_id in case_ids
                ),
                "baseline_mean": mean(
                    by_system_case[(baseline_name, case_id)][metric_name]
                    for case_id in case_ids
                ),
                "mean_difference": mean(differences),
                "p_value_one_sided": paired_permutation_p_value(differences, permutations, permutation_rng),
                "wilcoxon_p_value_one_sided": wilcoxon_signed_rank_p_value(differences),
            })

    seed_rows = []
    for seed in seeds:
        for system_name in sorted(by_system):
            rows = [
                row for row in system_metric_rows
                if row["seed"] == seed and row["system"] == system_name
            ]
            seed_rows.append({
                "seed": seed,
                "system": system_name,
                "composite_relevance": mean(row["composite_relevance"] for row in rows),
                "profile_similarity": mean(row["profile_similarity"] for row in rows),
                "genre_match_rate": mean(row["genre_match_rate"] for row in rows),
                "artist_diversity": mean(row["artist_diversity"] for row in rows),
                "mean_popularity": mean(row["mean_popularity"] for row in rows),
            })

    return system_metric_rows, summary_rows, comparison_rows, seed_rows


def write_csv(path, rows):
    if not rows:
        return
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_table(title, headers, rows):
    print(title)
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join("---" for _ in headers) + "|")
    for row in rows:
        print("| " + " | ".join(row) + " |")
    print("")


def print_report(summary_rows, comparison_rows, seed_rows, seeds, cases_per_seed, top_k):
    print("Zactify evaluation suite")
    print(f"- seeds: {', '.join(str(seed) for seed in seeds)}")
    print(f"- cases per seed: {cases_per_seed}")
    print(f"- total paired cases: {len(seeds) * cases_per_seed}")
    print(f"- recommendations per case: {top_k}")
    print("")

    primary = [
        row for row in comparison_rows
        if row["proposed"] == "full_zactify"
        and row["baseline"] == "popularity_baseline"
        and row["metric"] in ("composite_relevance", "profile_similarity", "genre_match_rate", "artist_diversity")
    ]
    print_table(
        "Primary statistical comparison: full Zactify vs popularity baseline",
        ["Metric", "Baseline", "Full Zactify", "Difference", "Permutation p", "Wilcoxon p"],
        [
            [
                row["metric"],
                f"{row['baseline_mean']:.4f}",
                f"{row['proposed_mean']:.4f}",
                f"{row['mean_difference']:.4f}",
                f"{row['p_value_one_sided']:.6f}",
                f"{row['wilcoxon_p_value_one_sided']:.6f}",
            ]
            for row in primary
        ],
    )

    ablation = [
        row for row in comparison_rows
        if row["proposed"] == "full_zactify"
        and row["metric"] == "composite_relevance"
    ]
    print_table(
        "Ablation comparison on composite relevance",
        ["Comparator", "Comparator mean", "Full Zactify", "Difference", "Permutation p", "Wilcoxon p"],
        [
            [
                row["baseline"],
                f"{row['baseline_mean']:.4f}",
                f"{row['proposed_mean']:.4f}",
                f"{row['mean_difference']:.4f}",
                f"{row['p_value_one_sided']:.6f}",
                f"{row['wilcoxon_p_value_one_sided']:.6f}",
            ]
            for row in ablation
        ],
    )

    seed_summary = [
        row for row in seed_rows
        if row["system"] in ("popularity_baseline", "full_zactify")
    ]
    print_table(
        "Seed robustness: composite relevance by seed",
        ["Seed", "System", "Composite relevance", "Profile similarity", "Genre match"],
        [
            [
                str(row["seed"]),
                row["system"],
                f"{row['composite_relevance']:.4f}",
                f"{row['profile_similarity']:.4f}",
                f"{row['genre_match_rate']:.4f}",
            ]
            for row in seed_summary
        ],
    )


def main():
    args = parse_args()
    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    catalog = load_tracks(args.catalog)
    metric_rows, summary_rows, comparison_rows, seed_rows = evaluate_all(
        catalog=catalog,
        seeds=seeds,
        cases_per_seed=args.cases_per_seed,
        history_size=args.history_size,
        top_k=args.top_k,
        permutations=args.permutations,
    )

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "per_case_metrics.csv", metric_rows)
    write_csv(out_dir / "system_summary.csv", summary_rows)
    write_csv(out_dir / "statistical_comparisons.csv", comparison_rows)
    write_csv(out_dir / "seed_robustness.csv", seed_rows)
    print_report(summary_rows, comparison_rows, seed_rows, seeds, args.cases_per_seed, args.top_k)


if __name__ == "__main__":
    main()
