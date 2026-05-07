import argparse
from pathlib import Path

from build_user_profile import build_user_profile
from load_catalog import load_tracks
from recommend import recommend_tracks


DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "kaggledata" / "dataset.csv"
DEFAULT_USER_HISTORY = Path(__file__).resolve().parent.parent / "data" / "sample_user_top_tracks.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Run the CIS 530 playlist baseline recommender.")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to the candidate song CSV.")
    parser.add_argument("--user-history", default=str(DEFAULT_USER_HISTORY), help="Path to the user-history CSV.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of recommendations to return.")
    return parser.parse_args()


def main():
    args = parse_args()

    catalog = load_tracks(args.catalog)
    user_history = load_tracks(args.user_history)
    user_profile = build_user_profile(user_history)
    recommendations = recommend_tracks(catalog, user_profile, top_k=args.top_k)

    print("Baseline recommender summary")
    print(f"- catalog size: {len(catalog)}")
    print(f"- user history size: {len(user_history)}")
    print(f"- requested recommendations: {args.top_k}")
    print("")

    if not recommendations:
        print("No recommendations were produced.")
        return

    print("Top recommendations")
    for index, recommendation in enumerate(recommendations, start=1):
        components = recommendation["components"]
        print(
            f"{index}. {recommendation['track_name']} - {recommendation['artists']} "
            f"[genre={recommendation['track_genre']}, score={recommendation['score']}, "
            f"uri={recommendation['spotify_uri']}]"
        )
        print(
            "   "
            f"feature={components['feature_similarity']} "
            f"genre_bonus={components['genre_bonus']} "
            f"artist_bonus={components['artist_bonus']} "
            f"novelty_bonus={components['novelty_bonus']} "
            f"known_penalty={components['known_song_penalty']} "
            f"repeat_artist_penalty={components['repeated_artist_penalty']}"
        )


if __name__ == "__main__":
    main()
