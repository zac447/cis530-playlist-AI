import argparse
import json
import re
import sys
from pathlib import Path

from build_user_profile import build_user_profile
from load_catalog import load_tracks
from recommend import recommend_tracks


DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "kaggledata" / "dataset.csv"


def normalize_key(value):
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def build_catalog_indexes(catalog):
    by_track_id = {}
    by_name_artist = {}

    for track in catalog:
        track_id = normalize_key(track.get("track_id", ""))
        if track_id:
            by_track_id[track_id] = track

        track_name = normalize_key(track.get("track_name", ""))
        artists = [
            normalize_key(artist)
            for artist in (track.get("artists", "") or "").split(";")
            if normalize_key(artist)
        ]

        for artist in artists:
            by_name_artist[(track_name, artist)] = track

    return by_track_id, by_name_artist


def match_user_tracks(user_tracks, by_track_id, by_name_artist):
    matched = []
    seen_ids = set()

    for user_track in user_tracks:
        track = None
        spotify_id = normalize_key(user_track.get("spotifyTrackId", ""))

        if spotify_id:
            track = by_track_id.get(spotify_id)

        if track is None:
            user_name = normalize_key(user_track.get("name", ""))
            user_artist = normalize_key(user_track.get("artistName", ""))
            track = by_name_artist.get((user_name, user_artist))

        if track is None:
            continue

        track_id = track.get("track_id", "")
        if track_id in seen_ids:
            continue

        seen_ids.add(track_id)
        matched.append(track)

    return matched


def parse_args():
    parser = argparse.ArgumentParser(description="Recommend Spotify-playable Kaggle tracks for a user's Spotify profile.")
    parser.add_argument("--catalog", default=str(DEFAULT_CATALOG), help="Path to the Kaggle track CSV.")
    parser.add_argument("--user-tracks", required=True, help="Path to JSON file containing Spotify top tracks.")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to return.")
    return parser.parse_args()


def main():
    args = parse_args()

    catalog = load_tracks(args.catalog)

    with Path(args.user_tracks).open("r", encoding="utf-8-sig") as handle:
        user_tracks = json.load(handle)

    by_track_id, by_name_artist = build_catalog_indexes(catalog)
    user_history = match_user_tracks(user_tracks, by_track_id, by_name_artist)

    if not user_history:
        print(json.dumps({
            "matchedUserTrackCount": 0,
            "recommendations": [],
            "error": "No Spotify top tracks could be matched to the Kaggle catalog."
        }))
        return 2

    user_profile = build_user_profile(user_history)
    recommendations = recommend_tracks(catalog, user_profile, top_k=args.top_k)

    playable = [
        recommendation
        for recommendation in recommendations
        if recommendation.get("spotify_uri")
    ]

    print(json.dumps({
        "matchedUserTrackCount": len(user_history),
        "recommendations": playable
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
