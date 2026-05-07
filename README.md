# CIS 530 Playlist Recommender

Content-based music recommendation project for CIS 530. The project builds a
custom playlist recommender that creates a user profile from seed tracks, scores
candidate songs with explicit feature-based terms, and evaluates the resulting
ranked recommendations against baseline and ablated systems.

## Project Summary

The motivation for this project was dissatisfaction with opaque playlist
recommendations from platforms such as Spotify. Instead of relying on a
black-box recommender, this project implements an inspectable recommendation
pipeline where each candidate song score is based on known features and scoring
terms.

The recommender uses:

- numeric audio-style features: danceability, energy, valence, tempo, popularity
- metadata features: artist and genre
- a known-song penalty to avoid repeating seed tracks
- a repeated-artist penalty to improve recommendation diversity
- a novelty bonus to reduce dependence on only globally popular songs

## Course Alignment

- Methodological pillar: Applied AI Systems
- Category track: Track 3, Machine Learning and Probabilistic Models
- Core task: represent songs as features, estimate recommendation relevance,
  rank candidates, and evaluate against baselines

## Repository Structure

```text
python-recommender/
  src/
    build_user_profile.py       Builds a profile from seed tracks
    load_catalog.py             Loads and normalizes the song catalog
    recommend.py                Full feature-weighted recommender
    recommend_for_user.py       Generates recommendations for a user profile
    evaluate_baseline.py        Early baseline evaluation script
    evaluate_recommender.py     Full recommender vs popularity baseline
    evaluate_suite.py           Baselines, ablations, statistical tests
  data/
    evaluation_results.csv
    evaluation_suite/           Main evaluation outputs
    evaluation_suite_smoke/     Smaller smoke-test evaluation outputs
    sample_catalog.csv
    sample_user_top_tracks.csv
  kaggledata/
    dataset.csv                 Song catalog used for evaluation
```

## Recommender Method

The full recommender builds a profile from seed tracks by averaging numeric
features and counting seed genres and artists. Candidate songs are then ranked
using:

```text
score(c) =
  S_feature(c, p)
  + B_genre(c)
  + B_artist(c)
  + B_novelty(c)
  - P_known(c)
  - P_repeated_artist(c)
```

where `c` is a candidate song and `p` is the seed-track profile.

The numeric feature weights are:

| Feature | Weight |
|---|---:|
| Danceability | 0.22 |
| Energy | 0.22 |
| Valence | 0.18 |
| Tempo | 0.18 |
| Popularity | 0.20 |

## Evaluation

The main evaluation compares the full recommender against:

- popularity baseline
- genre-popularity baseline
- feature-only ablation
- feature-plus-genre ablation

The evaluation uses five random seeds with 20 sampled recommendation cases per
seed, for 100 paired evaluation cases. Statistical comparisons use one-sided
paired permutation tests and Wilcoxon signed-rank tests interpreted at
`alpha = 0.05`.

Primary metrics include:

- composite relevance
- profile similarity
- genre match rate
- artist diversity
- mean popularity

Main evaluation outputs are stored in:

```text
python-recommender/data/evaluation_suite/
```

## Running the Evaluation

From the repository root:

```powershell
cd python-recommender
pip install -r requirements.txt
python src/evaluate_suite.py
```

The script writes updated CSV outputs to:

```text
python-recommender/data/evaluation_suite/
```

To run the smaller smoke-test style evaluation, use fewer cases/seeds:

```powershell
cd python-recommender
pip install -r requirements.txt
python src/evaluate_suite.py --seeds 530 --cases-per-seed 5 --out-dir data/evaluation_suite_smoke
```

The smoke-test command is intended for a quick environment check. The saved
results in `data/evaluation_suite/` were generated with the full evaluation
configuration used in the final report.

## Final Deliverables

The final written report, slides, and GenAI audit log should be committed to
this repository for the final deliverable according to the course instructions.
