"""
Computes caption phrases associated with higher reach ("lift"), for the
Power BI dashboard's phrase visual.

Depends on clean_data.py's output (caption_clean). Run standalone:
python generate_phrase_lift.py
"""

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

CLEAN_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "shutterbug_posts_clean.csv"
PHRASE_LIFT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "phrase_lift.csv"

MIN_PHRASE_DF = 1  # min posts a phrase must appear in to be considered (matches EDA)


def load_clean_data(path: Path) -> pd.DataFrame:
    """
    Load the cleaned posts data.

    Args:
        path: Path to the cleaned CSV (output of clean_data.py).
    Returns:
        Cleaned DataFrame.
    """
    if not path.exists():
        raise FileNotFoundError(f"Cleaned data file not found: {path}. Run clean_data.py first.")
    return pd.read_csv(path)


def compute_phrase_lift(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract candidate phrases (1-3 words) from captions and compute each
    phrase's "lift": the ratio of median reach for posts containing the
    phrase vs. the overall median reach.

    Args:
        df: Cleaned DataFrame with a caption_clean column.
    Returns:
        DataFrame with one row per candidate phrase: posts_with_phrase,
        median_reach_with, overall_median_reach, lift. Not yet deduped.
    """
    # Unigrams included so single-word band names aren't excluded; English
    # stopword list filters out function words
    vectorizer = CountVectorizer(
        ngram_range=(1, 3),
        stop_words="english",
        max_features=100,
        min_df=MIN_PHRASE_DF,
        token_pattern=r"\b[a-zA-Z]+\b",
    )
    phrase_counts = vectorizer.fit_transform(df["caption_clean"].fillna(""))
    phrase_counts_array = phrase_counts.toarray()
    phrase_names = list(vectorizer.get_feature_names_out())

    overall_median_reach = df["reach"].median()

    results = []
    for i, phrase in enumerate(phrase_names):
        contains = phrase_counts_array[:, i] > 0
        n_posts = contains.sum()
        if n_posts < MIN_PHRASE_DF:
            continue
        median_with = df.loc[contains, "reach"].median()
        lift = median_with / overall_median_reach if overall_median_reach > 0 else np.nan
        results.append({
            "phrase": phrase,
            "posts_with_phrase": n_posts,
            "median_reach_with": median_with,
            "overall_median_reach": overall_median_reach,
            "lift": lift,
        })

    return pd.DataFrame(results), phrase_names, phrase_counts_array


def dedupe_phrase_fragments(lift_df: pd.DataFrame, phrase_names: list, phrase_counts_array: np.ndarray) -> pd.DataFrame:
    """
    Collapse phrases that appear in the exact same set of posts down to
    just the longest phrase.

    Args:
        lift_df: Output of compute_phrase_lift, before deduping.
        phrase_names: All phrase names considered by the vectorizer.
        phrase_counts_array: Dense phrase-occurrence matrix from the vectorizer.
    Returns:
        lift_df filtered down to one representative row per redundant group,
        sorted by lift descending.
    """
    phrase_to_posts = {
        phrase: tuple(phrase_counts_array[:, i] > 0)
        for i, phrase in enumerate(phrase_names)
    }

    groups = defaultdict(list)
    for phrase, posts_signature in phrase_to_posts.items():
        if phrase in lift_df["phrase"].values:  # only phrases that passed min_df etc.
            groups[posts_signature].append(phrase)

    representative_phrases = {
        max(phrases_in_group, key=len)
        for phrases_in_group in groups.values()
    }

    return lift_df[lift_df["phrase"].isin(representative_phrases)].sort_values("lift", ascending=False)


def save_phrase_lift(df: pd.DataFrame, path: Path) -> None:
    """
    Write the phrase-lift table to disk for Power BI to import.

    Args:
        df: Deduped phrase-lift DataFrame.
        path: Destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved phrase lift table to {path} ({len(df)} phrases).")


def main():
    df = load_clean_data(CLEAN_DATA_PATH)
    lift_df, phrase_names, phrase_counts_array = compute_phrase_lift(df)
    deduped_lift_df = dedupe_phrase_fragments(lift_df, phrase_names, phrase_counts_array)
    save_phrase_lift(deduped_lift_df, PHRASE_LIFT_PATH)


if __name__ == "__main__":
    main()