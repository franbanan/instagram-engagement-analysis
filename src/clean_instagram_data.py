"""
Cleans raw Instagram post data fetched by the fetch script.

Produces a cleaned CSV ready for both the Power BI dashboard and
downstream feature engineering / modeling.
"""

import re
import unicodedata
from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "shutterbug_posts.csv"
CLEAN_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "shutterbug_posts_clean.csv"


def load_raw_data(path: Path) -> pd.DataFrame:
    """
    Load the raw fetched CSV.

    Args:
        path: Path to the raw CSV file.
    Returns:
        Unmodified DataFrame as read from disk.
    """
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found: {path}")
    return pd.read_csv(path)


def normalize_caption(text) -> str:
    """
    Strip decorative Unicode styling (e.g. stylized fonts) and hashtags from
    a caption, then collapse whitespace.

    Args:
        text: Raw caption value (may be NaN/non-string).
    Returns:
        Plain-text, hashtag-free, whitespace-collapsed caption. Empty string
        if input wasn't a string.
    """
    if not isinstance(text, str):
        return ""

    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_text = ascii_text.replace("\n.", " ").replace("\r", " ")
    ascii_text = re.sub(r"#\w+", "", ascii_text)  # strip hashtags entirely
    ascii_text = re.sub(r"\s+", " ", ascii_text).strip()
    return ascii_text


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all cleaning steps identified during EDA.

    Args:
        df: Raw DataFrame as loaded from CSV.
    Returns:
        Cleaned DataFrame.
    """
    df = df.copy()

    # post_id is an identifier: cast to string
    df["post_id"] = df["post_id"].astype(str)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # 3 posts had no caption at all: fill with empty string
    df["caption"] = df["caption"].fillna("")
    df["caption_clean"] = df["caption"].apply(normalize_caption)

    # profile_visits is NaN for Reels, left as NaN

    # Safeguard for repeated runs on fresh fetches: dedupe on post_id, keep
    # first occurrence
    before = len(df)
    df = df.drop_duplicates(subset="post_id", keep="first")
    removed = before - len(df)
    if removed:
        print(f"Removed {removed} duplicate post_id row(s).")

    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def save_clean_data(df: pd.DataFrame, path: Path) -> None:
    """
    Write cleaned data to disk, creating the output directory if needed.

    Args:
        df: Cleaned DataFrame.
        path: Destination CSV path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved cleaned data to {path} ({len(df)} rows).")


def main():
    raw_df = load_raw_data(RAW_DATA_PATH)
    clean_df = clean_data(raw_df)
    save_clean_data(clean_df, CLEAN_DATA_PATH)


if __name__ == "__main__":
    main()