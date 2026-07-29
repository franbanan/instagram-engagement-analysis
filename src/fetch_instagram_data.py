"""
Instagram Business Account Data Fetcher
-----------------------------------------
Pulls all posts + engagement insights for one or more Instagram Business
accounts via the Meta Graph API, and saves them to CSV.

Each account needs:
- An Instagram Business Account ID  (see setup steps we already covered)
- A long-lived Page access token with instagram_basic + instagram_manage_insights

"""

import os
import time
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()  # reads variables from a local .env file

API_VERSION = "v21.0"
BASE_URL = f"https://graph.instagram.com/{API_VERSION}"

# ACCOUNT CONFIG
ACCOUNTS = [
    {
        "name": "shutterbug", 
        "ig_id": os.environ.get("IG_ACCOUNT_1_ID"),
        "token": os.environ.get("IG_ACCOUNT_1_TOKEN"),
    },
]

# Fields pulled directly from the media object
MEDIA_FIELDS = (
    "id,caption,media_type,media_product_type,timestamp,permalink,"
    "like_count,comments_count"
)

# Valid insight metrics differ by media type
INSIGHT_METRICS_BY_TYPE = {
    "IMAGE": ["reach", "saved", "shares", "profile_visits", "profile_activity"],
    "CAROUSEL_ALBUM": ["reach", "saved", "shares", "profile_visits", "profile_activity"],
    "VIDEO": ["reach", "saved", "shares", "profile_visits", "profile_activity"],
    "REELS": ["reach", "saved", "shares", "profile_visits", "profile_activity"],
}


def get_all_media(ig_id: str, token: str) -> list[dict]:
    """Paginate through every post on the account."""
    media = []
    url = f"{BASE_URL}/{ig_id}/media"
    params = {"fields": MEDIA_FIELDS, "access_token": token, "limit": 50}


    # Follow pagination until Instagram stops returning a `next` URL
    while url:
        resp = requests.get(url, params=params)
        data = resp.json()

        if "error" in data:
            print(f"  ERROR fetching media list: {data['error'].get('message')}")
            break

        media.extend(data.get("data", []))

        next_page = data.get("paging", {}).get("next")
        url = next_page
        params = {} # already encoded in next_page
        time.sleep(0.3) # stay under rate limits

    return media


def _request_insights(url: str, metrics: list[str], token: str) -> dict:
    """Make a single insights API call for the given metric list. Returns (data, ok)."""
    params = {"metric": ",".join(metrics), "access_token": token}
    for attempt in range(3):
        try:
            resp = requests.get(url, params=params, timeout=15)
            data = resp.json()
            return data
        except requests.exceptions.RequestException:
            if attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            return {"error": {"message": "network error"}}
    return {"error": {"message": "unknown"}}


def get_insights(media_id: str, media_type: str, media_product_type: str, token: str) -> dict:
    """Fetch available insight metrics for a single post.
    """
    metric_key = media_product_type if media_product_type in INSIGHT_METRICS_BY_TYPE else media_type
    metrics = INSIGHT_METRICS_BY_TYPE.get(metric_key, ["reach", "saved", "shares"])
    url = f"{BASE_URL}/{media_id}/insights"

    data = _request_insights(url, metrics, token)

    if "error" in data:
        # Batch failed - retry metric-by-metric, keeping whatever succeeds
        result = {}
        for metric in metrics:
            single = _request_insights(url, [metric], token)
            if "error" not in single:
                for item in single.get("data", []):
                    values = item.get("values", [])
                    if values:
                        result[item.get("name")] = values[0].get("value")
        return result

    result = {}
    for item in data.get("data", []):
        name = item.get("name")
        values = item.get("values", [])
        if values:
            result[name] = values[0].get("value")
    return result


def fetch_account(account: dict) -> pd.DataFrame:
    name, ig_id, token = account["name"], account["ig_id"], account["token"]

    if not ig_id or not token:
        print(f"Skipping '{name}': missing IG_ID or TOKEN environment variable.")
        return pd.DataFrame()

    print(f"Fetching posts for '{name}'...")
    media = get_all_media(ig_id, token)
    print(f"  Found {len(media)} posts. Fetching insights for each...")

    os.makedirs("data/raw", exist_ok=True)
    checkpoint_path = f"data/raw/{name}_posts.csv"

    rows = []
    for i, post in enumerate(media, 1):
        insights = get_insights(
            post["id"], post.get("media_type", ""), post.get("media_product_type", ""), token
        )
        rows.append({
            "account": name,
            "post_id": post.get("id"),
            "timestamp": post.get("timestamp"),
            "media_type": post.get("media_type"),
            "media_product_type": post.get("media_product_type"),
            "caption": post.get("caption", ""),
            "permalink": post.get("permalink"),
            "like_count": post.get("like_count"),
            "comments_count": post.get("comments_count"),
            "reach": insights.get("reach"),
            "saved": insights.get("saved"),
            "shares": insights.get("shares"),
            "profile_visits": insights.get("profile_visits"),
        })
        if i % 25 == 0:
            print(f"    ...{i}/{len(media)}")
            pd.DataFrame(rows).to_csv(checkpoint_path, index=False)  # checkpoint in case of crash
        time.sleep(0.2)

    return pd.DataFrame(rows)


def main():
    os.makedirs("data/raw", exist_ok=True)
    all_dfs = []

    for account in ACCOUNTS:
        df = fetch_account(account)
        if not df.empty:
            out_path = f"data/raw/{account['name']}_posts.csv"
            df.to_csv(out_path, index=False)
            print(f"  Saved {len(df)} posts to {out_path}\n")
            all_dfs.append(df)

    if len(all_dfs) > 1:
        combined = pd.concat(all_dfs, ignore_index=True)
        combined.to_csv("data/raw/all_accounts_combined.csv", index=False)
        print(f"Saved combined file with {len(combined)} total posts to data/raw/all_accounts_combined.csv")
    elif not all_dfs:
        print("No data fetched. Check your environment variables and tokens.")


if __name__ == "__main__":
    main()