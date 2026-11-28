"""
scraper.py - Everything that talks to Google Play:
  - search apps by name
  - download the newest reviews of one app
"""

import re

import pandas as pd
import requests
import streamlit as st
from google_play_scraper import Sort, reviews, search


def find_featured_app_id(query, lang, country):
    """
    Small fix for a known bug in google-play-scraper:
    the FIRST (featured) search result sometimes comes back with appId = None.
    We open the Google Play search page with requests and read the first app id from its links.
    """
    url = "https://play.google.com/store/search"
    params = {"q": query, "c": "apps", "hl": lang, "gl": country}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    try:
        html = requests.get(url, params=params, headers=headers, timeout=15).text
    except Exception:
        return None
    ids = re.findall(r"/store/apps/details\?id=([\w\.]+)", html)
    if len(ids) == 0:
        return None
    return ids[0]


def search_apps(query, lang, country, n_hits=10):
    """Search Google Play by app name and return a simple list of dicts."""
    results = search(query, lang=lang, country=country, n_hits=n_hits)
    apps = []
    for i, item in enumerate(results):
        # The first result may have no id (library bug) -> try to find it ourselves
        if not item.get("appId") and i == 0:
            item["appId"] = find_featured_app_id(query, lang, country)
        # Still no id -> skip this app
        if not item.get("appId"):
            continue
        apps.append({
            "title": item.get("title", "Unknown"),
            "appId": item["appId"],
            "score": item.get("score"),
            "installs": item.get("installs", ""),
            "icon": item.get("icon"),      # link to the app icon image
        })
    return apps

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_reviews(app_id, app_name, count, lang, country):
    """Download the newest reviews for one app and return a DataFrame."""
    result, _ = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=count)

    if len(result) == 0:
        return pd.DataFrame()   # empty table -> we handle it later

    df = pd.DataFrame(result)
    df = df[["reviewId", "score", "content", "thumbsUpCount", "at"]].copy()
    df["app_name"] = app_name
    return df
