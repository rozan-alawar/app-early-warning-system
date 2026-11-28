"""
Final Project - Mobile App Early Warning System & Dynamic Competitor Analysis
File: app.py

Business journey (one page, top to bottom):
1. Live app search & competitor selection   (google_play_scraper.search)
2. Automated scraping & feature engineering  (google_play_scraper.reviews)
3. Dynamic model benchmarking               (LogisticRegression vs RandomForest)
4. Competitor dashboard & live triage       (st.metric + charts + st.form)
5. Cloud AI executive report & export       (Gemini 2.5 Flash + TXT / CSV download)

Install:
    pip install -r requirements.txt

Run:
    streamlit run app.py
"""

import os
import re

import numpy as np
import pandas as pd
import requests
import streamlit as st
from google_play_scraper import Sort, reviews, search
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="App Early Warning System", page_icon="🚨", layout="wide")

st.title("🚨 Mobile App Early Warning & Competitor Intelligence")
st.markdown(
    "Search any app on **Google Play**, pick your competitors, and the system will "
    "**scrape live reviews**, **train ML models** to detect critical complaints, "
    "and write an **AI executive report**."
)

# The 5 steps of the journey, shown as small boxes under the title
steps = ["🔍 Search", "📥 Scrape", "🤖 Train", "🥊 Compare", "📝 Report"]
step_columns = st.columns(len(steps))
for column, step in zip(step_columns, steps):
    with column, st.container(border=True):
        st.markdown(f"**{step}**")

# Words that usually mean a serious technical problem (English + Arabic)
CRITICAL_WORDS = [
    "crash", "crashes", "bug", "error", "freeze", "stuck", "slow", "not working",
    "doesn't work", "fail", "failed", "login", "payment", "refund", "money",
    "scam", "otp", "update", "loading", "lag", "cancel", "charged", "worst",
    "لا يعمل", "مشكلة", "خطأ", "تعليق", "بطيء", "علق", "فلوس", "استرجاع", "تحديث", "سيء",
]

# The numeric features the models will learn from
FEATURE_COLUMNS = [
    "comment_length",
    "exclamation_count",
    "thumbs_up",
    "critical_words_count",
    "hour",
]

# Streamlit re-runs the whole file after every click,
# so we keep our results in st.session_state to not lose them.
if "app_pool" not in st.session_state:
    st.session_state["app_pool"] = {}      # {"Talabat (com.talabat)": {"title":..., "appId":..., "icon":...}, ...}
if "last_search" not in st.session_state:
    st.session_state["last_search"] = []   # results of the last search (to show as cards)
if "icons" not in st.session_state:
    st.session_state["icons"] = {}         # {"Talabat": "https://...icon.png", ...}
if "data" not in st.session_state:
    st.session_state["data"] = None        # cleaned reviews table
if "report" not in st.session_state:
    st.session_state["report"] = None      # executive report text


# =====================================================================
# Helper functions
# =====================================================================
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


def show_app_cards(apps, tags=None, per_row=5):
    """
    Show apps as small cards: icon + name + rating.
    tags (optional) = a small text under each card, e.g. "🏠 Our app".
    """
    for start in range(0, len(apps), per_row):
        columns = st.columns(per_row)
        row_apps = apps[start:start + per_row]
        for j, (column, app) in enumerate(zip(columns, row_apps)):
            with column, st.container(border=True):
                if app.get("icon"):
                    st.image(app["icon"], width=56)
                st.markdown(f"**{app['title']}**")
                if app.get("score"):
                    st.caption(f"⭐ {app['score']:.1f}  ·  {app.get('installs', '')}")
                else:
                    st.caption(f"No rating  ·  {app.get('installs', '')}")
                if tags is not None:
                    st.markdown(tags[start + j])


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


def clean_text(text):
    """Lowercase, remove links, and remove extra spaces."""
    text = str(text).lower()
    text = re.sub(r"http\S+", " ", text)   # remove URLs
    text = re.sub(r"\s+", " ", text)       # many spaces -> one space
    return text.strip()


def count_critical_words(text):
    """How many critical words appear in the comment."""
    total = 0
    for word in CRITICAL_WORDS:
        if word in text:
            total += 1
    return total


def build_features(df):
    """Clean the merged table and engineer the numeric features + target."""
    df = df.copy()

    # 1) Cleaning
    df = df.drop_duplicates(subset="reviewId")
    df["content"] = df["content"].fillna("")
    df["clean_content"] = df["content"].apply(clean_text)
    df = df[df["clean_content"] != ""]          # drop reviews with no text
    df = df.dropna(subset=["score"])

    # 2) Feature engineering
    df["comment_length"] = df["clean_content"].str.len()
    df["exclamation_count"] = df["content"].str.count("!")
    df["thumbs_up"] = df["thumbsUpCount"].fillna(0).astype(int)
    df["critical_words_count"] = df["clean_content"].apply(count_critical_words)
    df["at"] = pd.to_datetime(df["at"])
    df["hour"] = df["at"].dt.hour

    # 3) Target: 1 = critical complaint (rating 1 or 2 stars)
    df["is_critical"] = (df["score"] <= 2).astype(int)

    columns_order = ["app_name", "reviewId", "score", "content", "clean_content", "at"]
    columns_order = columns_order + FEATURE_COLUMNS + ["is_critical"]
    return df[columns_order].reset_index(drop=True)


def make_model_input(df, model_columns=None):
    """Numeric features + one-hot encoded app_name (same idea as get_dummies in class)."""
    X = df[FEATURE_COLUMNS + ["app_name"]]
    X = pd.get_dummies(X, columns=["app_name"], dtype=int)
    if model_columns is not None:
        # Make sure a single new comment has exactly the same columns as training
        X = X.reindex(columns=model_columns, fill_value=0)
    return X


def train_and_compare(df):
    """Train LogisticRegression vs RandomForest and pick the highest Recall."""
    X = make_model_input(df)
    y = df["is_critical"]

    # Use stratify only if each class has at least 2 rows
    use_stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=use_stratify
    )

    # class_weight="balanced" helps the models notice the (usually fewer) critical reviews
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42),
    }

    rows = []
    matrices = {}
    trained = {}
    for algo_name, clf in candidates.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        rows.append({
            "Model": algo_name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds, zero_division=0),
            "Recall": recall_score(y_test, preds, zero_division=0),
        })
        matrices[algo_name] = confusion_matrix(y_test, preds, labels=[0, 1])
        trained[algo_name] = clf

    results_df = pd.DataFrame(rows)

    # Winner = highest Recall (if equal, the higher Accuracy wins)
    results_df = results_df.sort_values(by=["Recall", "Accuracy"], ascending=False).reset_index(drop=True)
    best_name = results_df.loc[0, "Model"]
    best_model = trained[best_name]

    # Feature importance for explainability
    if hasattr(best_model, "feature_importances_"):
        importance = pd.Series(best_model.feature_importances_, index=X.columns)
    else:
        importance = pd.Series(np.abs(best_model.coef_[0]), index=X.columns)
    importance = importance.sort_values(ascending=False)

    return {
        "results": results_df,
        "matrices": matrices,
        "best_name": best_name,
        "best_model": best_model,
        "columns": X.columns.tolist(),
        "importance": importance,
        "test_size": len(y_test),
    }


def top_complaint_words(df, app_name, top_n=5):
    """Most frequent critical words inside the critical reviews of one app."""
    critical_texts = df[(df["app_name"] == app_name) & (df["is_critical"] == 1)]["clean_content"]
    counts = {}
    for word in CRITICAL_WORDS:
        n = critical_texts.str.contains(word, regex=False).sum()
        if n > 0:
            counts[word] = int(n)
    counts = sorted(counts.items(), key=lambda pair: pair[1], reverse=True)
    return counts[:top_n]


def get_api_key():
    """Read the Gemini key from Streamlit Secrets (cloud) or environment variable (local)."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass   # no secrets.toml file on this computer
    return os.environ.get("GEMINI_API_KEY")


def build_summary_text(summary_df, main_app, df, best_name, best_recall):
    """Turn the numbers into plain text that we send to Gemini (and use offline)."""
    lines = [f"Our app: {main_app}", f"Best model: {best_name} (Recall {best_recall:.1%})", ""]
    for _, row in summary_df.iterrows():
        words = top_complaint_words(df, row["app_name"])
        words_text = ", ".join(f"{w} ({n})" for w, n in words) if words else "none"
        lines.append(
            f"- {row['app_name']}: reviews={row['reviews']}, avg_rating={row['avg_rating']:.2f}, "
            f"critical_rate={row['critical_rate']:.1f}%, top_complaint_words={words_text}"
        )
    return "\n".join(lines)


def offline_report(summary_df, main_app, df, arabic=False):
    """Simple rule-based report used when Gemini is not available."""
    if arabic:
        return offline_report_ar(summary_df, main_app, df)
    lines = ["EXECUTIVE REPORT (offline rule engine)", "=" * 40, ""]
    main_row = summary_df[summary_df["app_name"] == main_app].iloc[0]
    competitors = summary_df[summary_df["app_name"] != main_app]
    market_rate = competitors["critical_rate"].mean()

    lines.append(f"Our app ({main_app}) critical complaint rate: {main_row['critical_rate']:.1f}%")
    lines.append(f"Competitors average critical rate: {market_rate:.1f}%")
    lines.append("")

    lines.append("1) Competitor technical weaknesses:")
    for _, row in competitors.iterrows():
        words = top_complaint_words(df, row["app_name"], top_n=3)
        words_text = ", ".join(w for w, _ in words) if words else "no clear pattern"
        lines.append(f"   - {row['app_name']}: {row['critical_rate']:.1f}% critical. Main issues: {words_text}")
    lines.append("")

    lines.append("2) Development priorities for our app:")
    our_words = top_complaint_words(df, main_app, top_n=3)
    if len(our_words) == 0:
        lines.append("   - No repeated critical keywords found. Keep monitoring weekly.")
    for word, n in our_words:
        lines.append(f"   - Fix issues related to '{word}' (mentioned in {n} critical reviews).")
    lines.append("")

    lines.append("3) Alert level:")
    if main_row["critical_rate"] > market_rate + 5:
        lines.append("   - HIGH RISK: we are worse than the market. Open a hotfix sprint this week.")
    elif main_row["critical_rate"] > market_rate:
        lines.append("   - MEDIUM RISK: slightly worse than the market. Prioritize top bugs in next release.")
    else:
        lines.append("   - LOW RISK: we are better than the market average. Use it in marketing.")
    return "\n".join(lines)


def offline_report_ar(summary_df, main_app, df):
    """Arabic version of the rule-based report."""
    lines = ["التقرير التنفيذي (محرك القواعد البديل)", "=" * 40, ""]
    main_row = summary_df[summary_df["app_name"] == main_app].iloc[0]
    competitors = summary_df[summary_df["app_name"] != main_app]
    market_rate = competitors["critical_rate"].mean()

    lines.append(f"نسبة الشكاوى الخطيرة في تطبيقنا ({main_app}): {main_row['critical_rate']:.1f}%")
    lines.append(f"متوسط نسبة الشكاوى الخطيرة عند المنافسين: {market_rate:.1f}%")
    lines.append("")

    lines.append("1) نقاط الضعف التقنية عند المنافسين:")
    for _, row in competitors.iterrows():
        words = top_complaint_words(df, row["app_name"], top_n=3)
        words_text = "، ".join(w for w, _ in words) if words else "لا يوجد نمط واضح"
        lines.append(f"   - {row['app_name']}: {row['critical_rate']:.1f}% شكاوى خطيرة. أبرز المشاكل: {words_text}")
    lines.append("")

    lines.append("2) أولويات التطوير لتطبيقنا:")
    our_words = top_complaint_words(df, main_app, top_n=3)
    if len(our_words) == 0:
        lines.append("   - لا توجد كلمات شكاوى متكررة. استمروا بالمراقبة أسبوعياً.")
    for word, n in our_words:
        lines.append(f"   - حل المشاكل المتعلقة بـ '{word}' (ذُكرت في {n} مراجعة خطيرة).")
    lines.append("")

    lines.append("3) مستوى الخطر:")
    if main_row["critical_rate"] > market_rate + 5:
        lines.append("   - خطر عالي: وضعنا أسوأ من السوق. افتحوا sprint لإصلاح عاجل هذا الأسبوع.")
    elif main_row["critical_rate"] > market_rate:
        lines.append("   - خطر متوسط: أسوأ من السوق بقليل. أعطوا الأولوية لأهم الأعطال في الإصدار القادم.")
    else:
        lines.append("   - خطر منخفض: نحن أفضل من متوسط السوق. استفيدوا من ذلك في التسويق.")
    return "\n".join(lines)


def generate_report(summary_text, summary_df, main_app, df, arabic=False):
    """Ask Gemini 2.5 Flash for the report; fall back to offline rules on any problem."""
    api_key = get_api_key()
    if api_key:
        try:
            from google import genai
            client = genai.Client(api_key=api_key, http_options={"timeout": 60000})   # 60 seconds max
            prompt = (
                "You are a senior mobile product analyst. Based on these Google Play review statistics:\n\n"
                f"{summary_text}\n\n"
                "Write a short executive report (max 300 words) with 3 sections:\n"
                "1) Technical weaknesses of each competitor.\n"
                "2) Top 3 development priorities for our app.\n"
                "3) Overall risk level (Low / Medium / High) with one sentence of justification."
            )
            if arabic:
                prompt += (
                    "\n\nWrite the whole report in clear Modern Standard Arabic. "
                    "Keep app names and technical terms (like refund, login, crash) in English."
                )
            # Gemini 2.5 Flash first (project requirement). Google closed it for some new keys,
            # so if it fails we try a newer Flash model.
            last_error = None
            for model_name in ["gemini-2.5-flash", "gemini-3.5-flash", "gemini-3.8-flash"]:
                try:
                    resp = client.models.generate_content(model=model_name, contents=prompt)
                    return f"AI EXECUTIVE REPORT ({model_name})\n" + "=" * 40 + "\n\n" + resp.text
                except Exception as exc:
                    last_error = exc
            st.warning(f"Gemini is not available right now ({last_error}). Using the offline report instead.")
        except Exception as exc:
            st.warning(f"Gemini is not available right now ({exc}). Using the offline report instead.")
    return offline_report(summary_df, main_app, df, arabic)


# =====================================================================
# Sidebar settings
# =====================================================================
st.sidebar.header("⚙️ Settings")
lang = st.sidebar.selectbox("Reviews language", ["en", "ar"])
country = st.sidebar.text_input("Country code", "us")
st.sidebar.caption("Examples: us, ae, sa, eg, jo")

if st.sidebar.button("🗑️ Reset everything"):
    st.session_state["app_pool"] = {}
    st.session_state["last_search"] = []
    st.session_state["icons"] = {}
    st.session_state["data"] = None
    st.session_state["report"] = None
    st.rerun()


# =====================================================================
# 1. Live App Search & Competitor Selection
# =====================================================================
st.header("1️⃣ Search apps & choose competitors")
st.caption("Search as many times as you want — every result is added to the list below.")

search_col, button_col = st.columns([4, 1])
with search_col:
    query = st.text_input("App name", placeholder="e.g. Talabat, Careem, bank ...")
with button_col:
    st.write("")   # small space so the button lines up with the text box
    st.write("")
    search_clicked = st.button("🔍 Search")

if search_clicked:
    if query.strip() == "":
        st.warning("Please type an app name first.")
    else:
        try:
            with st.spinner("Searching Google Play..."):
                found = search_apps(query, lang, country)
            if len(found) == 0:
                st.warning("No apps found. Try another name or country.")
            else:
                for app in found:
                    label = f"{app['title']} ({app['appId']})"
                    st.session_state["app_pool"][label] = app
                st.session_state["last_search"] = found
        except Exception as exc:
            st.error(f"Search failed: {exc}")

# Show the last search results as cards (they stay visible after other clicks)
if len(st.session_state["last_search"]) > 0:
    with st.expander(f"📱 Last search results ({len(st.session_state['last_search'])} apps)", expanded=True):
        show_app_cards(st.session_state["last_search"])

pool = st.session_state["app_pool"]

if len(pool) > 0:
    labels = list(pool.keys())
    pick1, pick2 = st.columns(2)
    with pick1:
        main_label = st.selectbox("🏠 Our app (main app)", labels)
    with pick2:
        competitor_options = [label for label in labels if label != main_label]
        competitor_labels = st.multiselect("🥊 Competitors (choose 2 to 4)", competitor_options, max_selections=4)

    # Preview of the chosen apps with their icons
    chosen_apps = [pool[main_label]] + [pool[label] for label in competitor_labels]
    chosen_tags = ["🏠 **Our app**"] + ["🥊 Competitor"] * len(competitor_labels)
    st.markdown("##### Your selection")
    show_app_cards(chosen_apps, tags=chosen_tags)

    # number_input instead of slider: the slider knob was drawn in the wrong place in some browsers
    review_count = st.number_input("Number of reviews per app (50 - 1000)", min_value=50, max_value=1000, value=200, step=50)

    if st.button("🚀 Fetch reviews & analyze", type="primary"):
        if len(competitor_labels) < 2:
            st.error("Please choose at least 2 competitors.")
        else:
            all_labels = [main_label] + competitor_labels
            all_tables = []
            progress = st.progress(0, text="Starting...")

            for i, label in enumerate(all_labels):
                app_name = pool[label]["title"]
                progress.progress(i / len(all_labels), text=f"Fetching reviews for {app_name}...")
                try:
                    table = fetch_reviews(pool[label]["appId"], app_name, review_count, lang, country)
                except Exception as exc:
                    st.warning(f"Could not fetch {app_name}: {exc}")
                    continue
                if len(table) == 0:
                    st.warning(f"{app_name} has no reviews for this language/country — skipped.")
                    continue
                all_tables.append(table)

            progress.progress(1.0, text="Done!")

            if len(all_tables) == 0:
                st.error("No reviews were downloaded. Try another language or country.")
            else:
                merged = pd.concat(all_tables, ignore_index=True)
                st.session_state["data"] = build_features(merged)
                st.session_state["main_app"] = pool[main_label]["title"]
                st.session_state["report"] = None
                # Remember each app's icon to show it in the dashboard
                st.session_state["icons"] = {pool[label]["title"]: pool[label]["icon"] for label in all_labels}
                st.success(f"Downloaded {len(merged)} reviews from {len(all_tables)} apps.")
else:
    st.info("Start by searching for your app, then search for your competitors.")


# Stop here until we have data
df = st.session_state["data"]
if df is None:
    st.stop()

main_app = st.session_state["main_app"]
if main_app not in df["app_name"].unique():
    st.error("No reviews were found for the main app. Choose another app or country.")
    st.stop()


# =====================================================================
# 2. Automated Scraping & Feature Engineering
# =====================================================================
st.markdown("---")
st.header("2️⃣ Clean data & engineered features")

c1, c2, c3 = st.columns(3)
c1.metric("Total clean reviews", len(df))
c2.metric("Apps analyzed", df["app_name"].nunique())
c3.metric("Critical reviews (≤ 2★)", int(df["is_critical"].sum()))

st.dataframe(
    df[["app_name", "score", "content"] + FEATURE_COLUMNS + ["is_critical"]].head(50),
    width="stretch",
    hide_index=True,
)


# =====================================================================
# 3. Dynamic Model Benchmarking
# =====================================================================
st.markdown("---")
st.header("3️⃣ Model benchmarking (LogisticRegression vs RandomForest)")

# We need both classes (critical + not critical) and enough rows to train
if df["is_critical"].nunique() < 2 or len(df) < 30:
    st.warning(
        "Not enough data to train: we need at least 30 reviews that include both "
        "critical and non-critical ones. Increase the number of reviews or add apps."
    )
    st.stop()

with st.spinner("Training models..."):
    ml = train_and_compare(df)

results_show = ml["results"].copy()
for col in ["Accuracy", "Precision", "Recall"]:
    results_show[col] = results_show[col].map(lambda v: f"{v:.1%}")
st.dataframe(results_show, width="stretch", hide_index=True)

best_recall = ml["results"].loc[0, "Recall"]
st.success(
    f"🏆 Selected model: **{ml['best_name']}** (highest Recall = {best_recall:.1%}). "
    "We prefer Recall because missing a real critical complaint is more expensive than a false alarm."
)

m1, m2 = st.columns(2)
for column, model_name in zip([m1, m2], ml["matrices"].keys()):
    with column:
        st.subheader(f"Confusion Matrix — {model_name}")
        matrix_df = pd.DataFrame(
            ml["matrices"][model_name],
            index=["Actual: Normal", "Actual: Critical"],
            columns=["Predicted: Normal", "Predicted: Critical"],
        )
        st.dataframe(matrix_df, width="stretch")

st.subheader("Top features driving critical predictions")
st.bar_chart(ml["importance"].head(8))


# =====================================================================
# 4. Competitor Dashboard & Live Triage
# =====================================================================
st.markdown("---")
st.header("4️⃣ Competitor dashboard")

summary = df.groupby("app_name").agg(
    reviews=("score", "count"),
    avg_rating=("score", "mean"),
    critical_rate=("is_critical", "mean"),
).reset_index()
summary["critical_rate"] = summary["critical_rate"] * 100

main_row = summary[summary["app_name"] == main_app].iloc[0]

# Put our app first, then the competitors
summary = pd.concat([summary[summary["app_name"] == main_app], summary[summary["app_name"] != main_app]])

# One metric card per app (with its icon). Delta = difference compared to our app.
cards = st.columns(len(summary))
for column, (_, row) in zip(cards, summary.iterrows()):
    with column, st.container(border=True):
        is_main = row["app_name"] == main_app
        icon = st.session_state["icons"].get(row["app_name"])
        if icon:
            st.image(icon, width=48)
        st.markdown("🏠 **Our app**" if is_main else "🥊 Competitor")
        st.metric(
            row["app_name"],
            f"{row['avg_rating']:.2f} ★",
            delta=None if is_main else f"{row['avg_rating'] - main_row['avg_rating']:+.2f} vs us",
        )
        st.metric(
            "Critical rate",
            f"{row['critical_rate']:.1f}%",
            delta=None if is_main else f"{row['critical_rate'] - main_row['critical_rate']:+.1f}% vs us",
            delta_color="inverse",   # more complaints = red
        )

ch1, ch2 = st.columns(2)
with ch1:
    st.subheader("Average rating ★")
    st.bar_chart(summary.set_index("app_name")["avg_rating"])
with ch2:
    st.subheader("Critical complaints (%)")
    st.bar_chart(summary.set_index("app_name")["critical_rate"])

# Alert message for the manager
competitors_rate = summary[summary["app_name"] != main_app]["critical_rate"].mean()
if main_row["critical_rate"] > competitors_rate:
    st.error(
        f"⚠️ Alert: our critical complaint rate ({main_row['critical_rate']:.1f}%) is higher than "
        f"the competitors average ({competitors_rate:.1f}%)."
    )
else:
    st.success(
        f"✅ Our critical complaint rate ({main_row['critical_rate']:.1f}%) is better than "
        f"the competitors average ({competitors_rate:.1f}%)."
    )

st.subheader("🔮 Live triage: test a new review")
with st.form("triage_form"):
    f1, f2 = st.columns([3, 1])
    with f1:
        new_comment = st.text_area("Review text", "The app crashes every time I try to pay!!")
    with f2:
        new_app = st.selectbox("App", summary["app_name"].tolist())
        new_likes = st.number_input("Thumbs up", min_value=0, max_value=10000, value=0)
        new_hour = st.number_input("Hour posted (0 - 23)", min_value=0, max_value=23, value=12, step=1)
    submitted = st.form_submit_button("Check risk")

if submitted:
    if new_comment.strip() == "":
        st.warning("Please write a review first.")
    else:
        cleaned = clean_text(new_comment)
        new_row = pd.DataFrame([{
            "app_name": new_app,
            "comment_length": len(cleaned),
            "exclamation_count": new_comment.count("!"),
            "thumbs_up": new_likes,
            "critical_words_count": count_critical_words(cleaned),
            "hour": new_hour,
        }])
        X_new = make_model_input(new_row, ml["columns"])
        prob = ml["best_model"].predict_proba(X_new)[0][1]

        r1, r2 = st.columns(2)
        with r1:
            if prob >= 0.7:
                st.error(f"🔴 HIGH risk — probability of a critical complaint: {prob:.1%}")
            elif prob >= 0.4:
                st.warning(f"🟠 MEDIUM risk — probability of a critical complaint: {prob:.1%}")
            else:
                st.success(f"🟢 LOW risk — probability of a critical complaint: {prob:.1%}")
        with r2:
            if prob >= 0.7:
                st.info(
                    "💡 **Recommended action:**\n\n"
                    "- Send to the technical team within 24 hours.\n"
                    "- Reply publicly on Google Play and apologize.\n"
                    "- Check if the same issue appears in other reviews today."
                )
            elif prob >= 0.4:
                st.info(
                    "💡 **Recommended action:**\n\n"
                    "- Add to the next sprint backlog.\n"
                    "- Customer support should follow up with the user."
                )
            else:
                st.info("💡 **Recommended action:**\n\n- No urgent action. Thank the user for the feedback.")


# =====================================================================
# 5. Cloud AI Executive Report & Export
# =====================================================================
st.markdown("---")
st.header("5️⃣ AI executive report & export")

if get_api_key():
    st.caption("✅ Gemini API key found — the report will be written by Gemini "
               "(tries 2.5 Flash first, then a newer Flash model if needed).")
else:
    st.caption("ℹ️ No GEMINI_API_KEY found — the report will use the offline rule engine.")

report_language = st.radio("Report language / لغة التقرير", ["English", "العربية"], horizontal=True)
report_arabic = report_language == "العربية"

summary_text = build_summary_text(summary, main_app, df, ml["best_name"], best_recall)

if st.button("📝 Generate executive report"):
    with st.spinner("Writing the report..."):
        report_text = generate_report(summary_text, summary, main_app, df, report_arabic)
    st.session_state["report"] = report_text

if st.session_state["report"]:
    with st.container(border=True):
        report_shown = st.session_state["report"]
        if any("\u0600" <= ch <= "\u06FF" for ch in report_shown[:400]):
            # Arabic text: show it right-to-left
            st.markdown(f'<div dir="rtl" style="text-align:right">\n\n{report_shown}\n\n</div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(report_shown)

d1, d2 = st.columns(2)
with d1:
    st.download_button(
        "⬇️ Download report (TXT)",
        data=st.session_state["report"] or "Generate the report first.",
        file_name="executive_report.txt",
        mime="text/plain",
        disabled=st.session_state["report"] is None,
    )
with d2:
    st.download_button(
        "⬇️ Download clean data (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="clean_reviews.csv",
        mime="text/csv",
    )
