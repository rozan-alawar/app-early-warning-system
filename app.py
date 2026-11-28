"""
Final Project - Mobile App Early Warning System & Dynamic Competitor Analysis
File: app.py  (the main page - run this one)

Business journey (one page, top to bottom):
1. Live app search & competitor selection   (google_play_scraper.search)
2. Automated scraping & feature engineering  (google_play_scraper.reviews)
3. Dynamic model benchmarking               (LogisticRegression vs RandomForest)
4. Competitor dashboard & live triage       (st.metric + charts + st.form)
5. Cloud AI executive report & export       (Gemini 2.5 Flash + TXT / CSV download)

The work is split into small files:
    config.py    -> constants (critical words, feature names)
    scraper.py   -> search Google Play + download reviews
    features.py  -> clean text + build features
    model.py     -> train and compare the two models
    report.py    -> Gemini report + offline report
    ui.py        -> app cards with icons
    app.py       -> this file: the page itself

Install:
    pip install -r requirements.txt

Run:
    streamlit run app.py
"""

import re

import pandas as pd
import streamlit as st

from config import FEATURE_COLUMNS
from features import build_features, clean_text, count_critical_words, make_model_input
from model import train_and_compare
from report import build_summary_text, generate_report, get_api_key
from scraper import app_id_from_text, fetch_reviews, get_app_by_id, search_apps
import ui
from ui import show_app_cards

st.set_page_config(page_title="App Early Warning System", page_icon="🚨", layout="wide")

ui.inject_css()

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


# Which step of the journey are we on? (for the header)
if st.session_state["data"] is not None:
    current_step = 6
elif len(st.session_state["app_pool"]) > 0:
    current_step = 2
else:
    current_step = 1
ui.hero(current_step)


# =====================================================================
# Sidebar settings
# =====================================================================
st.sidebar.markdown("### Settings")
lang = st.sidebar.selectbox("Reviews language", ["en", "ar"])
country = st.sidebar.text_input("Country code", "us")
st.sidebar.caption("Examples: us, ae, sa, eg, jo")

if st.sidebar.button("Reset everything", width="stretch"):
    st.session_state["app_pool"] = {}
    st.session_state["last_search"] = []
    st.session_state["icons"] = {}
    st.session_state["data"] = None
    st.session_state["report"] = None
    st.rerun()


# =====================================================================
# 1. Live App Search & Competitor Selection
# =====================================================================
ui.section(1, "Search apps & choose competitors",
           "Search as many times as you want — every result is added to the list below.")

search_col, button_col = st.columns([4, 1])
with search_col:
    query = st.text_input("App name", placeholder="e.g. Talabat, Careem, bank ...")
with button_col:
    st.write("")   # small space so the button lines up with the text box
    st.write("")
    search_clicked = st.button("Search", width="stretch")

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
    with st.expander(f"Last search results ({len(st.session_state['last_search'])} apps)", expanded=True):
        show_app_cards(st.session_state["last_search"])

# Not in the search results? Add any app directly by its Google Play link or id
with st.expander("Can't find an app? Add it by its Google Play link"):
    link_col, add_col = st.columns([4, 1])
    with link_col:
        app_link = st.text_input(
            "Google Play link or app id",
            placeholder="https://play.google.com/store/apps/details?id=com.deliveroo.orderapp",
        )
    with add_col:
        st.write("")
        st.write("")
        add_clicked = st.button("Add app", width="stretch")
    if add_clicked:
        app_id = app_id_from_text(app_link)
        if app_id is None:
            st.warning("That does not look like a Google Play link or app id (e.g. com.talabat).")
        else:
            try:
                with st.spinner("Reading the app from Google Play..."):
                    added = get_app_by_id(app_id, lang, country)
                st.session_state["app_pool"][f"{added['title']} ({added['appId']})"] = added
                st.success(f"Added {added['title']} — you can now choose it below.")
            except Exception:
                st.error(f"Could not find {app_id} on Google Play for this country. Check the link.")

pool = st.session_state["app_pool"]

if len(pool) > 0:
    labels = list(pool.keys())
    pick1, pick2 = st.columns(2)
    with pick1:
        main_label = st.selectbox("Our app (main app)", labels)
    with pick2:
        competitor_options = [label for label in labels if label != main_label]
        competitor_labels = st.multiselect("Competitors (choose 2 to 4)", competitor_options, max_selections=4)

    # Preview of the chosen apps with their icons
    chosen_apps = [pool[main_label]] + [pool[label] for label in competitor_labels]
    chosen_tags = ["Our app"] + ["Competitor"] * len(competitor_labels)
    st.markdown("##### Your selection")
    show_app_cards(chosen_apps, tags=chosen_tags)

    # number_input instead of slider: the slider knob was drawn in the wrong place in some browsers
    review_count = st.number_input("Number of reviews per app (50 - 1000)", min_value=50, max_value=1000, value=200, step=50)

    if st.button("Fetch reviews & analyze", type="primary"):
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
    ui.banner("info", "Start here", "Search for your app first, then search for your competitors.")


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
ui.section(2, "Clean data & engineered features",
           "Empty and duplicate reviews removed; every review turned into numbers the model can learn from.")

critical_count = int(df["is_critical"].sum())
ui.kpi_row([
    ("Clean reviews", f"{len(df):,}", None),
    ("Apps analyzed", df["app_name"].nunique(), None),
    ("Critical reviews (≤ 2★)", f"{critical_count:,}", f"{critical_count / len(df):.0%} of all reviews"),
])
st.write("")

with st.expander("Preview the data (first 50 rows)"):
    st.dataframe(
        df[["app_name", "score", "content"] + FEATURE_COLUMNS + ["is_critical"]].head(50),
        width="stretch",
        hide_index=True,
    )


# =====================================================================
# 3. Dynamic Model Benchmarking
# =====================================================================
ui.section(3, "Model benchmarking",
           "Logistic Regression vs Random Forest — the model with the highest Recall wins.")

# We need both classes (critical + not critical) and enough rows to train
if df["is_critical"].nunique() < 2 or len(df) < 30:
    st.warning(
        "Not enough data to train: we need at least 30 reviews that include both "
        "critical and non-critical ones. Increase the number of reviews or add apps."
    )
    st.stop()

with st.spinner("Training models..."):
    ml = train_and_compare(df)

best_recall = ml["results"].loc[0, "Recall"]
best_row = ml["results"].loc[0]
ui.kpi_row([
    ("Selected model", re.sub(r"(?<=[a-z])(?=[A-Z])", " ", ml["best_name"]), "Picked automatically"),
    ("Recall", f"{best_row['Recall']:.1%}", "Critical complaints caught"),
    ("Precision", f"{best_row['Precision']:.1%}", "Alerts that were real"),
    ("Accuracy", f"{best_row['Accuracy']:.1%}", "All predictions"),
])

results_show = ml["results"].copy()
for col in ["Accuracy", "Precision", "Recall"]:
    results_show[col] = results_show[col].map(lambda v: f"{v:.1%}")
st.dataframe(results_show, width="stretch", hide_index=True)
ui.banner("info", f"Why {ml['best_name']}?",
          "We prefer Recall: missing a real critical complaint (a crash, a payment bug) "
          "costs much more than a false alarm.")

m1, m2 = st.columns(2)
for column, model_name in zip([m1, m2], ml["matrices"].keys()):
    with column:
        with st.container(border=True):
            ui.confusion_chart(ml["matrices"][model_name], f"Confusion matrix — {model_name}")

with st.container(border=True):
    st.markdown("#### What drives a critical prediction")
    ui.importance_chart(ml["importance"].head(8))


# =====================================================================
# 4. Competitor Dashboard & Live Triage
# =====================================================================
ui.section(4, "Competitor dashboard",
           "Average rating and critical complaint rate of the latest reviews, our app vs the market.")

summary = df.groupby("app_name").agg(
    reviews=("score", "count"),
    avg_rating=("score", "mean"),
    critical_rate=("is_critical", "mean"),
).reset_index()
summary["critical_rate"] = summary["critical_rate"] * 100

main_row = summary[summary["app_name"] == main_app].iloc[0]

# Put our app first, then the competitors
summary = pd.concat([summary[summary["app_name"] == main_app], summary[summary["app_name"] != main_app]])

# Alert message for the manager (shown first: it is the main message)
competitors_rate = summary[summary["app_name"] != main_app]["critical_rate"].mean()
if main_row["critical_rate"] > competitors_rate:
    ui.banner("alert", "Early warning: we are behind the market",
              f"Our critical complaint rate is {main_row['critical_rate']:.1f}% vs a competitors "
              f"average of {competitors_rate:.1f}%.")
else:
    ui.banner("good", "We are ahead of the market",
              f"Our critical complaint rate is {main_row['critical_rate']:.1f}% vs a competitors "
              f"average of {competitors_rate:.1f}%.")

# One card per app (with its icon). Deltas = difference compared to our app.
cards = st.columns(len(summary))
for column, (_, row) in zip(cards, summary.iterrows()):
    ui.competitor_card(column, row, main_row, st.session_state["icons"].get(row["app_name"]),
                       row["app_name"] == main_app)

st.write("")
ch1, ch2 = st.columns(2)
with ch1, st.container(border=True):
    ui.compare_chart(summary, main_app, "avg_rating", "Average rating ★", ".2f")
with ch2, st.container(border=True):
    ui.compare_chart(summary, main_app, "critical_rate", "Critical complaints (%)", ".1f")

st.markdown("### Live triage — test a new review")
st.caption("Paste any new review and get its risk in one click.")
with st.form("triage_form"):
    f1, f2 = st.columns([3, 1])
    with f1:
        new_comment = st.text_area("Review text", "The app crashes every time I try to pay!!")
    with f2:
        new_app = st.selectbox("App", summary["app_name"].tolist())
        new_likes = st.number_input("Thumbs up", min_value=0, max_value=10000, value=0)
        new_hour = st.number_input("Hour posted (0 - 23)", min_value=0, max_value=23, value=12, step=1)
    submitted = st.form_submit_button("Check risk", type="primary")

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

        if prob >= 0.7:
            actions = ["Send to the technical team within 24 hours.",
                       "Reply publicly on Google Play and apologize.",
                       "Check if the same issue appears in other reviews today."]
        elif prob >= 0.4:
            actions = ["Add to the next sprint backlog.",
                       "Customer support should follow up with the user."]
        else:
            actions = ["No urgent action. Thank the user for the feedback."]
        r1, r2 = st.columns(2)
        with r1:
            ui.risk_card(prob)
        with r2:
            ui.actions_card(actions)


# =====================================================================
# 5. Cloud AI Executive Report & Export
# =====================================================================
ui.section(5, "AI executive report & export",
           "Gemini turns the numbers into a short report: competitor weaknesses, our priorities, risk level.")

if get_api_key():
    st.caption("Gemini API key found — the report will be written by Gemini "
               "(tries 2.5 Flash first, then a newer Flash model if needed).")
else:
    st.caption("No GEMINI_API_KEY found — the report will use the offline rule engine.")

report_language = st.radio("Report language / لغة التقرير", ["English", "العربية"], horizontal=True)
report_arabic = report_language == "العربية"

summary_text = build_summary_text(summary, main_app, df, ml["best_name"], best_recall)

if st.button("Generate executive report", type="primary"):
    with st.spinner("Writing the report..."):
        report_text = generate_report(summary_text, summary, main_app, df, report_arabic)
    st.session_state["report"] = report_text

if st.session_state["report"]:
    report_shown = st.session_state["report"]
    is_arabic = any("\u0600" <= ch <= "\u06FF" for ch in report_shown[:400])
    ui.report_box(report_shown, rtl=is_arabic)
    st.write("")

d1, d2 = st.columns(2)
with d1:
    st.download_button(
        "Download report (TXT)",
        data=st.session_state["report"] or "Generate the report first.",
        file_name="executive_report.txt",
        mime="text/plain",
        disabled=st.session_state["report"] is None,
    )
with d2:
    st.download_button(
        "Download clean data (CSV)",
        data=df.to_csv(index=False).encode("utf-8-sig"),
        file_name="clean_reviews.csv",
        mime="text/csv",
    )
