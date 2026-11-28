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

import pandas as pd
import streamlit as st

from config import FEATURE_COLUMNS
from features import build_features, clean_text, count_critical_words, make_model_input
from model import train_and_compare
from report import build_summary_text, generate_report, get_api_key
from scraper import fetch_reviews, search_apps
from ui import show_app_cards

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
