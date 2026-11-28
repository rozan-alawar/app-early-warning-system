# 🚨 Mobile App Early Warning System & Dynamic Competitor Analysis

A Streamlit web app that lets a product manager search **any app on Google Play**, choose
**2–4 competitors**, scrape their latest reviews live, train machine-learning models that detect
**critical complaints**, and generate an **AI executive report** with Gemini 2.5 Flash.

**Live app:** https://app-early-warning.streamlit.app

## How it works

| Step | What happens | Tools |
|------|--------------|-------|
| 1. Search & select | Type an app name, pick our app + 2–4 competitors and the number of reviews | `google_play_scraper.search()` |
| 2. Scrape & engineer | Download newest reviews, merge into one table with `app_name`, clean text, build features | `google_play_scraper.reviews()`, pandas |
| 3. Benchmark | Train `LogisticRegression` and `RandomForestClassifier` (`random_state=42`), show Accuracy / Precision / Recall / Confusion Matrix, auto-select the **highest Recall** | scikit-learn |
| 4. Dashboard & triage | `st.metric` cards + charts comparing rating and critical rate; a form to score any new review with `predict_proba` | Streamlit |
| 5. Report & export | Gemini writes a competitor report (offline rule-based fallback if no key); download TXT report and CSV data | google-genai |

### Features used by the model

| Feature | Meaning |
|---------|---------|
| `comment_length` | Number of characters in the cleaned review |
| `exclamation_count` | Number of `!` (anger signal) |
| `thumbs_up` | How many users liked the review |
| `critical_words_count` | How many words like *crash, bug, payment, login, لا يعمل* appear |
| `hour` | Hour the review was posted |
| `app_name_*` | One-hot encoding of the app name |

**Target:** `is_critical = 1` when the rating is **≤ 2 stars**.

### Why Recall and not Accuracy?
Most reviews are positive, so a model that always says "not critical" can still get high accuracy.
Missing a real critical complaint (a crash, a payment bug) costs much more than a false alarm,
so we choose the model with the **highest Recall** and use `class_weight="balanced"`.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional – to use Gemini locally, copy `.streamlit/secrets.toml.example` to
`.streamlit/secrets.toml` and paste your key (this file is in `.gitignore`).

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md` to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → choose the repo and `app.py`.
3. **Settings → Secrets** → add:
   ```toml
   GEMINI_API_KEY = "your-key"
   ```

## Project files

```
app.py                         # main page (run this) - the Streamlit interface, step by step
config.py                      # constants: critical words + feature names
scraper.py                     # search Google Play + download reviews
features.py                    # clean text + feature engineering + target
model.py                       # train & compare LogisticRegression vs RandomForest
report.py                      # Gemini executive report + offline fallback
ui.py                          # reusable UI pieces (app cards with icons)
requirements.txt               # libraries to install
README.md                      # this file
proposal.md                    # freelance proposal (Upwork / Mostaql)
.gitignore                     # keeps secrets out of GitHub
.streamlit/secrets.toml.example
```

## Handling edge cases
- App with **no reviews** for the chosen language/country → skipped with a warning.
- Empty review text → removed during cleaning; duplicates removed by `reviewId`.
- Only one class (all good or all bad reviews) or fewer than 30 reviews → training is stopped with a clear message.
- Gemini 2.5 Flash is tried first; Google closed it for new API keys, so the app automatically falls back to `gemini-3.5-flash` / `gemini-3.8-flash` (the report header shows which model wrote it).
- No Gemini key or Gemini error → offline rule-based report is used, so the demo never breaks.
