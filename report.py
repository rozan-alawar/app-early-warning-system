"""
report.py - The executive report:
  - read the Gemini API key safely (Secrets / environment variable)
  - ask Gemini to write the report
  - offline rule-based report (English + Arabic) when Gemini is not available
"""

import os

import streamlit as st

from config import CRITICAL_WORDS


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
