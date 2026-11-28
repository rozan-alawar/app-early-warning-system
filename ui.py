"""
ui.py - The look of the app: colors, cards, banners and charts.

Everything visual lives here so app.py stays about the business logic.
Brand colors: navy (trust) + orange (warning) on a warm light background.
"""

import html

import altair as alt
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# Brand colors
# ---------------------------------------------------------------------
NAVY = "#14213D"
ORANGE = "#C2410C"
ORANGE_SOFT = "#FDEDE3"
MUTED = "#5B6577"
BORDER = "#E4DFD5"
COMPETITOR = "#9AA8BD"
RED = "#B91C1C"
AMBER = "#B45309"
GREEN = "#15803D"

STEPS = ["Search", "Scrape", "Train", "Compare", "Report"]


def _e(text):
    """Escape text before putting it inside HTML."""
    return html.escape(str(text))


# ---------------------------------------------------------------------
# Global styles
# ---------------------------------------------------------------------
def inject_css():
    st.markdown(
        f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, input, textarea, button {{
    font-family: 'Inter', sans-serif;
}}
h1, h2, h3, h4 {{ font-family: 'Space Grotesk', sans-serif !important; color: {NAVY}; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 3rem; padding-bottom: 4rem; max-width: 1200px; }}
[data-testid="stSidebar"] {{ background: {NAVY}; }}
[data-testid="stSidebar"] * {{ color: #E6EBF3 !important; }}
[data-testid="stSidebar"] input, [data-testid="stSidebar"] [data-baseweb="select"] > div {{
    background: #1E2E52 !important; border-color: #2E4170 !important;
}}
[data-testid="stSidebar"] button {{ background: #1E2E52 !important; border-color: #2E4170 !important; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 14px; }}
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
    border-radius: 10px; font-weight: 600;
}}
.stButton > button[kind="primary"] {{ background: {ORANGE}; border-color: {ORANGE}; }}

/* hero */
.ew-hero {{ background: {NAVY}; border-radius: 20px; padding: 36px 40px; color: #F7F5F0; margin-bottom: 28px; }}
.ew-hero .eyebrow {{ color: #FB923C; font-weight: 600; font-size: 13px; letter-spacing: .08em; text-transform: uppercase; }}
.ew-hero h1 {{ color: #F7F5F0 !important; font-size: 40px; line-height: 1.1; margin: 8px 0 10px; padding: 0; }}
.ew-hero p {{ color: #C9D3E3; font-size: 17px; max-width: 760px; margin: 0; }}
.ew-steps {{ display: flex; gap: 8px; margin-top: 24px; flex-wrap: wrap; }}
.ew-step {{ display: flex; align-items: center; gap: 8px; padding: 8px 14px; border-radius: 999px;
            background: #1E2E52; color: #C9D3E3; font-size: 14px; font-weight: 500; }}
.ew-step .n {{ width: 22px; height: 22px; border-radius: 50%; display: inline-flex; align-items: center;
               justify-content: center; font-size: 12px; font-weight: 700; background: #2E4170; color: #E6EBF3; }}
.ew-step.done {{ background: #24385F; color: #F7F5F0; }}
.ew-step.done .n {{ background: #FB923C; color: {NAVY}; }}
.ew-step.now {{ background: #F7F5F0; color: {NAVY}; }}
.ew-step.now .n {{ background: {ORANGE}; color: #fff; }}

/* section titles */
.ew-section {{ display: flex; gap: 16px; align-items: flex-start; margin: 40px 0 16px; }}
.ew-section .num {{ flex: none; width: 40px; height: 40px; border-radius: 12px; background: {NAVY}; color: #FB923C;
                    font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 20px;
                    display: flex; align-items: center; justify-content: center; }}
.ew-section h2 {{ margin: 0; padding: 0; font-size: 26px; }}
.ew-section p {{ margin: 4px 0 0; color: {MUTED}; font-size: 15px; }}

/* cards */
.ew-card {{ background: #fff; border: 1px solid {BORDER}; border-radius: 16px; padding: 18px 20px; height: 100%; }}
.ew-card.main {{ border: 2px solid {ORANGE}; box-shadow: 0 6px 20px rgba(194,65,12,.10); }}
.ew-kpi .label {{ color: {MUTED}; font-size: 13px; font-weight: 500; }}
.ew-kpi .value {{ font-family: 'Space Grotesk', sans-serif; font-size: 32px; font-weight: 700; color: {NAVY}; line-height: 1.2; }}
.ew-kpi .value.long {{ font-size: 22px; padding-top: 6px; }}
.ew-section h2 a, h2 a[href^="#"], [data-testid="stHeaderActionElements"] {{ display: none !important; }}
.ew-kpi .note {{ color: {MUTED}; font-size: 13px; }}

.ew-app {{ display: flex; flex-direction: column; gap: 10px; }}
.ew-app .top {{ display: flex; gap: 12px; align-items: center; }}
.ew-app img {{ width: 44px; height: 44px; border-radius: 10px; }}
.ew-app .name {{ font-weight: 600; color: {NAVY}; font-size: 15px; line-height: 1.25; }}
.ew-app .meta {{ color: {MUTED}; font-size: 13px; }}
.ew-tag {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
           background: #EEF1F6; color: {NAVY}; }}
.ew-tag.main {{ background: {ORANGE_SOFT}; color: {ORANGE}; }}
.ew-row {{ display: flex; justify-content: space-between; align-items: baseline; border-top: 1px solid {BORDER}; padding-top: 10px; }}
.ew-row .big {{ font-family: 'Space Grotesk', sans-serif; font-size: 24px; font-weight: 700; color: {NAVY}; }}
.ew-row .small {{ font-size: 12px; color: {MUTED}; }}
.ew-delta {{ font-size: 12px; font-weight: 600; }}

.ew-badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }}

/* banners */
.ew-banner {{ border-radius: 16px; padding: 18px 22px; display: flex; gap: 16px; align-items: center; margin: 16px 0; }}
.ew-banner .t {{ font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 18px; }}
.ew-banner .d {{ font-size: 15px; }}

/* risk card */
.ew-risk {{ border-radius: 16px; padding: 22px 24px; color: #fff; }}
.ew-risk .lvl {{ font-size: 13px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; opacity: .9; }}
.ew-risk .pct {{ font-family: 'Space Grotesk', sans-serif; font-size: 48px; font-weight: 700; line-height: 1.1; }}
.ew-meter {{ height: 10px; background: rgba(255,255,255,.25); border-radius: 999px; overflow: hidden; margin-top: 12px; }}
.ew-meter > div {{ height: 100%; background: #fff; border-radius: 999px; }}
.ew-actions {{ margin: 0; padding-left: 18px; color: {NAVY}; }}
.ew-actions li {{ margin: 6px 0; }}

/* report */
.ew-report {{ background: #fff; border: 1px solid {BORDER}; border-radius: 16px; padding: 28px 32px; }}
.ew-report[dir="rtl"] {{ text-align: right; }}
</style>
""",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Header + section titles
# ---------------------------------------------------------------------
def hero(current_step):
    """Top banner with the 5-step journey. current_step = 1..5 (6 = all done)."""
    chips = []
    for i, name in enumerate(STEPS, start=1):
        state = "done" if i < current_step else ("now" if i == current_step else "")
        mark = "✓" if i < current_step else str(i)
        chips.append(f'<div class="ew-step {state}"><span class="n">{mark}</span>{name}</div>')
    st.markdown(
        f"""
<div class="ew-hero">
  <div class="eyebrow">Early warning · Competitor intelligence</div>
  <h1>Catch critical complaints before your competitors do</h1>
  <p>Search any app on Google Play, compare it with 2–4 competitors, and let machine learning
  flag crashes, payment and login problems — with an AI executive report at the end.</p>
  <div class="ew-steps">{''.join(chips)}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def section(number, title, subtitle=""):
    sub = f"<p>{_e(subtitle)}</p>" if subtitle else ""
    st.markdown(
        f'<div class="ew-section"><div class="num">{number}</div>'
        f"<div><h2>{_e(title)}</h2>{sub}</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------
def kpi_row(items):
    """items = list of (label, value, note)."""
    columns = st.columns(len(items))
    for column, (label, value, note) in zip(columns, items):
        note_html = f'<div class="note">{_e(note)}</div>' if note else ""
        column.markdown(
            f'<div class="ew-card ew-kpi"><div class="label">{_e(label)}</div>'
            f'<div class="value{" long" if len(str(value)) > 10 else ""}">{_e(value)}</div>{note_html}</div>',
            unsafe_allow_html=True,
        )


def risk_level(critical_rate):
    """Turn a critical rate (%) into a label + color (never color alone)."""
    if critical_rate >= 60:
        return "High risk", RED
    if critical_rate >= 35:
        return "Medium risk", AMBER
    return "Low risk", GREEN


def show_app_cards(apps, tags=None, per_row=5):
    """Search results / selection: icon + name + rating (+ optional tag)."""
    for start in range(0, len(apps), per_row):
        columns = st.columns(per_row)
        for j, (column, app) in enumerate(zip(columns, apps[start:start + per_row])):
            icon = f'<img src="{_e(app["icon"])}" alt="">' if app.get("icon") else ""
            rating = f"★ {app['score']:.1f}" if app.get("score") else "No rating"
            installs = app.get("installs", "")
            tag_html = ""
            card_class = "ew-card ew-app"
            if tags is not None:
                tag = tags[start + j]
                is_main = tag == "Our app"
                tag_html = f'<div><span class="ew-tag {"main" if is_main else ""}">{_e(tag)}</span></div>'
                if is_main:
                    card_class += " main"
            column.markdown(
                f'<div class="{card_class}"><div class="top">{icon}'
                f'<div class="name">{_e(app["title"])}</div></div>'
                f'<div class="meta">{rating} · {_e(installs)}</div>{tag_html}</div>',
                unsafe_allow_html=True,
            )


def competitor_card(column, row, main_row, icon, is_main):
    """One dashboard card: rating + critical rate + difference vs our app."""
    label, color = risk_level(row["critical_rate"])
    icon_html = f'<img src="{_e(icon)}" alt="">' if icon else ""
    tag = '<span class="ew-tag main">Our app</span>' if is_main else '<span class="ew-tag">Competitor</span>'

    if is_main:
        rating_delta = crit_delta = ""
    else:
        d_rating = row["avg_rating"] - main_row["avg_rating"]
        d_crit = row["critical_rate"] - main_row["critical_rate"]
        # Better for them = worse for us -> show it in red, with the words "vs us"
        rating_delta = (f'<span class="ew-delta" style="color:{RED if d_rating > 0 else GREEN}">'
                        f'{d_rating:+.2f} vs us</span>')
        crit_delta = (f'<span class="ew-delta" style="color:{RED if d_crit < 0 else GREEN}">'
                      f'{d_crit:+.1f}% vs us</span>')

    column.markdown(
        f"""
<div class="ew-card ew-app {'main' if is_main else ''}">
  <div class="top">{icon_html}<div class="name">{_e(row['app_name'])}</div></div>
  <div>{tag}</div>
  <div class="ew-row"><div><div class="small">Avg rating</div><div class="big">{row['avg_rating']:.2f} ★</div></div>{rating_delta}</div>
  <div class="ew-row"><div><div class="small">Critical complaints</div><div class="big">{row['critical_rate']:.1f}%</div></div>{crit_delta}</div>
  <div><span class="ew-badge" style="background:{color}1A;color:{color}">{label}</span></div>
</div>
""",
        unsafe_allow_html=True,
    )


def banner(kind, title, text):
    """kind = 'alert' | 'good' | 'info'."""
    styles = {
        "alert": (RED, "#FDECEC", "⚠"),
        "good": (GREEN, "#E8F5EC", "✓"),
        "info": (NAVY, "#EEF1F6", "i"),
    }
    color, bg, mark = styles[kind]
    st.markdown(
        f'<div class="ew-banner" style="background:{bg};border:1px solid {color}33">'
        f'<div style="flex:none;width:36px;height:36px;border-radius:50%;background:{color};color:#fff;'
        f'display:flex;align-items:center;justify-content:center;font-weight:700">{mark}</div>'
        f'<div><div class="t" style="color:{color}">{_e(title)}</div>'
        f'<div class="d" style="color:{NAVY}">{_e(text)}</div></div></div>',
        unsafe_allow_html=True,
    )


def risk_card(prob):
    """Big colored card for the live triage result."""
    if prob >= 0.7:
        level, color = "High risk", RED
    elif prob >= 0.4:
        level, color = "Medium risk", AMBER
    else:
        level, color = "Low risk", GREEN
    st.markdown(
        f'<div class="ew-risk" style="background:{color}"><div class="lvl">{level}</div>'
        f'<div class="pct">{prob:.0%}</div><div>probability that this is a critical complaint</div>'
        f'<div class="ew-meter"><div style="width:{prob * 100:.0f}%"></div></div></div>',
        unsafe_allow_html=True,
    )


def actions_card(actions):
    items = "".join(f"<li>{_e(a)}</li>" for a in actions)
    st.markdown(
        f'<div class="ew-card"><div style="font-weight:600;color:{NAVY};margin-bottom:6px">'
        f'Recommended action</div><ul class="ew-actions">{items}</ul></div>',
        unsafe_allow_html=True,
    )


def report_box(text, rtl=False):
    """Show the report as a clean document card (markdown inside)."""
    direction = ' dir="rtl"' if rtl else ""
    # The reports underline their title with "=====", which markdown turns into a giant heading.
    clean = []
    for i, line in enumerate(text.splitlines()):
        if line.strip() and set(line.strip()) == {"="}:
            continue
        if i == 0 and line.strip():
            line = "#### " + line.strip()
        clean.append(line)
    text = "\n".join(clean)
    st.markdown(f'<div class="ew-report"{direction}>\n\n{text}\n\n</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
# Charts (Altair, brand colors, our app highlighted)
# ---------------------------------------------------------------------
def compare_chart(summary, main_app, field, title, value_format):
    data = summary[["app_name", field]].copy()
    data["who"] = data["app_name"].apply(lambda n: "Our app" if n == main_app else "Competitor")
    data["label"] = data[field].map(lambda v: format(v, value_format))
    order = data.sort_values(field, ascending=False)["app_name"].tolist()
    base = alt.Chart(data, title=title).encode(
        y=alt.Y("app_name:N", sort=order, title=None,
                axis=alt.Axis(labelLimit=260, labelFontSize=13)),
        x=alt.X(f"{field}:Q", title=None, axis=alt.Axis(grid=False, labels=False, ticks=False, domain=False)),
    )
    bars = base.mark_bar(cornerRadiusEnd=6, height=26).encode(
        color=alt.Color("who:N", scale=alt.Scale(domain=["Our app", "Competitor"], range=[ORANGE, COMPETITOR]),
                        legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["app_name", alt.Tooltip(f"{field}:Q", format=value_format)],
    )
    labels = base.mark_text(align="left", dx=6, fontSize=13, fontWeight=600, color=NAVY).encode(text="label:N")
    chart = (bars + labels).properties(height=60 * len(data) + 40)
    st.altair_chart(_style(chart), width="stretch")


def confusion_chart(matrix, model_name):
    rows = []
    actual = ["Normal", "Critical"]
    predicted = ["Normal", "Critical"]
    for i, a in enumerate(actual):
        for j, p in enumerate(predicted):
            correct = i == j
            rows.append({"Actual": a, "Predicted": p, "count": int(matrix[i][j]),
                         "result": "Correct" if correct else ("Missed critical" if a == "Critical" else "False alarm")})
    data = pd.DataFrame(rows)
    base = alt.Chart(data, title=model_name).encode(
        x=alt.X("Predicted:N", sort=predicted, axis=alt.Axis(orient="top", labelAngle=0, title="Predicted")),
        y=alt.Y("Actual:N", sort=actual, title="Actual"),
    )
    cells = base.mark_rect(cornerRadius=8, stroke="#fff", strokeWidth=4).encode(
        color=alt.Color("result:N", legend=None,
                        scale=alt.Scale(domain=["Correct", "Missed critical", "False alarm"],
                                        range=["#DCE7F5", "#F8D3C1", "#FBE9D6"])),
        tooltip=["Actual", "Predicted", "count", "result"],
    )
    text = base.mark_text(fontSize=22, fontWeight=700, color=NAVY).encode(text="count:Q")
    sub = base.mark_text(fontSize=11, dy=20, color=MUTED).encode(text="result:N")
    st.altair_chart(_style((cells + text + sub).properties(height=240)), width="stretch")


def importance_chart(importance):
    data = importance.reset_index()
    data.columns = ["feature", "importance"]
    chart = alt.Chart(data).mark_bar(cornerRadiusEnd=6, height=20, color=NAVY).encode(
        y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240, labelFontSize=13)),
        x=alt.X("importance:Q", title="Importance", axis=alt.Axis(grid=False, tickCount=5)),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
    ).properties(height=34 * len(data) + 30)
    st.altair_chart(_style(chart), width="stretch")


def _style(chart):
    return chart.configure_view(stroke=None).configure_axis(
        labelColor=NAVY, titleColor=MUTED, labelFont="Inter, sans-serif", titleFont="Inter, sans-serif",
    ).configure_legend(labelFont="Inter, sans-serif", labelColor=NAVY
    ).configure_title(font="Space Grotesk, Inter, sans-serif", fontSize=16, color=NAVY, anchor="start")
