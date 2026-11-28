"""
ui.py - Small reusable pieces of the interface.
"""

import streamlit as st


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
