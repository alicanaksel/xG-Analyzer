"""xG-Analyzer app. Start from the project root with:

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from common import ASSETS  # noqa: E402

st.set_page_config(
    page_title="xG-Analyzer · Premier League 2017/18",
    page_icon=str(ASSETS / "icon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "xG-Analyzer: an expected goals model for the 2017/18 Premier League "
                         "(public Wyscout data). Project by Alican and Hasan."},
)
st.logo(str(ASSETS / "logo.svg"), size="large", icon_image=str(ASSETS / "icon.svg"))
st.html(f"<style>{(ASSETS / 'style.css').read_text()}</style>")

PAGES = {
    "Overview": [
        st.Page(APP / "views" / "home.py", title="Home", icon=":material/home:", default=True),
    ],
    "Shots": [
        st.Page(APP / "views" / "calculator.py", title="xG calculator", icon=":material/target:",
                url_path="calculator"),
        st.Page(APP / "views" / "shot_map.py", title="Shot map", icon=":material/sports_soccer:",
                url_path="shot-map"),
    ],
    "Analysis": [
        st.Page(APP / "views" / "players.py", title="Players", icon=":material/person:", url_path="players"),
        st.Page(APP / "views" / "teams.py", title="Teams", icon=":material/shield:", url_path="teams"),
        st.Page(APP / "views" / "clusters.py", title="Team styles", icon=":material/hub:",
                url_path="team-styles"),
    ],
}

page = st.navigation(PAGES)

with st.sidebar:
    st.caption("**Season** Premier League 2017/18 · 380 matches")
    st.caption("**Model** logistic regression A (distance, angle, header, counter attack), "
               "out-of-fold by match")
    st.caption("**Data** Wyscout public events (Pappalardo et al., 2019)")

page.run()
