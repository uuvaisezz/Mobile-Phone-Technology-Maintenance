"""Main entry point for the Mobile Tech & Care Streamlit application."""

from dotenv import load_dotenv
import streamlit as st

# Load environment variables from .env securely before importing app modules
load_dotenv()

from utils.groq_client import is_groq_configured  # noqa: E402
from utils.styles import load_custom_css  # noqa: E402

st.set_page_config(
    page_title="Mobile Tech & Care",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()

# Sidebar brand header
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-logo" aria-hidden="true">📱</div>
            <div>
                <h3>Mobile Tech &amp; Care</h3>
                <p>Smartphone Support &amp; Guide</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Multi-page navigation with consistent Material icons and Title Case labels
pages = {
    "Learn": [
        st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("views/battery_charging.py", title="Battery & Charging", icon=":material/battery_charging_full:"),
        st.Page("views/overheating.py", title="Overheating Solutions", icon=":material/thermostat:"),
        st.Page("views/slow_performance.py", title="Slow Phone Solutions", icon=":material/speed:"),
        st.Page("views/network_internet.py", title="Network & Internet", icon=":material/wifi:"),
        st.Page("views/hardware_software.py", title="Hardware & Software", icon=":material/memory:"),
        st.Page("views/android_ios.py", title="Android & iOS Guide", icon=":material/smartphone:"),
        st.Page("views/maintenance_safety.py", title="Maintenance & Safety", icon=":material/shield:"),
        st.Page("views/glossary.py", title="Smartphone Glossary", icon=":material/menu_book:"),
    ],
    "Tools": [
        st.Page("views/viewer_360.py", title="360° Phone Viewer", icon=":material/3d_rotation:"),
        st.Page("views/wizard.py", title="Troubleshooting Wizard", icon=":material/explore:"),
        st.Page("views/maintenance_checklist.py", title="Maintenance Checklist", icon=":material/checklist:"),
    ],
    "AI Assistant": [
        st.Page("views/chatbot.py", title="AI Maintenance Chatbot", icon=":material/smart_toy:"),
    ],
}

current_page = st.navigation(pages)

with st.sidebar:
    st.divider()
    if is_groq_configured():
        st.markdown(
            '<span class="status-pill pill-green"><span class="status-dot"></span>Groq AI: Connected</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<span class="status-pill pill-amber"><span class="status-dot"></span>Groq AI: Key not set</span>',
            unsafe_allow_html=True,
        )
    st.caption("Your API key is loaded privately from `.env` or environment variables and never displayed.")

current_page.run()
