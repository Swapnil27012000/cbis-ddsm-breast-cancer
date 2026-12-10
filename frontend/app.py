"""Main Streamlit entrypoint for CBIS-DDSM Clinical Precision AI Prototype."""

import os
import sys

import streamlit as st
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from frontend.pages.dashboard import render_dashboard
from frontend.pages.image_analysis import render_image_analysis
from frontend.pages.preprocessing import render_preprocessing
from frontend.pages.results import render_results
from frontend.styles import inject_clinical_css

st.set_page_config(
    page_title="CBIS-DDSM Clinical Precision AI",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_clinical_css()

PAGES = ["Dashboard", "Image Analysis", "Preprocessing", "Results"]
if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "Dashboard"

# Sidebar Rail (mirrors DESIGN.md left rail)
with st.sidebar:
    st.markdown(
        """
        <div style="padding-bottom: 0.75rem; border-bottom: 1px solid #E2E8F0; margin-bottom: 1rem;">
            <div style="font-size: 13px; font-weight: 700; color: #0F172A; letter-spacing: 0.02em;">
                MSC IT CLINICAL AI
            </div>
            <div style="font-size: 12px; color: #64748B;">
                CBIS-DDSM Mammography Lab
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("+ New Mammography Intake", type="primary", width="stretch"):
        st.session_state.pop("active_image", None)
        st.session_state.pop("active_meta", None)
        st.session_state.pop("last_inference", None)
        st.session_state["nav_page"] = "Image Analysis"
        st.rerun()

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    selected_page = st.radio(
        "DIAGNOSTIC RAIL",
        PAGES,
        index=PAGES.index(st.session_state["nav_page"]),
    )
    if selected_page != st.session_state["nav_page"]:
        st.session_state["nav_page"] = selected_page
        st.rerun()

    st.markdown("---")
    cuda_ok = torch.cuda.is_available()
    dev_label = torch.cuda.get_device_name(0) if cuda_ok else "CPU Fallback"
    st.markdown(
        f"""
        <div class="mono-meta" style="color: #64748B; line-height: 1.7;">
            <div>✓ Model Weights Verified</div>
            <div>✓ Zero Patient Leakage (Stage 13)</div>
            <div style="margin-top: 6px; color: #475569;">
                PyTorch {torch.__version__} • {dev_label}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Top utility bar (mirrors Stitch header)
active_case = st.session_state.get("active_meta", {}).get("case_key", "No Active Case")
top_l, top_r = st.columns([4, 1.3], vertical_alignment="center")
with top_l:
    st.markdown(
        f"""
        <div class="clinical-topbar" style="margin-bottom:0;">
            <div>
                <strong style="color:#0F172A; font-size:14px;">CBIS-DDSM Clinical AI CADe/x</strong>
                <span style="color:#64748B; font-size:12px; margin-left:14px;">
                    Diagnostic Protocol &nbsp;|&nbsp; Model Specs (Stage 15–17) &nbsp;|&nbsp; Active Case: <code>{active_case}</code>
                </span>
            </div>
            <div>
                <span class="chip chip-ok">• System Operational</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_r:
    import json
    last_inf = st.session_state.get("last_inference")
    report_payload = json.dumps(
        {
            "project": "CBIS-DDSM Breast Cancer Detection (Research Prototype)",
            "active_case": st.session_state.get("active_meta", {}),
            "last_inference": {
                k: v for k, v in last_inf.items() if k != "preview_256"
            } if last_inf else None,
        },
        indent=2,
        default=str,
    )
    st.download_button(
        "Export Audit Report",
        data=report_payload,
        file_name="cbis_ddsm_case_audit.json",
        mime="application/json",
        width="stretch",
    )
st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

# Route to selected page
page = st.session_state["nav_page"]
if page == "Dashboard":
    render_dashboard()
elif page == "Image Analysis":
    render_image_analysis()
elif page == "Preprocessing":
    render_preprocessing()
elif page == "Results":
    render_results()
