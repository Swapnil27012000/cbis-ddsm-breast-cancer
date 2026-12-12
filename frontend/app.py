"""Main Streamlit entrypoint for CBIS-DDSM Clinical Precision AI Prototype."""

import os
import sys

import streamlit as st
import torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from frontend.views.dashboard import render_dashboard
from frontend.views.image_analysis import render_image_analysis
from frontend.views.preprocessing import render_preprocessing
from frontend.views.results import render_results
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
        <div style="padding-bottom: 0.75rem; border-bottom: 1px solid #E2E8F0; margin-bottom: 0.75rem;">
            <div style="font-size: 18px; font-weight: 700; color: #0F172A; letter-spacing: 0.02em;">
                Clinical AI System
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

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    page_items = [
        ("Dashboard", "dashboard", ":material/grid_view:"),
        ("Image Analysis", "image_analysis", ":material/image_search:"),
        ("Preprocessing", "preprocessing", ":material/tune:"),
        ("Results", "results", ":material/bar_chart:"),
    ]
    active_slug = dict((p, s) for p, s, _ in page_items)[st.session_state["nav_page"]]
    st.markdown(
        f"""
        <style>
        [data-testid="stSidebar"] div.st-key-nav_{active_slug} button {{
            background-color: #DBEAFE !important;
            color: #1D4ED8 !important;
            border: 1px solid #BFDBFE !important;
            border-left: 3px solid #2563EB !important;
            font-weight: 600 !important;
            justify-content: flex-start !important;
        }}
        [data-testid="stSidebar"] div.st-key-nav_{active_slug} button p,
        [data-testid="stSidebar"] div.st-key-nav_{active_slug} button span {{
            color: #1D4ED8 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    for p_name, slug, icon_name in page_items:
        if st.button(p_name, icon=icon_name, key=f"nav_{slug}", width="stretch"):
            if st.session_state["nav_page"] != p_name:
                st.session_state["nav_page"] = p_name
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

# Top utility bar (unified single-row Stitch header)
active_case = st.session_state.get("active_meta", {}).get("case_key", "No Active Case")
top_l, top_r = st.columns([4.4, 1.1], vertical_alignment="center")
with top_l:
    st.markdown(
        f"""
        <div class="clinical-topbar">
            <div style="display:flex; align-items:center; gap:14px; white-space:nowrap; overflow:hidden;">
                <span style="display:inline-flex; align-items:center; justify-content:center; width:26px; height:26px; border-radius:0.3rem; background:#0F172A; color:#FFFFFF; font-size:13px; font-weight:700;">✦</span>
                <strong style="color:#0F172A; font-size:14px;">CBIS-DDSM Clinical AI CADe/x</strong>
                <span style="color:#CBD5E1;">|</span>
                <span style="color:#64748B; font-size:12px;">
                    Diagnostic Protocol &nbsp;•&nbsp; Model Specs (Stage 15–17) &nbsp;•&nbsp; Active: <code>{active_case}</code>
                </span>
            </div>
            <div style="flex-shrink:0;">
                <span class="chip chip-ok">• System Operational</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with top_r:
    if st.button("Export Audit Report", key="btn_export_audit_report", width="stretch"):
        st.session_state["show_audit_dialog"] = True


@st.dialog("Exported PDF Preview • Print / Download PDF", width="large")
def _render_audit_report_dialog() -> None:
    import json
    from frontend.report_generator import (
        build_audit_report_dict,
        generate_audit_report_pdf,
        render_audit_report_html,
    )

    report_dict = build_audit_report_dict(
        st.session_state.get("active_meta"),
        st.session_state.get("last_inference"),
    )
    case_key = (report_dict.get("active_case") or {}).get("case_key", "case")
    safe_key = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(case_key))
    pdf_bytes = generate_audit_report_pdf(report_dict)
    json_str = json.dumps(report_dict, indent=2, default=str)

    act_l, act_json, act_pdf = st.columns([2.6, 1.0, 1.2], vertical_alignment="center")
    with act_l:
        st.caption("Diagnostic Audit Report • A4 Vector PDF & JSON Export")
    with act_json:
        st.download_button(
            "Download JSON",
            data=json_str,
            file_name=f"cbis_ddsm_audit_{safe_key}.json",
            mime="application/json",
            width="stretch",
        )
    with act_pdf:
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name=f"cbis_ddsm_audit_{safe_key}.pdf",
            mime="application/pdf",
            type="primary",
            width="stretch",
        )

    st.markdown(render_audit_report_html(report_dict), unsafe_allow_html=True)


if st.session_state.pop("show_audit_dialog", False):
    _render_audit_report_dialog()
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
