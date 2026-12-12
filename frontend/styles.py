"""Clinical Precision AI design system CSS for Streamlit."""

import streamlit as st


def inject_clinical_css() -> None:
    """Inject Inter/JetBrains Mono fonts and Clinical Minimalism tokens from DESIGN.md."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg-canvas: #F8FAFC;
            --bg-surface: #FFFFFF;
            --bg-subsurface: #F1F5F9;
            --text-primary: #0F172A;
            --text-secondary: #1E293B;
            --text-muted: #475569;
            --text-subtle: #64748B;
            --accent-blue: #2563EB;
            --accent-blue-dark: #1D4ED8;
            --accent-wash: #EFF6FF;
            --border-hairline: #E2E8F0;
            --border-strong: #CBD5E1;
            --danger-text: #B91C1C;
            --danger-bg: #FEF2F2;
            --danger-border: #FECACA;
            --success-text: #047857;
            --success-bg: #ECFDF5;
            --success-border: #A7F3D0;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--text-secondary);
        }

        .stApp {
            background-color: var(--bg-canvas);
        }

        /* Hide default Streamlit Deploy / Toolbar header and tighten top padding */
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            display: none !important;
        }
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 1.15rem !important;
        }

        /* Tabular numerals for clinical metrics */
        .tnum, [data-testid="stMetricValue"] {
            font-variant-numeric: tabular-nums;
            font-feature-settings: "tnum" 1;
        }

        code, .mono-meta {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 12px !important;
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background-color: var(--bg-surface);
            border-right: 1px solid var(--border-hairline);
        }
        [data-testid="stSidebarNav"] {
            display: none !important;
        }
        /* Clean nav rail buttons in sidebar (targets .st-key-nav_* wrappers) */
        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.35rem !important;
        }
        [data-testid="stSidebar"] [class*="st-key-nav_"] button {
            background-color: transparent !important;
            color: #475569 !important;
            border: 1px solid transparent !important;
            border-radius: 0.375rem !important;
            font-weight: 500 !important;
            display: flex !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.5rem 0.75rem !important;
            box-shadow: none !important;
        }
        [data-testid="stSidebar"] [class*="st-key-nav_"] button > div {
            justify-content: flex-start !important;
            text-align: left !important;
            width: 100% !important;
        }
        [data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }

        /* Hairline card container */
        .clinical-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 0.5rem;
            padding: 1.25rem;
            margin-bottom: 1rem;
        }

        .clinical-card-muted {
            background: var(--bg-subsurface);
            border: 1px solid var(--border-hairline);
            border-radius: 0.5rem;
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }

        .clinical-topbar {
            background: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 0.5rem;
            padding: 0.55rem 1rem;
            margin-bottom: 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: nowrap;
            gap: 0.75rem;
            min-height: 44px;
        }

        /* Diagnostic chips */
        .chip {
            display: inline-block;
            padding: 2px 10px;
            border-radius: 0.25rem;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            line-height: 20px;
        }
        .chip-blue {
            background: var(--accent-wash);
            color: var(--accent-blue-dark);
            border: 1px solid #BFDBFE;
        }
        .chip-benign {
            background: #F8FAFC;
            color: #334155;
            border: 1px solid #E2E8F0;
        }
        .chip-malignant {
            background: var(--danger-bg);
            color: var(--danger-text);
            border: 1px solid var(--danger-border);
        }
        .chip-ok {
            background: var(--success-bg);
            color: var(--success-text);
            border: 1px solid var(--success-border);
        }

        /* Dark radiological viewport */
        .viewport-frame {
            background: #0F172A;
            border: 1px solid var(--border-hairline);
            border-radius: 0.75rem;
            padding: 0.75rem;
            color: #E2E8F0;
        }

        /* Research prototype disclaimer */
        .disclaimer-banner {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            color: #92400E;
            border-radius: 0.375rem;
            padding: 0.6rem 0.9rem;
            font-size: 12.5px;
            margin-bottom: 1rem;
        }

        /* Primary button refinement */
        .stButton > button[kind="primary"] {
            background-color: #0F172A;
            border: 1px solid #0F172A;
            color: #FFFFFF;
            border-radius: 0.375rem;
            font-weight: 500;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1E293B;
            border-color: #1E293B;
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF;
            border: 1px solid var(--border-strong);
            color: var(--text-primary);
            border-radius: 0.375rem;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: #F8FAFC;
            border-color: #94A3B8;
        }

        /* Card icon badge */
        .card-icon-box {
            width: 38px;
            height: 38px;
            border-radius: 0.375rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 16px;
            color: #0F172A;
            margin-bottom: 14px;
        }

        .dash-footer-bar {
            border-top: 1px solid #E2E8F0;
            margin-top: 1.75rem;
            padding-top: 0.9rem;
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 1rem;
            font-size: 12px;
            color: #475569;
        }

        /* Clinical HTML data tables (avoids pyarrow dependency) */
        .clinical-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            font-variant-numeric: tabular-nums;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 0.375rem;
            margin-bottom: 1rem;
        }
        .clinical-table th {
            background: #F8FAFC;
            color: #64748B;
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            text-align: left;
            padding: 10px 12px;
            border-bottom: 1px solid #E2E8F0;
        }
        .clinical-table td {
            padding: 9px 12px;
            border-bottom: 1px solid #F1F5F9;
            color: #0F172A;
        }
        .clinical-table tr:hover td {
            background: #F8FAFC;
        }

        h1, h2, h3 {
            color: var(--text-primary);
            letter-spacing: -0.015em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
