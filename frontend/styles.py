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
            padding: 0.65rem 1rem;
            margin-bottom: 1.25rem;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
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
            background-color: var(--accent-blue);
            border: 1px solid var(--accent-blue);
            color: #FFFFFF;
            border-radius: 0.25rem;
            font-weight: 500;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: var(--accent-blue-dark);
            border-color: var(--accent-blue-dark);
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF;
            border: 1px solid var(--border-strong);
            color: var(--text-primary);
            border-radius: 0.25rem;
        }

        h1, h2, h3 {
            color: var(--text-primary);
            letter-spacing: -0.015em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
