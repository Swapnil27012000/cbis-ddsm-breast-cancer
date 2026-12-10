"""Page 1: Dashboard — Clinical Evaluation Overview (matches DESIGN.md + image.png)."""

import streamlit as st


def render_dashboard() -> None:
    """Render Page 1: Dashboard."""
    st.markdown(
        """
        <div style="margin-bottom: 0.5rem;">
            <span class="chip chip-blue">CLINICAL EVALUATION MODULE</span>
            <span style="font-size: 13px; color: #64748B; margin-left: 8px;">
                CBIS-DDSM Full-Field Mammography • CC / MLO Projections
            </span>
        </div>
        <h1 style="margin-top: 0; margin-bottom: 0.35rem; font-size: 30px;">
            Breast Cancer Detection System
        </h1>
        <p style="color: #475569; font-size: 15px; max-width: 780px; margin-bottom: 1.5rem;">
            Leakage-free computer-aided diagnostic research pipeline for full mammogram inspection,
            quantitative preprocessing exploration, and single-channel deep transfer learning on 4 GB VRAM.
        </p>
        """,
        unsafe_allow_html=True,
    )

    # Three-step workflow cards (mirrors image.png)
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 200px;">
                <div class="chip chip-blue" style="margin-bottom: 12px;">STAGE 1 / INTAKE</div>
                <h3 style="margin: 0 0 8px 0; font-size: 18px;">Upload Image</h3>
                <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 18px;">
                    Import a full-field mammogram image or select a verified CBIS-DDSM validation case.
                </p>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 10px; color: #64748B;">
                    .PNG • .JPG • .TIFF (Grayscale)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 200px;">
                <div class="chip chip-blue" style="margin-bottom: 12px;">STAGE 2 / FILTERS</div>
                <h3 style="margin: 0 0 8px 0; font-size: 18px;">Preprocessing</h3>
                <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 18px;">
                    Inspect Median/Bilateral denoising, CLAHE contrast enhancement, and Unsharp Masking.
                </p>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 10px; color: #64748B;">
                    Stage 5 Baseline • CLAHE • Median 3×3
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 200px;">
                <div class="chip chip-blue" style="margin-bottom: 12px;">STAGE 3 / INFERENCE</div>
                <h3 style="margin: 0 0 8px 0; font-size: 18px;">View Results</h3>
                <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 18px;">
                    Run ResNet-50, DenseNet-121, or EfficientNet-B0 with Stage 19 clinical decision thresholds.
                </p>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 10px; color: #64748B;">
                    Binary Benign/Malignant • ROC-AUC & Thresholds
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Ready for Intake Execution CTA banner
    cta_col1, cta_col2 = st.columns([4, 1], vertical_alignment="center")
    with cta_col1:
        st.markdown(
            """
            <div class="clinical-card-muted" style="margin-bottom: 0;">
                <strong style="color: #0F172A;">Ready for Intake Execution</strong><br/>
                <span style="font-size: 13px; color: #475569;">
                    Run the 3-step pipeline on a CBIS-DDSM validation sample or your own full mammogram image.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cta_col2:
        if st.button("Start Analysis →", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Image Analysis"
            st.rerun()

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Verified Stage 13 Dataset & Leakage Audit Summary
    st.markdown("#### Stage 13 Patient-Isolated Cohort Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train Split", "2,239 scans", "973 unique patients")
    m2.metric("Validation Split", "542 scans", "244 unique patients")
    m3.metric("Frozen Test Split", "644 scans", "318 unique patients")
    m4.metric("Quarantined Leaks", "143 scans", "31 conflict patients removed")
