"""Page 1: Dashboard — Clinical Evaluation Overview (matches Stitch screen 8cd7b3535b1b4606a892d93e880a1ea1)."""

import streamlit as st


def render_dashboard() -> None:
    """Render Page 1: Dashboard."""
    st.markdown(
        """
        <div style="margin-bottom: 0.5rem;">
            <span class="chip chip-blue">CLINICAL EVALUATION MODULE</span>
            <span style="font-size: 13px; color: #64748B; margin-left: 10px;">
                Standard Protocol CC / MLO • CBIS-DDSM Full-Field Mammography
            </span>
        </div>
        <h1 style="margin-top: 0; margin-bottom: 0.4rem; font-size: 32px; font-weight: 600; color: #0F172A;">
            Breast Cancer Detection System
        </h1>
        <p style="color: #475569; font-size: 15px; line-height: 1.55; max-width: 760px; margin-bottom: 1.5rem;">
            Computer-aided diagnostic research pipeline for full-field mammographic screening,
            quantitative preprocessing exploration, and single-channel deep learning classification.
        </p>
        """,
        unsafe_allow_html=True,
    )

    # Three-step workflow cards (mirrors Stitch Dashboard layout)
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 215px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="card-icon-box">⬆</div>
                    <h3 style="margin: 0 0 8px 0; font-size: 18px; font-weight: 600;">Upload Image</h3>
                    <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 0;">
                        Import full-field mammogram scans or load verified CBIS-DDSM validation cases.
                    </p>
                </div>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 12px; margin-top: 18px; color: #64748B; display: flex; justify-content: space-between;">
                    <span>.PNG / .JPG / .TIFF</span>
                    <span>→</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 215px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="card-icon-box">⚙</div>
                    <h3 style="margin: 0 0 8px 0; font-size: 18px; font-weight: 600;">Preprocessing</h3>
                    <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 0;">
                        Explore denoising, CLAHE contrast enhancement, and unsharp masking against Stage 5 baseline.
                    </p>
                </div>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 12px; margin-top: 18px; color: #64748B; display: flex; justify-content: space-between;">
                    <span>CLAHE • Median 3×3 • Unsharp</span>
                    <span>→</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            """
            <div class="clinical-card" style="min-height: 215px; display: flex; flex-direction: column; justify-content: space-between;">
                <div>
                    <div class="card-icon-box">☑</div>
                    <h3 style="margin: 0 0 8px 0; font-size: 18px; font-weight: 600;">View Results</h3>
                    <p style="color: #475569; font-size: 13.5px; line-height: 1.5; margin-bottom: 0;">
                        Run frozen ResNet-50, DenseNet-121, or EfficientNet-B0 inference with Stage 19 thresholds.
                    </p>
                </div>
                <div class="mono-meta" style="border-top: 1px solid #F1F5F9; padding-top: 12px; margin-top: 18px; color: #64748B; display: flex; justify-content: space-between;">
                    <span>Benign / Malignant • ROC-AUC</span>
                    <span>→</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Ready for Intake Execution CTA banner (mirrors Stitch CTA bar)
    st.markdown('<div class="clinical-card-muted" style="background:#F1F5F9; padding: 1rem 1.25rem;">', unsafe_allow_html=True)
    cta_col1, cta_col2 = st.columns([4.2, 1.1], vertical_alignment="center")
    with cta_col1:
        st.markdown(
            """
            <div style="display:flex; align-items:center; gap:14px;">
                <div style="width:36px; height:36px; border-radius:0.375rem; background:#FFFFFF; border:1px solid #CBD5E1; display:flex; align-items:center; justify-content:center; font-size:14px; color:#0F172A;">
                    ▶
                </div>
                <div>
                    <strong style="color:#0F172A; font-size:15px;">Ready for Intake Execution</strong><br/>
                    <span style="font-size:13px; color:#475569;">
                        Run continuous pipeline for standard full-field mammography projections (256×256 1-Ch)
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with cta_col2:
        if st.button("Start Analysis →", type="primary", width="stretch"):
            st.session_state["nav_page"] = "Image Analysis"
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    # Verified Stage 13 Dataset & Leakage Audit Summary
    st.markdown("#### Stage 13 Patient-Isolated Cohort Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Train Split", "2,239 scans", "973 unique patients")
    m2.metric("Validation Split", "542 scans", "244 unique patients")
    m3.metric("Frozen Test Split", "644 scans", "318 unique patients")
    m4.metric("Quarantined Leaks", "143 scans", "31 conflict patients removed")

    # Bottom 3-column metadata footer (mirrors Stitch footer with real verified specs)
    st.markdown(
        """
        <div class="dash-footer-bar">
            <div>
                <strong>Inference Architecture:</strong> 1-Ch Weight-Averaged ResNet-50 / DenseNet-121 / EfficientNet-B0
            </div>
            <div>
                <strong>Cohort Integrity:</strong> 3,425 Clean Scans • Zero Patient Overlap
            </div>
            <div>
                <strong>Runtime Profile:</strong> 4 GB VRAM Budget • FP32 Deterministic Inference
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
