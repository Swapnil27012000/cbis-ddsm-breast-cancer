"""Page 4: Classification Results — Frozen Model Inference & Benchmarks (image copy 3.png)."""

import os
import streamlit as st

from frontend.utils import (
    MODEL_SPECS,
    load_stage17_comparison,
    load_stage19_summary,
    project_path,
    run_single_inference,
)


def render_results() -> None:
    """Render Page 4: Classification Results."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">
            <h1 style="margin:0; font-size:26px;">Classification Results</h1>
            <span class="chip chip-blue">STAGE 3 / 3</span>
        </div>
        <p style="color:#475569; font-size:14px; margin-bottom:1rem;">
            Deep Neural Network Inference & Audited Benchmark Reference
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-banner">
            <strong>Research Prototype Notice:</strong> Trained on CBIS-DDSM 256×256 digitized film mammograms.
            Not clinically validated—must not be used for standalone patient diagnosis.
        </div>
        """,
        unsafe_allow_html=True,
    )

    img = st.session_state.get("active_image")
    meta = st.session_state.get("active_meta", {})

    if img is None:
        st.warning("No active mammogram loaded. Please upload or select a scan in **Image Analysis** first.")
        if st.button("Go to Image Analysis →", type="primary"):
            st.session_state["nav_page"] = "Image Analysis"
            st.rerun()
        return

    left_col, right_col = st.columns([1.05, 1.0], gap="large")

    with right_col:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("**Active Model Architecture & Operating Threshold**")

        model_name = st.selectbox("Select Frozen Architecture", list(MODEL_SPECS.keys()), index=0)
        spec = MODEL_SPECS[model_name]

        mode_options = list(spec["thresholds"].keys()) + ["Custom Threshold"]
        selected_mode = st.selectbox("Clinical Operating Mode (Stage 19 Phase B)", mode_options, index=0)
        if selected_mode == "Custom Threshold":
            threshold = st.slider("Decision Threshold (τ)", min_value=0.20, max_value=0.80, value=0.50, step=0.02)
        else:
            threshold = spec["thresholds"][selected_mode]

        st.markdown(
            f"""
            <div class="mono-meta" style="color:#475569; margin: 6px 0 12px 0;">
                Params: {spec['params']} • Input: [1, 1, 256, 256] • τ = {threshold:.2f}
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("▶ Execute Deep Learning Inference", type="primary", use_container_width=True):
            with st.spinner(f"Running {model_name} FP32 inference..."):
                res = run_single_inference(model_name, img, threshold)
                st.session_state["last_inference"] = res

        st.markdown("</div>", unsafe_allow_html=True)

        # Prediction Readout Card
        res = st.session_state.get("last_inference")
        if res and res["model_name"] == model_name:
            # Re-evaluate threshold dynamically if slider changed
            pred_class = 1 if res["probability"] >= threshold else 0
            pred_label = "MALIGNANT" if pred_class == 1 else "BENIGN"
            chip_cls = "chip-malignant" if pred_class == 1 else "chip-benign"

            p_col1, p_col2 = st.columns(2)
            with p_col1:
                st.markdown(
                    f"""
                    <div class="clinical-card">
                        <div style="font-size:11px; font-weight:600; color:#64748B;">PREDICTED CLASS</div>
                        <div style="margin-top:8px;">
                            <span class="chip {chip_cls}" style="font-size:14px; padding:4px 12px;">{pred_label}</span>
                        </div>
                        <div style="font-size:12px; color:#64748B; margin-top:8px;">
                            Reference: {meta.get('ground_truth', 'Unknown')}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with p_col2:
                st.markdown(
                    f"""
                    <div class="clinical-card">
                        <div style="font-size:11px; font-weight:600; color:#64748B;">SIGMOID PROBABILITY</div>
                        <div class="tnum" style="font-size:26px; font-weight:700; color:#0F172A; margin-top:4px;">
                            {res['probability'] * 100:.2f}%
                        </div>
                        <div class="mono-meta" style="color:#64748B;">
                            Logit: {res['logit']:+.4f} • {res['latency_ms']:.1f} ms ({res['device']})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                """
                <div class="clinical-card-muted">
                    <strong>Awaiting Model Execution</strong><br/>
                    <span style="font-size:13px; color:#475569;">
                        Click <em>Execute Deep Learning Inference</em> above to compute sigmoid probability.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Real Benchmark Baseline Card (from Stage 17 / Stage 19)
        val_auc_str = f"{spec['val_auc']:.4f}" if spec["val_auc"] is not None else "—"
        st.markdown(
            f"""
            <div class="clinical-card">
                <div style="font-size:11px; font-weight:600; color:#64748B; margin-bottom:8px;">
                    AUDITED BENCHMARK BASELINE ({model_name.upper()})
                </div>
                <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:8px; text-align:center;">
                    <div><div style="font-size:11px; color:#64748B;">Test AUC (N=644)</div><strong class="tnum">{spec['test_auc']:.4f}</strong></div>
                    <div><div style="font-size:11px; color:#64748B;">Test Acc</div><strong class="tnum">{spec['test_acc']*100:.2f}%</strong></div>
                    <div><div style="font-size:11px; color:#64748B;">Test Sens</div><strong class="tnum">{spec['test_sens']*100:.2f}%</strong></div>
                    <div><div style="font-size:11px; color:#64748B;">Val AUC (N=542)</div><strong class="tnum">{val_auc_str}</strong></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with left_col:
        st.markdown("**Model Input Viewport (`256 × 256` Stage 5 Baseline)**")
        st.markdown('<div class="viewport-frame">', unsafe_allow_html=True)
        if res:
            st.image(res["preview_256"], caption=f"{meta.get('case_key', 'Scan')} • Tensor [1, 1, 256, 256]", use_container_width=True, clamp=True)
        else:
            st.image(img, caption=f"{meta.get('case_key', 'Scan')} • Ready for 256×256 resize", use_container_width=True, clamp=True)
        st.markdown("</div>", unsafe_allow_html=True)

        if st.button("← Analyze Another Image", type="secondary", use_container_width=True):
            st.session_state["nav_page"] = "Image Analysis"
            st.rerun()

    # Expandable Audited Comparative Tables & ROC Curves
    with st.expander("Stage 17 Frozen Test Benchmark & Stage 19 Threshold Summary", expanded=False):
        t1, t2 = st.tabs(["Test Comparison (N=644)", "Validation Thresholds (N=542)"])
        with t1:
            df17 = load_stage17_comparison()
            if df17 is not None:
                st.dataframe(
                    df17[["architecture", "parameters", "accuracy", "sensitivity", "specificity", "f1_score", "roc_auc"]],
                    use_container_width=True,
                    hide_index=True,
                )
            roc_path = project_path("results/stage17/stage17_1_comparative_roc_curves.png")
            if os.path.exists(roc_path):
                st.image(roc_path, caption="Stage 17.1 Comparative ROC Curves (N=644 Frozen Test)", use_container_width=True)
        with t2:
            df19 = load_stage19_summary()
            if df19 is not None:
                st.dataframe(
                    df19[["architecture", "roc_auc", "f1_opt_tau", "f1_opt_f1", "youden_j_opt_tau", "youden_j_opt_spec", "sens_85_tau", "sens_85_sens", "sens_85_spec"]],
                    use_container_width=True,
                    hide_index=True,
                )
