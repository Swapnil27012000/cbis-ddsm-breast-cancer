"""Page 3: Preprocessing — Enhancement & Artifact Exploration (image copy 2.png)."""

import math
import streamlit as st

from frontend.utils import apply_visual_filters


def render_preprocessing() -> None:
    """Render Page 3: Preprocessing."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">
            <h1 style="margin:0; font-size:26px;">Preprocessing</h1>
            <span class="chip chip-blue">STAGE 2 / 3</span>
        </div>
        <p style="color:#475569; font-size:14px; margin-bottom:1rem;">
            Mammogram Enhancement & Denoising Exploration (Stages 5–12)
        </p>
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

    st.info(
        "**Stage 12 Scientific Note:** Use the controls below to visually inspect CLAHE, Denoising, and Unsharp Masking. "
        "Per Stage 12 strategy selection, **deep learning inference always uses the uncorrupted Stage 5 Baseline (`C1`)** "
        "so subtle microcalcifications are not blurred."
    )

    # Filter parameters row (3 cards matching image copy 2.png)
    st.markdown("#### Filter Pipeline Parameters")
    f1, f2, f3 = st.columns(3, gap="medium")

    with f1:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("**1. Denoising**")
        denoise_method = st.selectbox("Filter Mode", ["None", "Median", "Bilateral", "Gaussian"], index=0)
        kernel_size = st.slider("Kernel Size (px)", min_value=3, max_value=7, value=3, step=2)
        st.markdown("</div>", unsafe_allow_html=True)

    with f2:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("**2. Contrast Enhancement**")
        use_clahe = st.checkbox("Enable CLAHE", value=False)
        clahe_clip = st.slider("Clip Limit", min_value=1.0, max_value=4.0, value=2.0, step=0.5, disabled=not use_clahe)
        tile_grid = st.slider("Tile Grid Size", min_value=4, max_value=16, value=8, step=4, disabled=not use_clahe)
        st.markdown("</div>", unsafe_allow_html=True)

    with f3:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("**3. Sharpening**")
        use_unsharp = st.checkbox("Enable Unsharp Mask", value=False)
        unsharp_amount = st.slider("Sharpening Strength", min_value=0.2, max_value=2.0, value=1.0, step=0.2, disabled=not use_unsharp)
        st.markdown("</div>", unsafe_allow_html=True)

    result = apply_visual_filters(
        img_gray=img,
        denoise_method=denoise_method,
        kernel_size=kernel_size,
        use_clahe=use_clahe,
        clahe_clip=clahe_clip,
        tile_grid=tile_grid,
        use_unsharp=use_unsharp,
        unsharp_amount=unsharp_amount,
    )

    # Side-by-side Original vs Processed viewports
    v1, v2 = st.columns(2, gap="large")
    with v1:
        st.markdown("**Original / Baseline Image**")
        st.markdown('<div class="viewport-frame">', unsafe_allow_html=True)
        st.image(img, caption=f"{meta.get('case_key', 'Mammogram')} • Stage 5 Baseline", use_container_width=True, clamp=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with v2:
        active_tags = []
        if denoise_method != "None":
            active_tags.append(denoise_method)
        if use_clahe:
            active_tags.append("CLAHE")
        if use_unsharp:
            active_tags.append("Unsharp")
        tag_str = " + ".join(active_tags) if active_tags else "Baseline (Unmodified)"

        st.markdown(f"**Processed Preview** (`{tag_str}`)")
        st.markdown('<div class="viewport-frame">', unsafe_allow_html=True)
        st.image(result["image"], caption=f"Visual Preview • {tag_str}", use_container_width=True, clamp=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # Quantitative fidelity readout
    psnr_display = "∞ (Identical)" if math.isinf(result["psnr"]) else f"{result['psnr']:.2f} dB"
    q1, q2, q3 = st.columns(3)
    q1.metric("PSNR (vs. Baseline)", psnr_display)
    q2.metric("SSIM (vs. Baseline)", f"{result['ssim']:.4f}")
    q3.metric("Image Entropy", f"{result['entropy']:.3f} bits")

    if st.button("Proceed to Classification Results →", type="primary"):
        st.session_state["nav_page"] = "Results"
        st.rerun()
