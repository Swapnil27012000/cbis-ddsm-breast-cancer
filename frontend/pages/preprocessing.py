"""Page 3: Preprocessing — Enhancement & Artifact Exploration (matches image copy 2.png)."""

import math
import streamlit as st

from frontend.utils import apply_visual_filters


def _reset_filter_defaults() -> None:
    """Reset all visual exploration filters back to Stage 5 Baseline."""
    st.session_state["pp_denoise_method"] = "None"
    st.session_state["pp_kernel_size"] = 3
    st.session_state["pp_use_clahe"] = False
    st.session_state["pp_clahe_clip"] = 2.0
    st.session_state["pp_tile_grid"] = 8
    st.session_state["pp_use_unsharp"] = False
    st.session_state["pp_unsharp_amount"] = 1.0


def render_preprocessing() -> None:
    """Render Page 3: Preprocessing."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">
            <h1 style="margin:0; font-size:26px;">Preprocessing</h1>
            <span class="chip chip-blue">PIPELINE STAGE 02</span>
        </div>
        <p style="color:#475569; font-size:14px; margin-bottom:1rem;">
            Mammogram Enhancement & Artifact Reduction Exploration (Stages 5–12)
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

    # Initialize session defaults cleanly
    defaults = {
        "pp_denoise_method": "None",
        "pp_kernel_size": 3,
        "pp_use_clahe": False,
        "pp_clahe_clip": 2.0,
        "pp_tile_grid": 8,
        "pp_use_unsharp": False,
        "pp_unsharp_amount": 1.0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    result = apply_visual_filters(
        img_gray=img,
        denoise_method=st.session_state["pp_denoise_method"],
        kernel_size=st.session_state["pp_kernel_size"],
        use_clahe=st.session_state["pp_use_clahe"],
        clahe_clip=st.session_state["pp_clahe_clip"],
        tile_grid=st.session_state["pp_tile_grid"],
        use_unsharp=st.session_state["pp_use_unsharp"],
        unsharp_amount=st.session_state["pp_unsharp_amount"],
    )

    # Top row: Side-by-side Original vs Processed viewports (matches image copy 2.png)
    v1, v2 = st.columns(2, gap="large")
    with v1:
        with st.container(border=True):
            st.markdown("**Original Image** &nbsp; `STAGE 5 BASELINE`")
            st.image(
                result["base_image"],
                caption=f"{meta.get('case_key', 'Mammogram')} • {img.shape[1]}×{img.shape[0]} px",
                width="stretch",
                clamp=True,
            )

    with v2:
        active_tags = []
        if st.session_state["pp_denoise_method"] != "None":
            active_tags.append(st.session_state["pp_denoise_method"])
        if st.session_state["pp_use_clahe"]:
            active_tags.append("CLAHE")
        if st.session_state["pp_use_unsharp"]:
            active_tags.append("Unsharp")
        tag_str = " + ".join(active_tags) if active_tags else "Baseline (Unmodified)"

        with st.container(border=True):
            st.markdown(f"**Processed Image** &nbsp; `Active: {tag_str}`")
            st.image(
                result["image"],
                caption=f"Visual Preview • {tag_str}",
                width="stretch",
                clamp=True,
            )

    # Quantitative fidelity readout
    psnr_display = "∞ (Identical)" if math.isinf(result["psnr"]) else f"{result['psnr']:.2f} dB"
    q1, q2, q3 = st.columns(3)
    q1.metric("PSNR (vs. Baseline)", psnr_display)
    q2.metric("SSIM (vs. Baseline)", f"{result['ssim']:.4f}")
    q3.metric("Image Entropy", f"{result['entropy']:.3f} bits")

    st.info(
        "**Stage 12 Scientific Note:** Controls below adjust the visual preview only. "
        "Deep learning inference always uses the uncorrupted **Stage 5 Baseline (`C1`)** "
        "so sub-millimeter microcalcifications are never blurred."
    )

    # Filter parameters header + Reset Defaults button
    hdr_l, hdr_r = st.columns([4, 1], vertical_alignment="center")
    with hdr_l:
        st.markdown("#### Filter Pipeline Parameters")
    with hdr_r:
        st.button("↺ Reset Defaults", type="secondary", width="stretch", on_click=_reset_filter_defaults)

    f1, f2, f3 = st.columns(3, gap="medium")

    with f1:
        with st.container(border=True):
            st.markdown("**1. Denoising**")
            st.caption("Reduces impulse/thermal noise while inspecting edge preservation.")
            st.selectbox("Filter Mode", ["None", "Median", "Bilateral", "Gaussian"], key="pp_denoise_method")
            st.slider("Kernel Size (px)", min_value=3, max_value=7, step=2, key="pp_kernel_size")

    with f2:
        with st.container(border=True):
            st.markdown("**2. Contrast Enhancement**")
            st.caption("CLAHE expands local glandular contrast without background blowout.")
            st.checkbox("Enable CLAHE", key="pp_use_clahe")
            st.slider(
                "Clip Limit",
                min_value=1.0,
                max_value=4.0,
                step=0.5,
                key="pp_clahe_clip",
                disabled=not st.session_state["pp_use_clahe"],
            )
            st.slider(
                "Tile Grid Size",
                min_value=4,
                max_value=16,
                step=4,
                key="pp_tile_grid",
                disabled=not st.session_state["pp_use_clahe"],
            )

    with f3:
        with st.container(border=True):
            st.markdown("**3. Sharpening**")
            st.caption("Unsharp masking highlights high-frequency microcalcification edges.")
            st.checkbox("Enable Unsharp Mask", key="pp_use_unsharp")
            st.slider(
                "Sharpening Strength",
                min_value=0.2,
                max_value=2.0,
                step=0.2,
                key="pp_unsharp_amount",
                disabled=not st.session_state["pp_use_unsharp"],
            )

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    if st.button("Proceed to Classification Results →", type="primary"):
        st.session_state["nav_page"] = "Results"
        st.rerun()
