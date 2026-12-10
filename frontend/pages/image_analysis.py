"""Page 2: Image Analysis — Mammographic Image Acquisition & Inspection (image copy.png)."""

import os
import cv2
import numpy as np
import streamlit as st

from frontend.utils import compute_sha256_bytes, load_val_sample_catalog


def render_image_analysis() -> None:
    """Render Page 2: Image Analysis."""
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:10px; margin-bottom:4px;">
            <h1 style="margin:0; font-size:26px;">Image Analysis</h1>
            <span class="chip chip-blue">STAGE 1 / 3</span>
        </div>
        <p style="color:#475569; font-size:14px; margin-bottom:1.25rem;">
            Mammographic Image Acquisition & Inspection
        </p>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.15, 1.0], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("**Upload a full-field mammographic image**")
            uploaded = st.file_uploader(
                "Drag and drop PNG, JPG, or TIFF mammogram files",
                type=["png", "jpg", "jpeg", "tif", "tiff"],
                label_visibility="collapsed",
            )

            if uploaded is not None:
                raw_bytes = uploaded.getvalue()
                arr = np.frombuffer(raw_bytes, dtype=np.uint8)
                img_gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
                if img_gray is not None:
                    st.session_state["active_image"] = img_gray
                    st.session_state["active_meta"] = {
                        "source": "Uploaded File",
                        "filename": uploaded.name,
                        "size_bytes": len(raw_bytes),
                        "sha256": compute_sha256_bytes(raw_bytes),
                        "case_key": uploaded.name,
                        "view": "Custom Upload",
                        "ground_truth": "Unknown",
                    }
                else:
                    st.error("Could not decode the uploaded image as grayscale.")

            st.markdown("---")
            st.markdown("**Or load a verified CBIS-DDSM Validation Sample**")
            samples = load_val_sample_catalog(limit=12)
            if samples:
                labels = [
                    f"{s['case_key']} ({s['view']} • {s['pathology']})" for s in samples
                ]
                selected_idx = st.selectbox(
                    "Select CBIS-DDSM Validation Case",
                    range(len(samples)),
                    format_func=lambda i: labels[i],
                )
                if st.button("Load Selected Validation Sample", type="secondary", width="stretch"):
                    chosen = samples[selected_idx]
                    img_gray = cv2.imread(chosen["path"], cv2.IMREAD_GRAYSCALE)
                    if img_gray is not None:
                        with open(chosen["path"], "rb") as f:
                            file_bytes = f.read()
                        st.session_state["active_image"] = img_gray
                        st.session_state["active_meta"] = {
                            "source": "CBIS-DDSM Validation Manifest",
                            "filename": os.path.basename(chosen["path"]),
                            "size_bytes": len(file_bytes),
                            "sha256": compute_sha256_bytes(file_bytes),
                            "case_key": chosen["case_key"],
                            "view": chosen["view"],
                            "ground_truth": chosen["pathology"],
                        }
                        st.rerun()
            else:
                st.info("Validation sample manifest not found on disk; use file upload above.")

        # Compatibility summary card
        st.markdown(
            """
            <div class="clinical-card-muted">
                <div style="font-size:12px; font-weight:600; color:#64748B; margin-bottom:6px;">
                    ACQUISITION & MODEL INPUT SPECIFICATION
                </div>
                <div style="font-size:13px; color:#1E293B;">
                    • Supported inputs: 8-bit / 16-bit Grayscale <code>.PNG</code>, <code>.JPG</code>, <code>.TIFF</code><br/>
                    • Pipeline resize target: <code>256 × 256</code> via <code>cv2.INTER_AREA</code><br/>
                    • Channel tensor shape: <code>[1, 1, 256, 256]</code> (1-channel luminance)
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        img = st.session_state.get("active_image")
        meta = st.session_state.get("active_meta", {})

        st.markdown(
            """
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                <strong style="color:#0F172A;">Inspection Viewport</strong>
                <span class="chip chip-ok">VIEWPORT READY</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if img is not None:
            st.markdown('<div class="viewport-frame">', unsafe_allow_html=True)
            st.image(img, caption=f"{meta.get('case_key', 'Mammogram')} — Native Resolution", width="stretch", clamp=True)
            st.markdown("</div>", unsafe_allow_html=True)

            h, w = img.shape[:2]
            c_a, c_b = st.columns(2)
            c_a.metric("Spatial Dimensions", f"{w} × {h} px")
            c_b.metric("File Size", f"{meta.get('size_bytes', 0) / 1024:.1f} KB")

            c_c, c_d = st.columns(2)
            c_c.metric("View / Source", meta.get("view", "—"))
            c_d.metric("Reference Label", meta.get("ground_truth", "Unknown"))

            st.markdown(
                f"""
                <div class="clinical-card-muted mono-meta" style="margin-top:0.5rem;">
                    SHA-256: {meta.get('sha256', '')[:24]}...
                </div>
                """,
                unsafe_allow_html=True,
            )

            b1, b2 = st.columns(2)
            with b1:
                if st.button("Discard Image", type="secondary", width="stretch"):
                    st.session_state.pop("active_image", None)
                    st.session_state.pop("active_meta", None)
                    st.session_state.pop("last_inference", None)
                    st.rerun()
            with b2:
                if st.button("Continue to Preprocessing →", type="primary", width="stretch"):
                    st.session_state["nav_page"] = "Preprocessing"
                    st.rerun()
        else:
            st.markdown(
                """
                <div class="viewport-frame" style="min-height:320px; display:flex; flex-direction:column; justify-content:center; align-items:center; text-align:center;">
                    <div style="font-size:15px; font-weight:600; margin-bottom:6px;">No Image Loaded</div>
                    <div style="font-size:13px; color:#94A3B8; max-width:280px;">
                        Upload a mammogram or load a CBIS-DDSM validation sample on the left to inspect metadata.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
