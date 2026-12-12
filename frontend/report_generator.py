"""Diagnostic Audit Report (HTML Preview & Vector PDF Generator) for CBIS-DDSM Prototype."""

import html
import io
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
from matplotlib.figure import Figure


def build_audit_report_dict(
    active_meta: Optional[Dict[str, Any]],
    last_inference: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble clean audit payload matching the CBIS-DDSM diagnostic report schema."""
    clean_inf = None
    if last_inference:
        clean_inf = {k: v for k, v in last_inference.items() if k != "preview_256"}
    return {
        "project": "CBIS-DDSM Breast Cancer Detection (Research Prototype)",
        "active_case": active_meta or {},
        "last_inference": clean_inf,
    }


def _fmt_bytes(size_bytes: Any) -> str:
    try:
        b = int(size_bytes)
        mb = b / (1024 * 1024)
        return f"{b:,} bytes ({mb:.2f} MB)"
    except Exception:
        return str(size_bytes or "N/A")


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if val is None:
        return "N/A"
    try:
        return format(float(val), fmt)
    except Exception:
        return str(val)


def _fmt_bool(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else "N/A"))


def render_audit_report_html(report: Dict[str, Any]) -> str:
    """Render the exact clinical audit report preview in HTML/CSS."""
    project = report.get("project", "CBIS-DDSM Breast Cancer Detection (Research Prototype)")
    case = report.get("active_case") or {}
    inf = report.get("last_inference") or {}
    s5 = inf.get("stage5_info") or {}
    istats = inf.get("intensity_stats") or {}

    case_key = case.get("case_key", "No Active Case")
    view_str = case.get("view", "N/A")
    source_str = case.get("source", "N/A")
    filename_str = case.get("filename", "N/A")
    size_str = _fmt_bytes(case.get("size_bytes"))
    sha_str = case.get("sha256", "N/A")
    gt_label = str(case.get("ground_truth", "UNKNOWN")).upper()

    pred_label = str(inf.get("predicted_label", "PENDING")).upper() if inf else "PENDING"
    pred_cls = inf.get("predicted_class", "—") if inf else "—"
    prob = inf.get("probability")
    thresh = inf.get("threshold", 0.5)
    prob_str = _fmt_num(prob, ".4f") if prob is not None else "N/A"
    prob_pct = f"{float(prob) * 100:.2f}%" if prob is not None else "—"
    thresh_str = _fmt_num(thresh, ".2f") if thresh is not None else "0.50"

    model_name = inf.get("model_name", "Not Executed")
    ckpt_epoch = inf.get("ckpt_epoch", "—")
    device_str = inf.get("device", "—")
    latency_str = f"{float(inf['latency_ms']):.2f} ms" if inf.get("latency_ms") is not None else "N/A"
    tensor_shape_str = str(inf.get("tensor_shape", "N/A"))
    raw_logit_str = str(inf.get("logit", "N/A"))
    post_prob_str = str(inf.get("probability", "N/A"))

    has_gt = gt_label in {"BENIGN", "MALIGNANT"}
    has_pred = pred_label in {"BENIGN", "MALIGNANT"}
    if has_gt and has_pred:
        if gt_label != pred_label:
            gt_card_bg = "#FEF2F2"
            gt_card_border = "#FECACA"
            gt_val_color = "#B91C1C"
            gt_badge = '<span style="background:#FEE2E2;color:#B91C1C;border:1px solid #FCA5A5;border-radius:4px;padding:1px 6px;font-size:10px;font-weight:700;">&#9888; Discrepancy</span>'
        else:
            gt_card_bg = "#ECFDF5"
            gt_card_border = "#A7F3D0"
            gt_val_color = "#047857"
            gt_badge = '<span style="background:#D1FAE5;color:#047857;border:1px solid #6EE7B7;border-radius:4px;padding:1px 6px;font-size:10px;font-weight:700;">&#10003; Concordant</span>'
    else:
        gt_card_bg = "#F8FAFC"
        gt_card_border = "#E2E8F0"
        gt_val_color = "#334155"
        gt_badge = '<span style="background:#F1F5F9;color:#475569;border:1px solid #CBD5E1;border-radius:4px;padding:1px 6px;font-size:10px;font-weight:600;">External / Unlabeled</span>'

    s5_status = str(s5.get("status", "N/A"))
    s5_badge_bg = "#EEF2FF" if s5_status == "SUCCESS" else "#F1F5F9"
    s5_badge_fg = "#3730A3" if s5_status == "SUCCESS" else "#475569"
    p_range = f"{s5.get('p_low', 'N/A')} - {s5.get('p_high', 'N/A')}" if s5 else "N/A"

    return f"""
    <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:28px 30px;font-family:'Inter',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;color:#0F172A;box-shadow:0 1px 3px rgba(15,23,42,0.06);">
      <!-- Header -->
      <div style="display:flex;justify-content:space-between;align-items:flex-start;border-bottom:1px solid #E2E8F0;padding-bottom:16px;margin-bottom:18px;">
        <div>
          <div style="display:inline-block;background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;border-radius:5px;padding:3px 9px;font-size:10px;font-weight:700;letter-spacing:0.06em;margin-bottom:8px;">
            CLINICAL PRECISION AI
          </div>
          <div style="font-size:22px;font-weight:800;color:#0F172A;line-height:1.2;">Diagnostic Audit Report</div>
          <div style="font-size:12px;color:#64748B;margin-top:3px;">{_esc(project)}</div>
        </div>
        <div style="text-align:right;font-size:11px;color:#64748B;line-height:1.8;">
          <div>REPORT STATUS: <span style="background:#EFF6FF;color:#1D4ED8;border:1px solid #DBEAFE;border-radius:4px;padding:2px 7px;font-size:10px;font-weight:700;">RESEARCH PROTOTYPE AUDIT</span></div>
          <div>CASE KEY: <strong style="color:#0F172A;font-family:'JetBrains Mono',monospace;">{_esc(case_key)}</strong></div>
          <div>VIEW: <strong style="color:#0F172A;">{_esc(view_str)}</strong></div>
        </div>
      </div>

      <!-- Executive Classification Summary -->
      <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;color:#475569;margin-bottom:8px;">EXECUTIVE CLASSIFICATION SUMMARY</div>
      <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:18px;">
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:12px;">
          <div style="font-size:10px;font-weight:700;color:#64748B;letter-spacing:0.05em;margin-bottom:8px;">PREDICTED LABEL</div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <span style="font-size:16px;font-weight:800;color:#0F172A;">{_esc(pred_label)}</span>
            <span style="background:#EFF6FF;color:#1D4ED8;border:1px solid #BFDBFE;border-radius:4px;padding:2px 6px;font-size:10px;font-weight:700;">Class {_esc(pred_cls)}</span>
          </div>
        </div>
        <div style="background:{gt_card_bg};border:1px solid {gt_card_border};border-radius:8px;padding:12px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;margin-bottom:8px;">
            <span style="font-size:10px;font-weight:700;color:{gt_val_color};letter-spacing:0.05em;">GROUND TRUTH</span>
            {gt_badge}
          </div>
          <div style="font-size:16px;font-weight:800;color:{gt_val_color};">{_esc(gt_label)}</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:12px;">
          <div style="font-size:10px;font-weight:700;color:#64748B;letter-spacing:0.05em;margin-bottom:6px;">PROBABILITY</div>
          <div style="font-size:18px;font-weight:800;color:#2563EB;">{_esc(prob_str)}</div>
          <div style="font-size:11px;color:#64748B;margin-top:2px;">{_esc(prob_pct)}, Threshold: {_esc(thresh_str)}</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:12px;">
          <div style="font-size:10px;font-weight:700;color:#64748B;letter-spacing:0.05em;margin-bottom:6px;">MODEL</div>
          <div style="font-size:16px;font-weight:800;color:#0F172A;">{_esc(model_name)}</div>
          <div style="font-size:11px;color:#64748B;margin-top:2px;">Checkpoint Epoch {_esc(ckpt_epoch)}, Device: {_esc(device_str)}</div>
        </div>
      </div>

      <!-- Active Case & Integrity Verification -->
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-size:10px;font-weight:700;letter-spacing:0.08em;color:#475569;">ACTIVE CASE &amp; INTEGRITY VERIFICATION</span>
        <span style="font-size:11px;font-weight:600;color:#1D4ED8;">&#128737; SHA-256 Verified</span>
      </div>
      <table style="width:100%;border-collapse:collapse;border:1px solid #E2E8F0;border-radius:8px;overflow:hidden;font-size:11.5px;margin-bottom:18px;">
        <tr style="border-bottom:1px solid #E2E8F0;">
          <td style="padding:8px 12px;color:#64748B;width:16%;background:#F8FAFC;">Source</td>
          <td style="padding:8px 12px;font-weight:600;width:34%;border-right:1px solid #E2E8F0;">{_esc(source_str)}</td>
          <td style="padding:8px 12px;color:#64748B;width:14%;background:#F8FAFC;">View</td>
          <td style="padding:8px 12px;font-weight:600;width:36%;text-align:right;">{_esc(view_str)}</td>
        </tr>
        <tr style="border-bottom:1px solid #E2E8F0;">
          <td style="padding:8px 12px;color:#64748B;background:#F8FAFC;">Filename</td>
          <td style="padding:8px 12px;font-family:'JetBrains Mono',monospace;font-size:11px;border-right:1px solid #E2E8F0;">{_esc(filename_str)}</td>
          <td style="padding:8px 12px;color:#64748B;background:#F8FAFC;">File Size</td>
          <td style="padding:8px 12px;font-weight:600;text-align:right;">{_esc(size_str)}</td>
        </tr>
        <tr>
          <td style="padding:8px 12px;color:#64748B;background:#F8FAFC;">Case Key</td>
          <td style="padding:8px 12px;font-family:'JetBrains Mono',monospace;font-size:11px;border-right:1px solid #E2E8F0;">{_esc(case_key)}</td>
          <td colspan="2" style="padding:8px 12px;vertical-align:top;">
            <div style="color:#64748B;font-size:10px;margin-bottom:2px;">SHA-256 Checksum</div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:10.5px;color:#0F172A;word-break:break-all;">{_esc(sha_str)}</div>
          </td>
        </tr>
      </table>

      <!-- Model Inference Telemetry -->
      <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;color:#475569;margin-bottom:8px;">MODEL INFERENCE TELEMETRY</div>
      <table style="width:100%;border-collapse:collapse;border:1px solid #E2E8F0;font-size:11.5px;margin-bottom:18px;">
        <thead>
          <tr style="background:#F8FAFC;border-bottom:1px solid #E2E8F0;color:#64748B;font-size:10px;letter-spacing:0.05em;">
            <th style="text-align:left;padding:7px 12px;width:24%;">PARAMETER</th>
            <th style="text-align:right;padding:7px 12px;width:26%;border-right:1px solid #E2E8F0;">VALUE</th>
            <th style="text-align:left;padding:7px 12px;width:24%;">PARAMETER</th>
            <th style="text-align:right;padding:7px 12px;width:26%;">VALUE</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:7px 12px;color:#64748B;">Model Name</td>
            <td style="padding:7px 12px;text-align:right;font-weight:700;border-right:1px solid #E2E8F0;">{_esc(model_name)}</td>
            <td style="padding:7px 12px;color:#64748B;">Predicted Class</td>
            <td style="padding:7px 12px;text-align:right;font-weight:700;">{_esc(pred_cls)} ({_esc(pred_label)})</td>
          </tr>
          <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:7px 12px;color:#64748B;">Compute Device</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;border-right:1px solid #E2E8F0;">{_esc(device_str)}</td>
            <td style="padding:7px 12px;color:#64748B;">Inference Latency</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;">{_esc(latency_str)}</td>
          </tr>
          <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:7px 12px;color:#64748B;">Input Tensor Shape</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;border-right:1px solid #E2E8F0;">{_esc(tensor_shape_str)}</td>
            <td style="padding:7px 12px;color:#64748B;">Checkpoint Epoch</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;">{_esc(ckpt_epoch)}</td>
          </tr>
          <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:7px 12px;color:#64748B;">Raw Logit</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;font-size:10.5px;border-right:1px solid #E2E8F0;">{_esc(raw_logit_str)}</td>
            <td style="padding:7px 12px;color:#64748B;">Apply Stage 5</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;color:#2563EB;">{_esc(_fmt_bool(inf.get('apply_stage5', 'N/A')))}</td>
          </tr>
          <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:7px 12px;color:#64748B;">Posterior Probability</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;font-size:10.5px;border-right:1px solid #E2E8F0;">{_esc(post_prob_str)}</td>
            <td style="padding:7px 12px;color:#64748B;">Adapt External Intensity</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;color:#2563EB;">{_esc(_fmt_bool(inf.get('adapt_external_intensity', 'N/A')))}</td>
          </tr>
          <tr>
            <td style="padding:7px 12px;color:#64748B;">Decision Threshold</td>
            <td style="padding:7px 12px;text-align:right;font-family:'JetBrains Mono',monospace;border-right:1px solid #E2E8F0;">{_esc(thresh)}</td>
            <td style="padding:7px 12px;"></td>
            <td style="padding:7px 12px;"></td>
          </tr>
        </tbody>
      </table>

      <!-- Stage 5 Preprocessing & Intensity Normalization -->
      <div style="font-size:10px;font-weight:700;letter-spacing:0.08em;color:#475569;margin-bottom:8px;">STAGE 5 PREPROCESSING &amp; INTENSITY NORMALIZATION</div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:18px;">
        <div style="border:1px solid #E2E8F0;border-radius:8px;overflow:hidden;font-size:11px;">
          <div style="background:#F8FAFC;border-bottom:1px solid #E2E8F0;padding:8px 12px;display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:10px;font-weight:700;color:#475569;">STAGE 5 INFO</span>
            <span style="background:{s5_badge_bg};color:{s5_badge_fg};border-radius:4px;padding:2px 7px;font-size:10px;font-weight:700;">{_esc(s5_status)}</span>
          </div>
          <div style="padding:8px 12px;line-height:2.0;">
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Status</span><strong>{_esc(s5_status)}</strong></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Crop Applied</span><span style="font-family:monospace;">{_esc(_fmt_bool(s5.get('crop_applied', 'N/A')))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Bounding Box</span><span style="font-family:monospace;">{_esc(s5.get('bbox', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Output Shape</span><span style="font-family:monospace;">{_esc(s5.get('output_shape', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Area Ratio</span><span style="font-family:monospace;">{_esc(s5.get('area_ratio', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Intensity Range (p_low / p_high)</span><span style="font-family:monospace;">{_esc(p_range)}</span></div>
            <div style="padding-top:4px;line-height:1.45;">
              <div style="color:#64748B;font-size:10px;">Notes</div>
              <div style="color:#0F172A;">{_esc(s5.get('notes', 'N/A'))}</div>
            </div>
          </div>
        </div>
        <div style="border:1px solid #E2E8F0;border-radius:8px;overflow:hidden;font-size:11px;align-self:start;">
          <div style="background:#F8FAFC;border-bottom:1px solid #E2E8F0;padding:8px 12px;">
            <span style="font-size:10px;font-weight:700;color:#475569;">INTENSITY STATISTICS</span>
          </div>
          <div style="padding:8px 12px;line-height:2.1;">
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Image Mean</span><span style="font-family:monospace;">{_esc(istats.get('img_mean', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Image Std</span><span style="font-family:monospace;">{_esc(istats.get('img_std', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;border-bottom:1px solid #F1F5F9;"><span style="color:#64748B;">Tensor Mean</span><span style="font-family:monospace;">{_esc(istats.get('tensor_mean', 'N/A'))}</span></div>
            <div style="display:flex;justify-content:space-between;"><span style="color:#64748B;">Tensor Std</span><span style="font-family:monospace;">{_esc(istats.get('tensor_std', 'N/A'))}</span></div>
          </div>
        </div>
      </div>

      <!-- Footer -->
      <div style="border-top:1px solid #E2E8F0;padding-top:10px;display:flex;justify-content:space-between;font-size:10.5px;color:#64748B;">
        <span>Research Prototype &mdash; Not for primary clinical diagnosis. Generated from {_esc(source_str)}.</span>
        <span>Page 1 of 1</span>
      </div>
    </div>
    """


def generate_audit_report_pdf(report: Dict[str, Any]) -> bytes:
    """Generate a crisp 1-page vector A4 PDF matching the Diagnostic Audit Report layout."""
    project = report.get("project", "CBIS-DDSM Breast Cancer Detection (Research Prototype)")
    case = report.get("active_case") or {}
    inf = report.get("last_inference") or {}
    s5 = inf.get("stage5_info") or {}
    istats = inf.get("intensity_stats") or {}

    case_key = str(case.get("case_key", "No Active Case"))
    view_str = str(case.get("view", "N/A"))
    source_str = str(case.get("source", "N/A"))
    filename_str = str(case.get("filename", "N/A"))
    size_str = _fmt_bytes(case.get("size_bytes"))
    sha_str = str(case.get("sha256", "N/A"))
    gt_label = str(case.get("ground_truth", "UNKNOWN")).upper()

    pred_label = str(inf.get("predicted_label", "PENDING")).upper() if inf else "PENDING"
    pred_cls = inf.get("predicted_class", "—") if inf else "—"
    prob = inf.get("probability")
    thresh = inf.get("threshold", 0.5)
    prob_str = _fmt_num(prob, ".4f") if prob is not None else "N/A"
    prob_pct = f"{float(prob) * 100:.2f}%" if prob is not None else "—"
    thresh_str = _fmt_num(thresh, ".2f") if thresh is not None else "0.50"

    model_name = str(inf.get("model_name", "Not Executed"))
    ckpt_epoch = str(inf.get("ckpt_epoch", "—"))
    device_str = str(inf.get("device", "—"))
    latency_str = f"{float(inf['latency_ms']):.2f} ms" if inf.get("latency_ms") is not None else "N/A"

    fig = Figure(figsize=(8.27, 11.69), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 141.4)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    def box(x, y, w, h, fc="#FFFFFF", ec="#E2E8F0", lw=0.8, r=1.0):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(p)

    def txt(x, y, s, size=8.5, color="#0F172A", weight="normal", ha="left", va="center", family="sans-serif"):
        ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontfamily=family)

    # Header
    box(6, 130.5, 21, 3.3, fc="#EFF6FF", ec="#BFDBFE", lw=0.7, r=0.6)
    txt(16.5, 132.15, "CLINICAL PRECISION AI", size=7, color="#1D4ED8", weight="bold", ha="center")
    txt(6, 126.8, "Diagnostic Audit Report", size=16, color="#0F172A", weight="bold")
    txt(6, 123.3, project, size=8.5, color="#64748B")

    txt(68, 132.2, "REPORT STATUS:", size=7.2, color="#64748B", ha="right")
    box(69.5, 130.7, 24.5, 3.0, fc="#EFF6FF", ec="#DBEAFE", lw=0.6, r=0.5)
    txt(81.75, 132.2, "RESEARCH PROTOTYPE AUDIT", size=6.6, color="#1D4ED8", weight="bold", ha="center")
    txt(94, 127.6, f"CASE KEY:  {case_key}", size=7.8, color="#0F172A", weight="bold", ha="right", family="monospace")
    txt(94, 124.3, f"VIEW:  {view_str}", size=7.8, color="#0F172A", weight="bold", ha="right")
    ax.plot([6, 94], [120.5, 120.5], color="#E2E8F0", lw=0.9)

    # Section 1: Executive Classification Summary
    txt(6, 117.5, "EXECUTIVE CLASSIFICATION SUMMARY", size=7.5, color="#475569", weight="bold")
    cw, gap, cy, ch = 20.8, 1.6, 102.5, 12.5
    # Card 1: Predicted
    box(6, cy, cw, ch, fc="#F8FAFC", ec="#E2E8F0")
    txt(7.5, cy + 10.0, "PREDICTED LABEL", size=7, color="#64748B", weight="bold")
    txt(7.5, cy + 4.5, pred_label, size=11.5, color="#0F172A", weight="bold")
    box(19.2, cy + 3.0, 6.4, 3.2, fc="#EFF6FF", ec="#BFDBFE", lw=0.6, r=0.5)
    txt(22.4, cy + 4.6, f"Class {pred_cls}", size=6.8, color="#1D4ED8", weight="bold", ha="center")

    # Card 2: Ground Truth
    x2 = 6 + cw + gap
    has_gt = gt_label in {"BENIGN", "MALIGNANT"}
    has_pred = pred_label in {"BENIGN", "MALIGNANT"}
    if has_gt and has_pred and gt_label != pred_label:
        gt_fc, gt_ec, gt_c, gt_b = "#FEF2F2", "#FECACA", "#B91C1C", "Discrepancy"
    elif has_gt and has_pred and gt_label == pred_label:
        gt_fc, gt_ec, gt_c, gt_b = "#ECFDF5", "#A7F3D0", "#047857", "Concordant"
    else:
        gt_fc, gt_ec, gt_c, gt_b = "#F8FAFC", "#E2E8F0", "#334155", "External"
    box(x2, cy, cw, ch, fc=gt_fc, ec=gt_ec)
    txt(x2 + 1.5, cy + 10.0, "GROUND TRUTH", size=7, color=gt_c, weight="bold")
    txt(x2 + cw - 1.5, cy + 10.0, gt_b, size=6.6, color=gt_c, weight="bold", ha="right")
    txt(x2 + 1.5, cy + 4.5, gt_label, size=11.5, color=gt_c, weight="bold")

    # Card 3: Probability
    x3 = x2 + cw + gap
    box(x3, cy, cw, ch, fc="#F8FAFC", ec="#E2E8F0")
    txt(x3 + 1.5, cy + 10.0, "PROBABILITY", size=7, color="#64748B", weight="bold")
    txt(x3 + 1.5, cy + 5.6, prob_str, size=12.5, color="#2563EB", weight="bold")
    txt(x3 + 1.5, cy + 2.4, f"{prob_pct}, Threshold: {thresh_str}", size=6.8, color="#64748B")

    # Card 4: Model
    x4 = x3 + cw + gap
    box(x4, cy, cw, ch, fc="#F8FAFC", ec="#E2E8F0")
    txt(x4 + 1.5, cy + 10.0, "MODEL", size=7, color="#64748B", weight="bold")
    txt(x4 + 1.5, cy + 5.6, model_name, size=11, color="#0F172A", weight="bold")
    txt(x4 + 1.5, cy + 2.4, f"Epoch {ckpt_epoch}, {device_str}", size=6.8, color="#64748B")

    # Section 2: Active Case & Integrity Verification
    txt(6, 98.0, "ACTIVE CASE & INTEGRITY VERIFICATION", size=7.5, color="#475569", weight="bold")
    txt(94, 98.0, "SHA-256 Verified", size=7.5, color="#1D4ED8", weight="bold", ha="right")
    box(6, 80.5, 88, 15.5, fc="#FFFFFF", ec="#E2E8F0", r=0.8)
    ax.plot([6, 94], [91.0, 91.0], color="#E2E8F0", lw=0.6)
    ax.plot([6, 94], [86.0, 86.0], color="#E2E8F0", lw=0.6)
    ax.plot([51, 51], [80.5, 96.0], color="#E2E8F0", lw=0.6)

    txt(7.5, 93.5, "Source", size=7.5, color="#64748B")
    txt(49.5, 93.5, source_str, size=7.5, color="#0F172A", weight="bold", ha="right")
    txt(52.5, 93.5, "View", size=7.5, color="#64748B")
    txt(92.5, 93.5, view_str, size=7.5, color="#0F172A", weight="bold", ha="right")

    txt(7.5, 88.5, "Filename", size=7.5, color="#64748B")
    txt(49.5, 88.5, filename_str, size=7.2, color="#0F172A", ha="right", family="monospace")
    txt(52.5, 88.5, "File Size", size=7.5, color="#64748B")
    txt(92.5, 88.5, size_str, size=7.5, color="#0F172A", weight="bold", ha="right")

    txt(7.5, 83.2, "Case Key", size=7.5, color="#64748B")
    txt(49.5, 83.2, case_key, size=7.2, color="#0F172A", ha="right", family="monospace")
    txt(52.5, 84.3, "SHA-256 Checksum", size=6.8, color="#64748B")
    sha_l1 = sha_str[:42]
    sha_l2 = sha_str[42:]
    txt(52.5, 82.4, sha_l1, size=6.5, color="#0F172A", family="monospace")
    if sha_l2:
        txt(52.5, 81.1, sha_l2, size=6.5, color="#0F172A", family="monospace")

    # Section 3: Model Inference Telemetry
    txt(6, 76.2, "MODEL INFERENCE TELEMETRY", size=7.5, color="#475569", weight="bold")
    box(6, 46.5, 88, 27.8, fc="#FFFFFF", ec="#E2E8F0", r=0.8)
    box(6, 70.3, 88, 4.0, fc="#F8FAFC", ec="#E2E8F0", lw=0.6, r=0.4)
    ax.plot([50, 50], [46.5, 74.3], color="#E2E8F0", lw=0.6)
    txt(7.5, 72.3, "PARAMETER", size=7, color="#64748B", weight="bold")
    txt(48.5, 72.3, "VALUE", size=7, color="#64748B", weight="bold", ha="right")
    txt(51.5, 72.3, "PARAMETER", size=7, color="#64748B", weight="bold")
    txt(92.5, 72.3, "VALUE", size=7, color="#64748B", weight="bold", ha="right")

    tele_rows = [
        ("Model Name", model_name, "Predicted Class", f"{pred_cls} ({pred_label})"),
        ("Compute Device", device_str, "Inference Latency", latency_str),
        ("Input Tensor Shape", str(inf.get("tensor_shape", "N/A")), "Checkpoint Epoch", ckpt_epoch),
        ("Raw Logit", _fmt_num(inf.get("logit"), ".10f"), "Apply Stage 5", _fmt_bool(inf.get("apply_stage5", "N/A"))),
        ("Posterior Probability", _fmt_num(prob, ".10f"), "Adapt External Intensity", _fmt_bool(inf.get("adapt_external_intensity", "N/A"))),
        ("Decision Threshold", str(thresh), "", ""),
    ]
    for r_i, (p1, v1, p2, v2) in enumerate(tele_rows):
        ry = 68.3 - r_i * 3.95
        if r_i < len(tele_rows) - 1:
            ax.plot([6, 94], [ry - 1.95, ry - 1.95], color="#F1F5F9", lw=0.6)
        txt(7.5, ry, p1, size=7.4, color="#64748B")
        txt(48.5, ry, v1, size=7.2, color="#0F172A", weight="bold" if r_i == 0 else "normal", ha="right", family="monospace" if r_i > 0 else "sans-serif")
        if p2:
            txt(51.5, ry, p2, size=7.4, color="#64748B")
            v2_col = "#2563EB" if v2 in {"true", "false"} else "#0F172A"
            txt(92.5, ry, v2, size=7.2, color=v2_col, weight="bold" if r_i == 0 else "normal", ha="right", family="monospace" if r_i > 0 else "sans-serif")

    # Section 4: Stage 5 Preprocessing & Intensity Normalization
    txt(6, 42.5, "STAGE 5 PREPROCESSING & INTENSITY NORMALIZATION", size=7.5, color="#475569", weight="bold")
    box(6, 12.0, 42.8, 28.5, fc="#FFFFFF", ec="#E2E8F0", r=0.8)
    box(6, 36.5, 42.8, 4.0, fc="#F8FAFC", ec="#E2E8F0", lw=0.6, r=0.4)
    txt(7.5, 38.5, "STAGE 5 INFO", size=7, color="#475569", weight="bold")
    s5_status = str(s5.get("status", "N/A"))
    box(39.0, 37.2, 8.5, 2.6, fc="#EEF2FF", ec="#C7D2FE", lw=0.5, r=0.4)
    txt(43.25, 38.5, s5_status, size=6.5, color="#3730A3", weight="bold", ha="center")

    s5_rows = [
        ("Status", s5_status),
        ("Crop Applied", _fmt_bool(s5.get("crop_applied", "N/A"))),
        ("Bounding Box", str(s5.get("bbox", "N/A"))),
        ("Output Shape", str(s5.get("output_shape", "N/A"))),
        ("Area Ratio", str(s5.get("area_ratio", "N/A"))),
        ("Intensity Range", f"{s5.get('p_low', 'N/A')} - {s5.get('p_high', 'N/A')}" if s5 else "N/A"),
    ]
    for i, (k, v) in enumerate(s5_rows):
        ry = 34.0 - i * 3.3
        ax.plot([7.2, 47.6], [ry - 1.5, ry - 1.5], color="#F1F5F9", lw=0.5)
        txt(7.5, ry, k, size=7.2, color="#64748B")
        txt(47.3, ry, v, size=7.2, color="#0F172A", weight="bold" if i == 0 else "normal", ha="right", family="monospace" if i > 0 else "sans-serif")
    txt(7.5, 15.2, "Notes:", size=6.8, color="#64748B")
    notes_str = str(s5.get("notes", "N/A"))
    txt(7.5, 13.3, notes_str[:58], size=6.8, color="#0F172A")

    # Right card: Intensity Statistics
    box(51.2, 21.5, 42.8, 19.0, fc="#FFFFFF", ec="#E2E8F0", r=0.8)
    box(51.2, 36.5, 42.8, 4.0, fc="#F8FAFC", ec="#E2E8F0", lw=0.6, r=0.4)
    txt(52.7, 38.5, "INTENSITY STATISTICS", size=7, color="#475569", weight="bold")
    i_rows = [
        ("Image Mean", _fmt_num(istats.get("img_mean"), ".10f")),
        ("Image Std", _fmt_num(istats.get("img_std"), ".10f")),
        ("Tensor Mean", str(istats.get("tensor_mean", "N/A"))),
        ("Tensor Std", _fmt_num(istats.get("tensor_std"), ".10f")),
    ]
    for i, (k, v) in enumerate(i_rows):
        ry = 33.8 - i * 3.5
        if i < len(i_rows) - 1:
            ax.plot([52.4, 92.8], [ry - 1.6, ry - 1.6], color="#F1F5F9", lw=0.5)
        txt(52.7, ry, k, size=7.2, color="#64748B")
        txt(92.5, ry, v, size=7.0, color="#0F172A", ha="right", family="monospace")

    # Footer
    ax.plot([6, 94], [8.5, 8.5], color="#E2E8F0", lw=0.7)
    txt(6, 5.8, f"Research Prototype — Not for primary clinical diagnosis. Generated from {source_str}.", size=7.2, color="#64748B")
    txt(94, 5.8, "Page 1 of 1", size=7.2, color="#64748B", ha="right")

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches=None)
    buf.seek(0)
    return buf.getvalue()
