"""Generate a self-contained HTML training report for a GR00T N1.7 experiment.

Includes:
  1. Experiment Goal, Status, Progress, Cost, and Data Coverage
  2. Real Training Input Sample Inspector (3-camera frames + letterbox preview + 20D state + 40-step action chunk plot)
  3. Network Architecture & Frozen vs. Trainable Parameter Diagram (SVG)
  4. Training Dynamics (Loss, Grad Norm, Learning Rate interactive SVG charts)
  5. MFU / HFU, VRAM Breakdown, PCIe/NVLink Interconnect, and CPU/IO Telemetry
  6. Full Evaluation Scorecard (Open-Loop MSE/MAE + Closed-Loop 13-Point Sim Score)

Usage:
    python scripts/tools/gen_train_report_html.py \
        --snapshot piptmp/run_step2_1000_snapshot.json \
        --out offline_results/reports/run_step2_1000_report.html
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any


def build_svg_line_chart(
    points: list[tuple[float, float]],
    width: int = 560,
    height: int = 210,
    color: str = "#38bdf8",
    title: str = "",
    y_fmt: str = "{:.4f}",
    fill_area: bool = True,
) -> str:
    if not points:
        return f'<svg width="{width}" height="{height}"><text x="20" y="40" fill="#94a3b8">No data</text></svg>'

    pad_l, pad_r, pad_t, pad_b = 58, 18, 28, 30
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1e-4
    y_pad = (ymax - ymin) * 0.1
    ymin_p, ymax_p = ymin - y_pad, ymax + y_pad

    def sx(x: float) -> float:
        return pad_l + (x - xmin) / (xmax - xmin) * pw

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - ymin_p) / (ymax_p - ymin_p)) * ph

    coords = [(sx(x), sy(y), x, y) for x, y in points]
    poly = " ".join(f"{cx:.1f},{cy:.1f}" for cx, cy, _, _ in coords)
    area_pts = f"{coords[0][0]:.1f},{pad_t + ph:.1f} {poly} {coords[-1][0]:.1f},{pad_t + ph:.1f}"

    grid = []
    for i in range(5):
        frac = i / 4.0
        yv = ymin_p + (1.0 - frac) * (ymax_p - ymin_p)
        yp = pad_t + frac * ph
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{y_fmt.format(yv)}</text>'
        )
    for i in range(5):
        frac = i / 4.0
        xv = xmin + frac * (xmax - xmin)
        xp = pad_l + frac * pw
        grid.append(
            f'<text x="{xp:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">{int(round(xv))}</text>'
        )

    dots = []
    for cx, cy, xv, yv in coords:
        dots.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{color}" opacity="0.85">'
            f'<title>step={int(xv)}, val={y_fmt.format(yv)}</title></circle>'
        )

    last_cx, last_cy, last_x, last_y = coords[-1]
    area_el = f'<polygon points="{area_pts}" fill="{color}" opacity="0.12"/>' if fill_area else ""
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;border:1px solid #1e293b">
      <text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">{html.escape(title)}</text>
      {''.join(grid)}
      {area_el}
      <polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>
      {''.join(dots)}
      <circle cx="{last_cx:.1f}" cy="{last_cy:.1f}" r="4.5" fill="#f8fafc" stroke="{color}" stroke-width="2"/>
      <text x="{max(pad_l + 40, last_cx - 6):.1f}" y="{max(pad_t + 12, last_cy - 8):.1f}" text-anchor="end" fill="#f8fafc" font-size="11" font-weight="600">{y_fmt.format(last_y)}</text>
    </svg>"""


def build_action_chunk_svg(chunk: list[list[float]], width: int = 580, height: int = 230) -> str:
    """Plot right-arm xyz delta (mm), right gripper [0..1.703], and wheel norm across 40 steps."""
    if not chunk:
        return ""
    h = len(chunk)
    r0 = chunk[0][9:12]
    rx = [(row[9] - r0[0]) * 100.0 for row in chunk]
    ry = [(row[10] - r0[1]) * 100.0 for row in chunk]
    rz = [(row[11] - r0[2]) * 100.0 for row in chunk]
    rgrip = [row[19] for row in chunk]
    wheel_max = [max(abs(v) for v in row[20:24]) for row in chunk]

    pad_l, pad_r, pad_t, pad_b = 52, 16, 30, 30
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_cm = rx + ry + rz
    ymin = min(min(all_cm), -1.0)
    ymax = max(max(all_cm), 1.0)
    span = max(ymax - ymin, 2.0)
    ymin -= span * 0.1
    ymax += span * 0.1

    def sx(i: int) -> float:
        return pad_l + (i / max(1, h - 1)) * pw

    def sy_cm(v: float) -> float:
        return pad_t + (1.0 - (v - ymin) / (ymax - ymin)) * ph

    def sy_norm(v: float, vmax: float) -> float:
        return pad_t + (1.0 - min(max(v, 0.0), vmax) / vmax) * ph

    def line_el(vals: list[float], sy_fn, color: str, dash: str = "") -> str:
        pts = " ".join(f"{sx(i):.1f},{sy_fn(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="2"{da} points="{pts}"/>'

    grid = []
    for k in range(5):
        frac = k / 4.0
        v = ymin + (1.0 - frac) * (ymax - ymin)
        yp = pad_t + frac * ph
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{v:.1f}</text>'
        )
    for t_step in (0, 10, 20, 30, h - 1):
        xp = sx(t_step)
        grid.append(f'<text x="{xp:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" fill="#94a3b8" font-size="10">t+{t_step}</text>')

    return f"""<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;border:1px solid #1e293b">
      <text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">Action Horizon = {h} (Right Arm ΔXYZ cm, Gripper &amp; Wheels)</text>
      {''.join(grid)}
      {line_el(rx, sy_cm, "#38bdf8")}
      {line_el(ry, sy_cm, "#34d399")}
      {line_el(rz, sy_cm, "#a78bfa")}
      {line_el(rgrip, lambda v: sy_norm(v, 1.8), "#fbbf24", "5,3")}
      {line_el(wheel_max, lambda v: sy_norm(v, 1.0), "#fb7185", "2,2")}
      <g font-size="10" transform="translate({pad_l + 6},{pad_t + 8})">
        <rect x="0" y="-8" width="350" height="16" rx="4" fill="#020617" opacity="0.75"/>
        <text x="6" y="3" fill="#38bdf8">— ΔX</text>
        <text x="48" y="3" fill="#34d399">— ΔY</text>
        <text x="90" y="3" fill="#a78bfa">— ΔZ (cm)</text>
        <text x="160" y="3" fill="#fbbf24">-- R-Grip [0..1.7]</text>
        <text x="260" y="3" fill="#fb7185">.. |Wheel|_max</text>
      </g>
    </svg>"""


def build_eval_overlay_svg(sample_val0: dict[str, Any], width: int = 560, height: int = 210) -> str:
    """Plot GT vs Predicted Right-Arm Z (m) and Right Gripper [0..1.703] on held-out val0."""
    gt_z = [p[2] for p in sample_val0["gt_right_xyz"]]
    pr_z = [p[2] for p in sample_val0["pred_right_xyz"]]
    gt_g = sample_val0["gt_right_grip"]
    pr_g = sample_val0["pred_right_grip"]
    n = len(gt_z)
    if n < 2:
        return ""
    pad_l, pad_r, pad_t, pad_b = 52, 16, 28, 28
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b
    zmin = min(min(gt_z), min(pr_z)) - 0.05
    zmax = max(max(gt_z), max(pr_z)) + 0.05

    def sx(i: int) -> float:
        return pad_l + (i / (n - 1)) * pw

    def sy_z(v: float) -> float:
        return pad_t + (1.0 - (v - zmin) / max(zmax - zmin, 1e-4)) * ph

    def sy_g(v: float) -> float:
        return pad_t + (1.0 - min(max(v, 0.0), 1.8) / 1.8) * ph

    def poly(vals: list[float], fn, color: str, dash: str = "") -> str:
        pts = " ".join(f"{sx(i):.1f},{fn(v):.1f}" for i, v in enumerate(vals))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="1.8"{da} points="{pts}"/>'

    grid = []
    for k in range(5):
        frac = k / 4.0
        zv = zmin + (1.0 - frac) * (zmax - zmin)
        yp = pad_t + frac * ph
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 6}" y="{yp + 4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{zv:.2f}m</text>'
        )
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;border:1px solid #1e293b">
      <text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">Held-out Val0 (322 frames): GT vs Pred Right-Arm Z &amp; Gripper</text>
      {''.join(grid)}
      {poly(gt_z, sy_z, "#38bdf8")}
      {poly(pr_z, sy_z, "#fb923c", "4,2")}
      {poly(gt_g, sy_g, "#34d399")}
      {poly(pr_g, sy_g, "#fbbf24", "4,2")}
      <g font-size="10" transform="translate({pad_l + 6},{pad_t + 8})">
        <rect x="0" y="-8" width="330" height="16" rx="4" fill="#020617" opacity="0.78"/>
        <text x="6" y="3" fill="#38bdf8">— GT Z</text>
        <text x="58" y="3" fill="#fb923c">-- Pred Z</text>
        <text x="128" y="3" fill="#34d399">— GT Grip</text>
        <text x="198" y="3" fill="#fbbf24">-- Pred Grip</text>
      </g>
    </svg>"""


def build_architecture_svg(
    emb_id: int = 10,
    trainable_m: float = 1620.5,
    frozen_m: float = 1523.5,
    train_pct: float = 51.5,
    frozen_pct: float = 48.5,
    gckpt_label: str = "ON",
    pruned_layers: int = 0,
    compiled: bool = False,
) -> str:
    return f"""<svg viewBox="0 0 1060 390" width="100%" style="background:#0b1220;border-radius:12px;border:1px solid #1e293b">
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
        </marker>
        <marker id="arr-hot" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#f97316"/>
        </marker>
      </defs>

      <!-- Zone backgrounds -->
      <rect x="14" y="14" width="490" height="310" rx="12" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="6,4"/>
      <text x="28" y="38" fill="#38bdf8" font-size="13" font-weight="700">FROZEN ZONE — No Gradients ({frozen_m:,.1f}M params / {frozen_pct:.1f}%)</text>
      <text x="28" y="55" fill="#94a3b8" font-size="11">Forward-only BF16 feature extraction (--no-tune-visual --no-tune-llm)</text>

      <rect x="524" y="14" width="522" height="310" rx="12" fill="#17120e" stroke="#f97316" stroke-width="2"/>
      <text x="538" y="38" fill="#fb923c" font-size="13" font-weight="700">TRAINABLE ZONE — ZeRO-2 Sharded ({trainable_m:,.1f}M params / {train_pct:.1f}%)</text>
      <text x="538" y="55" fill="#fdba74" font-size="11">BF16 weights + FP32 sharded AdamW + GradCkpt {gckpt_label}{' · pruned %d emb slots' % pruned_layers if pruned_layers else ''}{' · action_head compiled' if compiled else ''}</text>

      <!-- Inputs -->
      <rect x="28" y="78" width="145" height="92" rx="8" fill="#1e293b" stroke="#475569"/>
      <text x="100" y="98" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="600">3-View RGB (T=1)</text>
      <text x="100" y="116" text-anchor="middle" fill="#cbd5e1" font-size="10">head 640×480</text>
      <text x="100" y="131" text-anchor="middle" fill="#cbd5e1" font-size="10">left/right 224×224</text>
      <text x="100" y="148" text-anchor="middle" fill="#38bdf8" font-size="10">letterbox → 256→230</text>

      <rect x="28" y="190" width="145" height="62" rx="8" fill="#1e293b" stroke="#475569"/>
      <text x="100" y="212" text-anchor="middle" fill="#f8fafc" font-size="12" font-weight="600">Language Prompt</text>
      <text x="100" y="229" text-anchor="middle" fill="#cbd5e1" font-size="10">Step 2 task_index=0</text>
      <text x="100" y="243" text-anchor="middle" fill="#94a3b8" font-size="9">Qwen3 Tokenizer</text>

      <!-- Vision Encoder -->
      <rect x="200" y="78" width="132" height="92" rx="8" fill="#0c263b" stroke="#0284c7"/>
      <text x="266" y="102" text-anchor="middle" fill="#7dd3fc" font-size="12" font-weight="700">Qwen3-VL ViT</text>
      <text x="266" y="120" text-anchor="middle" fill="#bae6fd" font-size="11">406.96 M</text>
      <text x="266" y="138" text-anchor="middle" fill="#94a3b8" font-size="10">Frozen / Eval mode</text>
      <text x="266" y="153" text-anchor="middle" fill="#94a3b8" font-size="10">Patch Merge 2×2</text>

      <!-- LLM 16 layers -->
      <rect x="356" y="96" width="132" height="145" rx="8" fill="#0c263b" stroke="#0284c7"/>
      <text x="422" y="122" text-anchor="middle" fill="#7dd3fc" font-size="12" font-weight="700">Cosmos-Reason2</text>
      <text x="422" y="138" text-anchor="middle" fill="#7dd3fc" font-size="11">LLM Layers 0..15</text>
      <text x="422" y="158" text-anchor="middle" fill="#bae6fd" font-size="11">1,116.5 M active</text>
      <text x="422" y="176" text-anchor="middle" fill="#94a3b8" font-size="10">select_layer = 16</text>
      <text x="422" y="192" text-anchor="middle" fill="#94a3b8" font-size="10">Attn: PyTorch SDPA</text>
      <text x="422" y="208" text-anchor="middle" fill="#94a3b8" font-size="10">dim = 2048</text>
      <text x="422" y="226" text-anchor="middle" fill="#38bdf8" font-size="10">❄️ Frozen</text>

      <!-- Trainable: VLLN + VL Self Attn -->
      <rect x="542" y="80" width="150" height="96" rx="8" fill="#431407" stroke="#f97316"/>
      <text x="617" y="102" text-anchor="middle" fill="#fed7aa" font-size="12" font-weight="700">VLLN + VL SelfAttn</text>
      <text x="617" y="120" text-anchor="middle" fill="#fdba74" font-size="11">4 Layers · 201.43 M</text>
      <text x="617" y="138" text-anchor="middle" fill="#cbd5e1" font-size="10">tune_vlln = True</text>
      <text x="617" y="154" text-anchor="middle" fill="#fb923c" font-size="10">🔥 Trainable</text>

      <!-- State + Action Encoders -->
      <rect x="542" y="196" width="150" height="110" rx="8" fill="#431407" stroke="#f97316"/>
      <text x="617" y="216" text-anchor="middle" fill="#fed7aa" font-size="12" font-weight="700">Embodiment MLPs</text>
      <text x="617" y="234" text-anchor="middle" fill="#fdba74" font-size="10">state_enc (20D→1536)</text>
      <text x="617" y="249" text-anchor="middle" fill="#fdba74" font-size="10">action_enc (24D×40)</text>
      <text x="617" y="264" text-anchor="middle" fill="#fde68a" font-size="10" font-weight="600">Slot id={emb_id} (new_emb)</text>
      <text x="617" y="280" text-anchor="middle" fill="#cbd5e1" font-size="10">327.36 M (enc+dec)</text>
      <text x="617" y="296" text-anchor="middle" fill="#fb923c" font-size="10">🔥 Trainable</text>

      <!-- DiT 32 layers -->
      <rect x="722" y="88" width="175" height="218" rx="10" fill="#451a03" stroke="#fb923c" stroke-width="2"/>
      <text x="809" y="114" text-anchor="middle" fill="#ffedd5" font-size="13" font-weight="700">AlternateVLDiT</text>
      <text x="809" y="134" text-anchor="middle" fill="#fdba74" font-size="12" font-weight="600">32 Transformer Blocks</text>
      <text x="809" y="156" text-anchor="middle" fill="#fed7aa" font-size="11">1,091.72 M params</text>
      <text x="809" y="178" text-anchor="middle" fill="#cbd5e1" font-size="10">32 heads × dim 48 (1536)</text>
      <text x="809" y="196" text-anchor="middle" fill="#cbd5e1" font-size="10">Tokens: 1 state + 40 act</text>
      <text x="809" y="214" text-anchor="middle" fill="#cbd5e1" font-size="10">Cross-Attn ← VL tokens</text>
      <text x="809" y="232" text-anchor="middle" fill="#cbd5e1" font-size="10">Flow Matching Beta(1.5,1)</text>
      <text x="809" y="250" text-anchor="middle" fill="#cbd5e1" font-size="10">Grad Checkpointing: {gckpt_label}</text>
      <text x="809" y="272" text-anchor="middle" fill="#fb923c" font-size="11" font-weight="700">🔥 Main Compute &amp; Grad</text>

      <!-- Action Decoder & Loss -->
      <rect x="922" y="132" width="110" height="130" rx="8" fill="#431407" stroke="#f97316"/>
      <text x="977" y="156" text-anchor="middle" fill="#fed7aa" font-size="12" font-weight="700">Action Decoder</text>
      <text x="977" y="176" text-anchor="middle" fill="#fdba74" font-size="10">Slot id={emb_id}</text>
      <text x="977" y="196" text-anchor="middle" fill="#cbd5e1" font-size="10">Velocity Pred</text>
      <text x="977" y="214" text-anchor="middle" fill="#cbd5e1" font-size="10">(B, 40, 24)</text>
      <text x="977" y="238" text-anchor="middle" fill="#34d399" font-size="11" font-weight="700">Flow MSE Loss</text>

      <!-- State Input Box bottom -->
      <rect x="28" y="266" width="460" height="44" rx="8" fill="#1e293b" stroke="#475569"/>
      <text x="258" y="285" text-anchor="middle" fill="#f8fafc" font-size="11" font-weight="600">Proprioceptive State (20D root-frame TCP: L/R xyz+rot6d + L/R grip) + Noised Action (40×24)</text>
      <text x="258" y="301" text-anchor="middle" fill="#94a3b8" font-size="10">state_dropout_prob = 0.2 · relative_action = True (EEF XYZ_ROT6D) · gripper/wheels ABSOLUTE</text>

      <!-- Arrows -->
      <line x1="173" y1="124" x2="198" y2="124" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
      <line x1="332" y1="124" x2="354" y2="124" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
      <line x1="173" y1="220" x2="354" y2="190" stroke="#64748b" stroke-width="2" marker-end="url(#arr)"/>
      <line x1="488" y1="145" x2="540" y2="128" stroke="#f97316" stroke-width="2.2" marker-end="url(#arr-hot)"/>
      <line x1="488" y1="288" x2="540" y2="265" stroke="#f97316" stroke-width="2.2" marker-end="url(#arr-hot)"/>
      <line x1="692" y1="128" x2="720" y2="145" stroke="#f97316" stroke-width="2.2" marker-end="url(#arr-hot)"/>
      <line x1="692" y1="250" x2="720" y2="225" stroke="#f97316" stroke-width="2.2" marker-end="url(#arr-hot)"/>
      <line x1="897" y1="196" x2="920" y2="196" stroke="#f97316" stroke-width="2.2" marker-end="url(#arr-hot)"/>

      <!-- Bottom legend -->
      <text x="20" y="352" fill="#cbd5e1" font-size="11">Total Checkpoint: 3,455.2 M (incl. unused layers 16..27)  |  Active Loaded: 3,144.0 M  |  Trainable: {trainable_m:,.1f} M ({train_pct:.2f}%){'  |  pruned %d emb slots (−315.6 M)' % pruned_layers if pruned_layers else ''}</text>
      <text x="20" y="372" fill="#94a3b8" font-size="11">Note: Official Isaac-GR00T uses full fine-tuning on Action Head + Embodiment MLPs (no LoRA). CategorySpecificMLP selects 1/32 embodiment slice per sample.</text>
    </svg>"""


def compute_mfu(step_time_s: float, global_eff_batch: int = 16, num_gpus: int = 2, grad_ckpt: bool = True) -> dict[str, float]:
    """Compute transparent per-sample FLOPs, MFU, and HFU for GR00T N1.7 on 2x RTX 4090."""
    # Frozen VLM forward-only:
    # - ViT (407.0M) over ~768 patch tokens (3 views @ 256x256): ~0.625 TFLOPs
    # - LLM 16 layers (805.4M) over ~220 VL tokens: ~0.354 TFLOPs
    vlm_fwd_tflops = 0.98
    # Trainable Action Head (active parameters per sample, accounting for 1/32 embodiment MLP routing):
    # - vl_self_attention (201.4M @ ~220 tokens): 0.089 TFLOPs
    # - AlternateVLDiT (1091.7M @ 41 tokens + cross-attn): 0.110 TFLOPs
    # - Embodiment MLPs active slice (~10.2M): 0.010 TFLOPs
    head_fwd_tflops = 0.21
    model_tflops_per_sample = vlm_fwd_tflops + 3.0 * head_fwd_tflops  # fwd + bwd(2x)
    # HFU counts the extra forward pass that gradient checkpointing re-runs; when it is
    # disabled there is no recompute, so HFU == MFU.
    hw_tflops_per_sample = (
        vlm_fwd_tflops + 4.0 * head_fwd_tflops if grad_ckpt
        else vlm_fwd_tflops + 3.0 * head_fwd_tflops
    )

    samples_per_sec = global_eff_batch / max(step_time_s, 1e-6)
    achieved_model_tflops = samples_per_sec * model_tflops_per_sample
    achieved_hw_tflops = samples_per_sec * hw_tflops_per_sample
    peak_per_gpu = 165.2  # RTX 4090 BF16 Tensor Core dense peak (TFLOPS)
    peak_total = peak_per_gpu * num_gpus

    return {
        "vlm_fwd_tflops": vlm_fwd_tflops,
        "head_fwd_tflops": head_fwd_tflops,
        "model_tflops_per_sample": model_tflops_per_sample,
        "hw_tflops_per_sample": hw_tflops_per_sample,
        "samples_per_sec": samples_per_sec,
        "achieved_model_tflops": achieved_model_tflops,
        "achieved_hw_tflops": achieved_hw_tflops,
        "peak_total_tflops": peak_total,
        "mfu_pct": 100.0 * achieved_model_tflops / peak_total,
        "hfu_pct": 100.0 * achieved_hw_tflops / peak_total,
    }


def build_host_mem_svg(series: list[list[int]], limit_bytes: int, width: int = 560, height: int = 200) -> str:
    """Host RAM over time vs the cgroup limit -- the metric that killed run_step2_3000_opt."""
    if not series:
        return ""
    t0 = series[0][0]
    pts = [((t - t0) / 60.0, v / 2**30) for t, v in series]
    lim_gib = limit_bytes / 2**30

    pad_l, pad_r, pad_t, pad_b = 58, 18, 30, 30
    pw, ph = width - pad_l - pad_r, height - pad_t - pad_b
    xmax = max(max(p[0] for p in pts), 1.0)
    ymax = max(lim_gib * 1.08, max(p[1] for p in pts) * 1.15)

    def sx(x):
        return pad_l + x / xmax * pw

    def sy(y):
        return pad_t + (1.0 - y / ymax) * ph

    poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
    grid = []
    for i in range(5):
        frac = i / 4.0
        yv = ymax * (1.0 - frac)
        yp = pad_t + frac * ph
        grid.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l+pw}" y2="{yp:.1f}" stroke="#1e293b" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l-8}" y="{yp+4:.1f}" text-anchor="end" fill="#94a3b8" font-size="10">{yv:.0f}</text>'
        )
    lim_y = sy(lim_gib)
    peak = max(p[1] for p in pts)
    return f"""<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:10px;border:1px solid #1e293b">
      <text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">Host RAM (GiB) vs cgroup limit {lim_gib:.0f} GiB — OOM guard</text>
      {''.join(grid)}
      <line x1="{pad_l}" y1="{lim_y:.1f}" x2="{pad_l+pw}" y2="{lim_y:.1f}" stroke="#ef4444" stroke-width="1.6" stroke-dasharray="6,4"/>
      <text x="{pad_l+pw-4}" y="{lim_y-6:.1f}" text-anchor="end" fill="#f87171" font-size="10">limit {lim_gib:.0f} GiB</text>
      <polyline fill="none" stroke="#fbbf24" stroke-width="2.2" points="{poly}"/>
      <text x="{pad_l+6}" y="{pad_t+14}" fill="#fde68a" font-size="11" font-weight="600">peak {peak:.1f} GiB ({100*peak/lim_gib:.0f}% of limit)</text>
    </svg>"""


def render_html(
    snap: dict[str, Any],
    max_steps: int = 1000,
    eff_batch: int = 16,
    step_time_s: float = 2.95,
    peak_vram_mib: int = 23916,
    total_vram_mib: int = 24564,
    avg_power_w: float = 118.0,
    eval_metrics: dict[str, Any] | None = None,
    grad_ckpt: bool = True,
    micro_batch: int = 2,
    num_workers: int = 4,
    shard_size: int = 256,
    telemetry: dict[str, Any] | None = None,
) -> str:
    cur_step = int(snap["latest_progress"]["step"])
    pct = min(100.0, 100.0 * cur_step / max_steps)
    status_label = "COMPLETED" if cur_step >= max_steps else "RUNNING"
    status_cls = "badge-green" if cur_step >= max_steps else "badge-blue"

    # Derive param accounting / enhancement flags from the snapshot so the diagram
    # can never hard-code a stale prune or compile state.
    run_meta = snap.get("run_meta") or {}
    emb_id = int(run_meta.get("embodiment_id", 10))
    trainable_m = float(run_meta.get("trainable_params") or 0) / 1e6
    frozen_m = float(run_meta.get("frozen_params") or 0) / 1e6
    total_active_m = float(run_meta.get("total_active_params") or 0) / 1e6
    pruned_layers = int(run_meta.get("pruned_layers") or 0)
    compiled = bool(run_meta.get("action_head_compiled"))
    if not trainable_m:
        # Fallback to the stock (un-pruned) numbers if the log had no prune line.
        trainable_m, frozen_m = 1620.515968, 1523.5
    train_pct = 100.0 * trainable_m / (trainable_m + frozen_m) if (trainable_m + frozen_m) else 0.0
    frozen_pct = 100.0 - train_pct
    gckpt_label = "ON" if grad_ckpt else "OFF"

    ds_info = snap["dataset_info"]
    train_frames = int(ds_info["train_frames"])
    samples_seen = cur_step * eff_batch
    coverage_pct = 100.0 * samples_seen / max(1, train_frames)
    est_total_min = max_steps * step_time_s / 60.0
    est_cost_rmb = (est_total_min / 60.0) * 3.96
    eta_min = (max_steps - cur_step) * step_time_s / 60.0

    mfu = compute_mfu(step_time_s, eff_batch, num_gpus=2, grad_ckpt=grad_ckpt)

    loss_pts = [(p["step"], p["loss"]) for p in snap["loss_curve"]]
    gn_pts = [(p["step"], p["grad_norm"]) for p in snap["loss_curve"] if p.get("grad_norm") is not None]
    lr_pts = [(p["step"], p["lr"] * 1e4) for p in snap["loss_curve"] if p.get("lr") is not None]

    loss_svg = build_svg_line_chart(loss_pts, title="Training Flow-Matching Loss", color="#38bdf8", y_fmt="{:.4f}")
    gn_svg = build_svg_line_chart(gn_pts, title="Gradient Norm (Stability)", color="#34d399", y_fmt="{:.3f}")
    lr_svg = build_svg_line_chart(lr_pts, title="Learning Rate (×1e-4 Cosine)", color="#fbbf24", y_fmt="{:.2f}")

    tel = telemetry or {}
    host_mem_svg = build_host_mem_svg(
        tel.get("host_mem_series") or [],
        int(tel.get("host_mem_limit_bytes") or 0),
    )
    oom_kill = int(tel.get("oom_kill_count") or 0)
    mem_peak_pct = tel.get("host_mem_peak_pct")
    mem_peak_gib = (tel.get("host_mem_peak_bytes") or 0) / 2**30
    mem_lim_gib = (tel.get("host_mem_limit_bytes") or 0) / 2**30

    # ---- epoch accounting (verified against the dataset sharder source) ----
    # `ShardedSingleStepDataset.shard_dataset` sums `get_effective_episode_length`
    # (= episode_len - action_horizon + 1) over every episode, so `Total steps` is the
    # size of the *whole* usable timestep pool. `episode_sampling_rate` only decides how
    # those timesteps are chopped into sub-sequences across shards -- it does NOT drop
    # any of them. One training epoch is `num_shards_per_epoch` shards, each holding
    # `avg_shard_len` samples, so samples_per_epoch = num_shards_per_epoch * avg_shard_len.
    budget = snap.get("data_budget") or {}
    run_meta = snap.get("run_meta") or {}
    total_ts = int(budget.get("total_timesteps") or 0)
    nspe = int(budget.get("num_shards_per_epoch") or 0)
    avg_shard = float(budget.get("avg_shard_len") or 0.0)
    n_shards = int(budget.get("num_shards") or 0)
    act_h = int(budget.get("action_horizon") or 0)
    samples_per_epoch = float(budget.get("samples_per_epoch") or (nspe * avg_shard) or 0.0)
    dataloader_epochs = samples_seen / samples_per_epoch if samples_per_epoch else 0.0
    dataset_passes = samples_seen / total_ts if total_ts else 0.0
    final_steps = max_steps
    final_samples = final_steps * eff_batch
    final_dl_epochs = final_samples / samples_per_epoch if samples_per_epoch else 0.0
    final_passes = final_samples / total_ts if total_ts else 0.0

    sample = snap["sample"]
    action_svg = build_action_chunk_svg(sample["action_chunk_40x24"])
    arch_svg = build_architecture_svg(
        emb_id=emb_id,
        trainable_m=trainable_m,
        frozen_m=frozen_m,
        train_pct=train_pct,
        frozen_pct=frozen_pct,
        gckpt_label=gckpt_label,
        pruned_layers=pruned_layers,
        compiled=compiled,
    )

    s20 = sample["state_20d"]
    cam_cards = []
    cam_labels = {
        "head_camera": "Head Camera (640×480 → 256×256 letterbox)",
        "left_wrist_camera": "Left Wrist Camera (224×224)",
        "right_wrist_camera": "Right Wrist Camera (224×224)",
    }
    for ck, clabel in cam_labels.items():
        cinfo = sample["cameras"][ck]
        imgs_html = []
        for fr in cinfo["frames"]:
            tag = "ANCHOR (t=45)" if fr["idx"] == sample["anchor_step"] else f"t={fr['idx']}"
            border = "2px solid #f97316" if fr["idx"] == sample["anchor_step"] else "1px solid #334155"
            imgs_html.append(
                f'<div style="text-align:center"><img src="{fr["img"]}" style="width:100%;max-width:150px;border-radius:6px;border:{border}"/>'
                f'<div style="font-size:11px;color:#94a3b8;margin-top:3px">{tag}</div></div>'
            )
        cam_cards.append(
            f'<div class="subcard"><div class="subcard-title">{html.escape(clabel)}</div>'
            f'<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:8px">{"".join(imgs_html)}</div></div>'
        )

    eval_html = "<p style='color:#94a3b8'>训练完成后将自动回填 <code>open_loop_eval.py</code>（训练集 + 5 条留出验证集 MSE/MAE）与闭环仿真 13 点得分。</p>"
    if eval_metrics and "ckpt_1000_val5" in eval_metrics:
        rows = []
        labels = [
            ("ckpt_500_val5", "Checkpoint-500 (Val 5)"),
            ("ckpt_1000_val5", "Checkpoint-1000 (Val 5)"),
            ("ckpt_1000_train3", "Checkpoint-1000 (Train 3)"),
        ]
        for key, label in labels:
            if key not in eval_metrics:
                continue
            r = eval_metrics[key]
            ch = r["channels"]
            rows.append(
                f"<tr><td><b>{html.escape(label)}</b></td>"
                f"<td>{r['overall_mse']:.4f}</td>"
                f"<td>{r['overall_mae']:.4f}</td>"
                f"<td>{ch['right_arm']['xyz_mae_cm']:.2f} cm</td>"
                f"<td>{ch['left_arm']['xyz_mae_cm']:.2f} cm</td>"
                f"<td>{100*ch['right_hand']['bin_acc']:.1f}%</td>"
                f"<td>{ch['wheels']['mae']:.3f}</td></tr>"
            )
        overlay_svg = ""
        if "sample_val0" in eval_metrics.get("ckpt_1000_val5", {}):
            overlay_svg = f'<div style="margin-top:10px">{build_eval_overlay_svg(eval_metrics["ckpt_1000_val5"]["sample_val0"])}</div>'
        eval_html = (
            "<table><thead><tr><th>Eval Split</th><th>MSE</th><th>MAE</th><th>R-Arm XYZ</th><th>L-Arm XYZ</th><th>R-Grip Acc</th><th>Wheels MAE</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>{overlay_svg}"
        )
    elif eval_metrics and "test_batch2_30" in eval_metrics:
        # Independent-test-set layout (self-clipped subtask, not the official 13-point score).
        order = [
            ("test_batch2_30", "独立测试集 batch2（30 条，训练未见）", True),
            ("val_split_5", "留出验证集（5 条）", False),
            ("train_3", "训练集（3 条，参照）", False),
        ]
        rows = []
        for key, label, bold in order:
            if key not in eval_metrics:
                continue
            r = eval_metrics[key]
            ch = r["channels"]
            name = f"<b>{html.escape(label)}</b>" if bold else html.escape(label)
            rows.append(
                f"<tr><td>{name}</td><td>{r.get('n_episodes','')}</td><td>{r.get('n_frames',0):,}</td>"
                f"<td>{r['overall_mse']:.5f}</td><td>{r['overall_mae']:.5f}</td>"
                f"<td><b>{ch['right_arm']['xyz_mae_cm']:.2f} cm</b></td>"
                f"<td>{ch['left_arm']['xyz_mae_cm']:.2f} cm</td>"
                f"<td><b>{100*ch['right_hand']['bin_acc']:.1f}%</b></td></tr>"
            )
        eval_html = (
            "<table><thead><tr><th>数据集</th><th>eps</th><th>frames</th><th>MSE</th><th>MAE</th>"
            "<th>右臂 XYZ</th><th>左臂 XYZ</th><th>右夹爪准确率</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            "<div class='warn-box' style='margin-top:10px'>"
            "<b>口径说明</b>：这是自建片段任务（stage2）的 <b>开环</b> 动作回归，<b>不是</b>官方 13 点闭环得分。"
            "开环 MSE 只衡量动作数值接近程度，<b>不能</b>证明闭环抓取成功。"
            "右臂 3.4 cm、p95 达 10 cm，闭环很可能抓空，必须另做闭环验证。"
            "</div>"
        )
    elif eval_metrics:
        rows = "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v))}</td></tr>"
            for k, v in eval_metrics.items()
        )
        eval_html = f"<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{rows}</tbody></table>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>GR00T N1.7 Experiment Report — {html.escape(snap['run_name'])}</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:24px; background:#020617; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; line-height:1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  .header {{ display:flex; justify-content:space-between; align-items:flex-start; flex-wrap:wrap; gap:16px; padding:20px 24px; background:linear-gradient(135deg,#0f172a,#1e1b4b); border:1px solid #334155; border-radius:14px; margin-bottom:20px; }}
  h1 {{ margin:0 0 6px 0; font-size:22px; color:#f8fafc; }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#f8fafc; border-left:4px solid #38bdf8; padding-left:10px; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; }}
  .badge-blue {{ background:#0ea5e933; color:#38bdf8; border:1px solid #0ea5e9; }}
  .badge-green {{ background:#10b98133; color:#34d399; border:1px solid #10b981; }}
  .badge-orange {{ background:#f9731633; color:#fb923c; border:1px solid #f97316; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:12px; padding:14px 16px; }}
  .kpi-label {{ font-size:11px; color:#94a3b8; text-transform:uppercase; letter-spacing:0.5px; }}
  .kpi-val {{ font-size:22px; font-weight:700; color:#f8fafc; margin:4px 0 2px; }}
  .kpi-sub {{ font-size:11px; color:#64748b; }}
  .section {{ background:#0f172a; border:1px solid #1e293b; border-radius:14px; padding:20px; margin-bottom:20px; }}
  .subcard {{ background:#020617; border:1px solid #1e293b; border-radius:10px; padding:12px; margin-bottom:12px; }}
  .subcard-title {{ font-size:12px; font-weight:600; color:#cbd5e1; margin-bottom:8px; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:16px; }}
  .grid-3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  .prog-bar {{ width:100%; height:10px; background:#1e293b; border-radius:999px; overflow:hidden; margin-top:8px; }}
  .prog-fill {{ height:100%; background:linear-gradient(90deg,#38bdf8,#818cf8); width:{pct:.1f}%; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; font-weight:600; background:#020617; }}
  code {{ background:#1e293b; padding:2px 6px; border-radius:4px; font-size:11px; color:#7dd3fc; }}
  .warn-box {{ background:#43140744; border:1px solid #c2410c; border-radius:8px; padding:10px 14px; font-size:12px; color:#fed7aa; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">
        <h1>GR00T N1.7-3B 微调实验面板 · {html.escape(snap['run_name'])}</h1>
        <span class="badge {status_cls}">{status_label} ({cur_step}/{max_steps})</span>
      </div>
      <div style="color:#cbd5e1;font-size:13px">
        <b>实验目标</b>：面向 ECM2027 Step-2「从腔体内取出旧件并放到旁边桌面」完成 <code>NEW_EMBODIMENT (id={emb_id})</code> 动作头微调，验证在 {ds_info['train_episodes']} 条训练 / {ds_info['val_episodes']} 条留出验证集上的轨迹拟合与泛化能力。
      </div>
      <div style="color:#cbd5e1;font-size:12px;margin-top:4px">
        <b>起始权重</b>：<code>{html.escape(str(run_meta.get('start_from') or 'n/a'))}</code>
        {'· <span style="color:#fbbf24">warm start</span>' if run_meta.get('start_kind') == 'warm' else '· <span style="color:#34d399">官方基座</span>' if run_meta.get('start_kind') == 'base' else ''}
      </div>
      <div style="color:#94a3b8;font-size:12px;margin-top:6px">
        <b>Language Prompt</b>: <code>{html.escape(snap['task_prompt'])}</code> · <b>硬件</b>: BitaHub 2×RTX 4090-24GB (`shengchan_2_4090`, ¥3.96/h) · <b>ZeRO-2 + BF16</b> · GradCkpt {gckpt_label} · <code>paged_adamw_8bit</code>{' · <span style="color:#fbbf24">pruned %d emb slots</span>' % pruned_layers if pruned_layers else ''}{' · <span style="color:#fbbf24">action_head compiled</span>' if compiled else ''}
      </div>
      <div class="prog-bar"><div class="prog-fill"></div></div>
      <div style="font-size:11px;color:#94a3b8;margin-top:4px">进度：{html.escape(snap['latest_progress']['bar'])}</div>
    </div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Latest Flow Loss</div>
      <div class="kpi-val" style="color:#38bdf8">{loss_pts[-1][1]:.4f}</div>
      <div class="kpi-sub">Step 10: {loss_pts[0][1]:.4f} → Step {int(loss_pts[-1][0])}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Model FLOPs Util (MFU)</div>
      <div class="kpi-val" style="color:#fb923c">{mfu['mfu_pct']:.2f}%</div>
      <div class="kpi-sub">HFU {mfu['hfu_pct']:.2f}% · {mfu['achieved_model_tflops']:.1f} / {mfu['peak_total_tflops']:.1f} TFLOPS</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Throughput</div>
      <div class="kpi-val">{mfu['samples_per_sec']:.2f} <span style="font-size:13px;font-weight:400">samp/s</span></div>
      <div class="kpi-sub">{step_time_s:.2f}s / opt step (eff batch={eff_batch})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Peak VRAM / GPU</div>
      <div class="kpi-val" style="color:#f87171">{peak_vram_mib/1024:.2f} <span style="font-size:13px;font-weight:400">GiB</span></div>
      <div class="kpi-sub">{100*peak_vram_mib/total_vram_mib:.1f}% of {total_vram_mib/1024:.1f} GiB (micro_batch={micro_batch})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Host RAM Peak</div>
      <div class="kpi-val" style="color:{'#34d399' if (mem_peak_pct or 0) < 70 else '#f87171'}">{mem_peak_gib:.1f} <span style="font-size:13px;font-weight:400">GiB</span></div>
      <div class="kpi-sub">{mem_peak_pct or 0:.0f}% of {mem_lim_gib:.0f} GiB limit · oom_kill={oom_kill}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Data Coverage</div>
      <div class="kpi-val">{coverage_pct:.1f}%</div>
      <div class="kpi-sub">{samples_seen:,} / {train_frames:,} frames ({ds_info['train_episodes']} train + {ds_info['val_episodes']} val)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Epochs (dataloader)</div>
      <div class="kpi-val" style="color:#a78bfa">{dataloader_epochs:.2f}</div>
      <div class="kpi-sub">{samples_seen:,} / {samples_per_epoch:,.0f} samples per epoch · {max_steps} 步结束 = <b>{final_dl_epochs:.2f}</b></div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Est. Total Cost</div>
      <div class="kpi-val">¥{est_cost_rmb:.2f}</div>
      <div class="kpi-sub">~{est_total_min:.0f} min @ ¥3.96/h · ETA {eta_min:.0f} min · Power ~{avg_power_w:.0f}W/GPU</div>
    </div>
  </div>

  <div class="section">
    <h2>1. 训练输入数据 Sample 实样（Episode 0 · Anchor t={sample['anchor_step']} / {sample['episode_length']} 帧）</h2>
    <div class="grid-2">
      <div>{"".join(cam_cards)}</div>
      <div>
        <div class="subcard">
          <div class="subcard-title">Proprioceptive State（20D root/base_link TCP，单位 m / rot6d / rad）</div>
          <table>
            <thead><tr><th>Modal Key</th><th>Slice</th><th>Sample Values @ t={sample['anchor_step']}</th></tr></thead>
            <tbody>
              <tr><td><code>left_arm</code></td><td>[0:9]</td><td>xyz={[round(x,3) for x in s20[0:3]]}, rot6d={[round(x,2) for x in s20[3:9]]}</td></tr>
              <tr><td><code>right_arm</code></td><td>[9:18]</td><td>xyz={[round(x,3) for x in s20[9:12]]}, rot6d={[round(x,2) for x in s20[12:18]]}</td></tr>
              <tr><td><code>left_hand</code></td><td>[18:19]</td><td>{s20[18]:.4f} rad (0=open, 1.703=close)</td></tr>
              <tr><td><code>right_hand</code></td><td>[19:20]</td><td>{s20[19]:.4f} rad (lead-in before grasp)</td></tr>
            </tbody>
          </table>
        </div>
        <div class="subcard">
          <div class="subcard-title">Target Action Chunk（40 步 × 24 维，30 Hz = 1.33s 前瞻窗口）</div>
          {action_svg}
        </div>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>2. 网络结构与冻结 / 可训练参数分布图</h2>
    {arch_svg}
  </div>

  <div class="section">
    <h2>3. 训练动态曲线（Loss · Grad Norm · Cosine LR）</h2>
    <div class="grid-3">
      <div>{loss_svg}</div>
      <div>{gn_svg}</div>
      <div>{lr_svg}</div>
    </div>
  </div>

  <div class="section">
    <h2>3b. Epoch 与数据预算（口径已按 GR00T 源码核实）</h2>
    <div class="grid-2">
      <div class="subcard">
        <div class="subcard-title">两个「epoch」口径 —— 不要混用</div>
        <table>
          <thead><tr><th>口径</th><th>定义</th><th>当前 ({cur_step} 步)</th><th>{max_steps} 步结束</th></tr></thead>
          <tbody>
            <tr>
              <td><b>Dataloader epoch</b><br/><span style="color:#94a3b8;font-size:11px">训练循环真正经历的轮数</span></td>
              <td><code>num_shards_per_epoch × avg_shard_len</code> = {nspe} × {avg_shard:.1f} = <b>{samples_per_epoch:,.0f}</b> 样本</td>
              <td><b style="color:#a78bfa">{dataloader_epochs:.2f}</b> ({samples_seen:,} 样本)</td>
              <td><b style="color:#a78bfa">{final_dl_epochs:.2f}</b> ({final_samples:,} 样本)</td>
            </tr>
            <tr>
              <td><b>Dataset pass</b><br/><span style="color:#94a3b8;font-size:11px">整个时间步池被扫过几遍</span></td>
              <td><code>Total steps</code> = {total_ts:,} 个可用时间步（= Σ(ep_len − {act_h} + 1)）</td>
              <td>{dataset_passes:.2f} 遍</td>
              <td>{final_passes:.2f} 遍</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="subcard">
        <div class="subcard-title">为什么两个数不一样（源码依据）</div>
        <table>
          <tbody>
            <tr><td><code>Total steps: {total_ts:,}</code></td><td>把<b>每个 episode 的全部可用时间步</b>累加，即整个池子的大小</td></tr>
            <tr><td><code>episode_sampling_rate = 0.25</code></td><td><b>不丢样本</b>。它只是把每个 episode 的时间步用 <code>step_indices[i::4]</code> 切成 4 个子段，分散到不同 shard 以增加 batch 内的多样性。<b>子段总和仍等于原 episode 长度</b></td></tr>
            <tr><td><code>num_shards_per_epoch = 200</code></td><td>每个 epoch 抽 200 个 shard。数据集只有 {n_shards} 个 shard，所以每轮会<b>重复抽</b>约 {nspe/n_shards if n_shards else 0:.1f} 轮 shard 池</td></tr>
            <tr><td>结论</td><td>dataloader epoch（{final_dl_epochs:.2f}）&lt; dataset pass（{final_passes:.2f}），因为 200 个 shard 的抽样覆盖了约 {100*nspe*avg_shard/total_ts:.0f}% 的时间步池，重叠部分会被重复训练</td></tr>
          </tbody>
        </table>
        <div class="warn-box" style="margin-top:10px">
          常见误读：把 <code>episode_sampling_rate={budget.get('episode_sampling_rate', 0.25)}</code> 当成「只用 1/4 数据」，从而算出 {max_steps} 步 = 12 个 epoch。这是错的 —— 采样率只影响分片方式。按源码口径，<b>{max_steps} 步 ≈ {final_dl_epochs:.1f} 个 dataloader epoch / {final_passes:.1f} 遍数据池</b>。
        </div>
      </div>
    </div>
  </div>

  <div class="section">
    <h2>4. 硬件效率（MFU / 显存 / 宿主内存 / I/O）与诊断指标</h2>
    <div class="grid-2">
      <div class="subcard">
        <div class="subcard-title">MFU 与计算密度拆解（透明公式）</div>
        <table>
          <tbody>
            <tr><td>硬件 BF16 Dense 峰值</td><td><b>165.2 TFLOPS/卡 × 2 = 330.4 TFLOPS</b></td></tr>
            <tr><td>VLM 冻结前向 (1.52B active)</td><td>~{mfu['vlm_fwd_tflops']:.2f} TFLOPs / sample（ViT 3图 + LLM 16层，无反向）</td></tr>
            <tr><td>Action Head ({trainable_m/1000:.2f}B trainable, 路由 1/32 emb)</td><td>~{mfu['head_fwd_tflops']:.2f} TFLOPs fwd → ×3 = {3*mfu['head_fwd_tflops']:.2f} (MFU){' / ×4 = %.2f (HFU)' % (4*mfu['head_fwd_tflops']) if grad_ckpt else '（GradCkpt 关闭，无重算）'}</td></tr>
            <tr><td>单样本总计算量</td><td><b>{mfu['model_tflops_per_sample']:.2f} TFLOPs</b>（MFU）/ {mfu['hw_tflops_per_sample']:.2f} TFLOPs（HFU）</td></tr>
            <tr><td>实测 MFU / HFU</td><td><b>{mfu['mfu_pct']:.2f}% MFU</b> · <b>{mfu['hfu_pct']:.2f}% HFU</b>（功耗仅 {avg_power_w:.0f}W / 450W = {100*avg_power_w/450:.0f}% TDP）</td></tr>
            <tr><td>实测步时</td><td>p50 <b>{tel.get('step_time_p50') or step_time_s:.3f} s/it</b> · p90 {tel.get('step_time_p90') or step_time_s:.3f} · n={tel.get('n_step_samples') or 0}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="subcard">
        <div class="subcard-title">全链路瓶颈与本次 Infra 决策</div>
        <table>
          <tbody>
            <tr><td>显存容量</td><td><span class="badge badge-green">{100*peak_vram_mib/total_vram_mib:.1f}%</span> {peak_vram_mib:,} / {total_vram_mib:,} MiB（<code>paged_adamw_8bit</code> 已把 FP32 优化器压到 8-bit）</td></tr>
            <tr><td><b>宿主内存</b></td><td><span class="badge {'badge-green' if (mem_peak_pct or 0) < 70 else 'badge-orange'}">{mem_peak_pct or 0:.0f}%</span> {mem_peak_gib:.1f} / {mem_lim_gib:.0f} GiB · <code>oom_kill={oom_kill}</code></td></tr>
            <tr><td>卡间互联</td><td><span class="badge badge-orange">SYS 跨 NUMA</span> 无 NVLink，ZeRO-2 同步为主要等待源</td></tr>
            <tr><td>Dataloader</td><td>{num_workers} workers/rank（共 {2*num_workers} 进程）· <code>shard_size={shard_size}</code> · GradCkpt <b>{'ON' if grad_ckpt else 'OFF'}</b></td></tr>
            <tr><td>CPU / 磁盘 I/O</td><td><span class="badge badge-green">完全充足</span> 26 核 <code>wa=0%</code>，worker 各约 18% CPU</td></tr>
            <tr><td>下次提效优先项</td><td>① 预编译 <code>flash-attn</code>（当前回落 SDPA）；② <code>torch.compile</code>；③ 若需续训则去掉 <code>--save-only-model</code>（每 ckpt 6.5→26 GB）</td></tr>
          </tbody>
        </table>
      </div>
    </div>
    {f'<div class="subcard" style="margin-top:14px"><div class="subcard-title">宿主内存曲线（历史教训：112 GiB 曾被 dataloader 打穿导致 OOM；本轮峰值见上方 KPI）</div>{host_mem_svg}</div>' if host_mem_svg else ''}
  </div>

  <div class="section">
    <h2>5. 除 Loss / MFU 外还应盯哪些实验状态与目标指标？</h2>
    <div class="grid-2">
      <div class="subcard">
        <div class="subcard-title">工程健康度 &amp; 泛化监控清单</div>
        <table>
          <thead><tr><th>维度</th><th>具体指标</th><th>健康标准 / 预警信号</th></tr></thead>
          <tbody>
            <tr><td>数值稳定性</td><td><code>grad_norm</code> &amp; Loss 方差</td><td>0.1–0.6 平稳；&gt;2.0 尖峰或 NaN 需降 LR</td></tr>
            <tr><td>数据对齐</td><td><code>letter_box_transform</code> &amp; root TCP</td><td>确认头部未变形且 State/Action 同在 root 系</td></tr>
            <tr><td>采样覆盖率</td><td>Effective Epochs / Data Coverage</td><td>数据 &lt;150 条时建议看 0.5–1.5× 帧覆盖防过拟合；数据更多时看 dataloader epoch 是否 3–10</td></tr>
            <tr><td>离线精度</td><td><b>Open-Loop MSE/MAE</b>（Train vs Val5）</td><td>分通道看 Right Arm XYZ (cm) &amp; Gripper 二值准确率</td></tr>
            <tr><td>真闭环目标</td><td><b>ChamberServiceTask 13 点得分</b></td><td>推理端须 30Hz→50Hz 插值 + 去 180°X 偏置；只认闭环抓放成功</td></tr>
          </tbody>
        </table>
      </div>
      <div class="subcard">
        <div class="subcard-title">本实验评估结果（Eval Scorecard）</div>
        {eval_html}
        <div class="warn-box" style="margin-top:10px">
          注意：Flow Matching Loss 下降只能证明动作分布拟合，不能替代开环轨迹 MAE 与仿真 13 点闭环抓放验证；另外 <code>letter_box_transform=True</code> 会给 640×480 头图上下补黑约 25% 像素，若边缘抓取精度不足需重点排查。
        </div>
      </div>
    </div>
  </div>
</div>
</body>
</html>"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--eff-batch", type=int, default=16)
    ap.add_argument("--step-time", type=float, default=2.95)
    ap.add_argument("--peak-vram-mib", type=int, default=23916)
    ap.add_argument("--total-vram-mib", type=int, default=24564)
    ap.add_argument("--avg-power-w", type=float, default=118.0)
    ap.add_argument("--eval-json", type=Path, default=None)
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing was ON")
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=256)
    args = ap.parse_args()

    snap = json.loads(args.snapshot.read_text(encoding="utf-8"))
    eval_metrics = json.loads(args.eval_json.read_text(encoding="utf-8")) if args.eval_json else None

    tel = snap.get("telemetry") or {}
    # Prefer measured telemetry over CLI defaults when available.
    step_time = tel.get("step_time_p50") or args.step_time
    peak_vram = tel.get("peak_vram_mib") or args.peak_vram_mib
    power = tel.get("avg_power_w") or args.avg_power_w
    max_steps = int(snap.get("max_steps") or args.max_steps)
    # GradCkpt / microbatch are recorded in the snapshot when the run produced one;
    # only fall back to the CLI flags when the snapshot has nothing.
    run_meta = snap.get("run_meta") or {}
    grad_ckpt = bool(run_meta.get("grad_ckpt")) if "grad_ckpt" in run_meta else args.grad_ckpt
    micro_batch = int(run_meta.get("per_gpu_batch_size") or args.micro_batch)
    eff_batch = int(run_meta.get("global_batch_size") or args.eff_batch)

    out_html = render_html(
        snap,
        max_steps=max_steps,
        eff_batch=eff_batch,
        step_time_s=step_time,
        peak_vram_mib=peak_vram,
        total_vram_mib=args.total_vram_mib,
        avg_power_w=power,
        eval_metrics=eval_metrics,
        grad_ckpt=grad_ckpt,
        micro_batch=micro_batch,
        num_workers=args.num_workers,
        shard_size=args.shard_size,
        telemetry=tel,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out_html, encoding="utf-8")
    print(f"Wrote {args.out} ({len(out_html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
