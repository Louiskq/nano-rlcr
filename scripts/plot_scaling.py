#!/usr/bin/env python3
"""Generate a 3-panel SVG showing the 1.7B -> 4B -> 8B CEO RLCR scaling study."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Dict, List, Tuple


def _load_jsonl(path: Path) -> List[Dict[str, float]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _rolling_mean(values: List[float], window: int = 5) -> List[float]:
    out: List[float] = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        chunk = values[lo : i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def render_scaling_svg(
    runs: List[Tuple[str, str, List[Dict[str, float]]]],
    title: str = "Base-Model Scaling under RLCR on Isambard-AI GH200 (Qwen3 1.7B -> 4B -> 8B, CEO Topology)",
    width: int = 980,
    height: int = 400,
) -> str:
    panels = [
        ("Training Return (%, 5-step avg)", "train_return", 100.0, (0.0, 50.0), False),
        ("Held-Out Eval: Village N=6 (%)", "eval_village_return", 100.0, (0.0, 80.0), True),
        ("Comm Intensity (tok / min)", "train_comm_tpm", 1.0, (0.0, 480.0), False),
    ]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="24" y="30" fill="#f8fafc" font-size="14.5" font-weight="700">{html.escape(title)}</text>',
        '<text x="24" y="48" fill="#94a3b8" font-size="11">'
        "Identical RLCR recipe: CEO spawn_agent, N=3 train -> N=6 zero-shot eval @ 65s, 12-step anchored SFT, T_max 50->65s"
        "</text>",
    ]

    pad_x = 24
    gap_x = 18
    panel_top = 66
    panel_h = 252
    panel_w = (width - 2 * pad_x - 2 * gap_x) / 3
    max_step = max((float(r["step"]) for _, _, rows in runs for r in rows), default=59.0)

    for idx, (label, key, scale, (y_min, y_max), eval_only) in enumerate(panels):
        x0 = pad_x + idx * (panel_w + gap_x)
        y0 = panel_top
        il = x0 + 44
        ir = x0 + panel_w - 14
        it = y0 + 28
        ib = y0 + panel_h - 28
        iw = ir - il
        ih = ib - it

        parts.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'rx="6" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x0 + 12:.1f}" y="{y0 + 19:.1f}" fill="#e2e8f0" font-size="11.5" font-weight="600">'
            f"{html.escape(label)}</text>"
        )

        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = ib - frac * ih
            gval = y_min + frac * (y_max - y_min)
            parts.append(
                f'<line x1="{il:.1f}" y1="{gy:.1f}" x2="{ir:.1f}" y2="{gy:.1f}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            if frac in (0.0, 0.5, 1.0):
                parts.append(
                    f'<text x="{il - 6:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
                    f'fill="#94a3b8" font-size="9">{gval:.0f}</text>'
                )

        # Reference horizontal line on Panel 2: 8B Solo best (43.1%)
        if eval_only:
            ref_y = ib - ((43.1 - y_min) / (y_max - y_min)) * ih
            parts.append(
                f'<line x1="{il:.1f}" y1="{ref_y:.1f}" x2="{ir:.1f}" y2="{ref_y:.1f}" '
                f'stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="4,3" stroke-opacity="0.8"/>'
            )
            parts.append(
                f'<text x="{ir - 2:.1f}" y="{ref_y - 4:.1f}" text-anchor="end" '
                f'fill="#fcd34d" font-size="8.5">8B Solo best (43.1%)</text>'
            )

        for name, color, rows in runs:
            if eval_only:
                pts = [(float(r["step"]), float(r[key]) * scale) for r in rows if key in r]
                coords = []
                for s, v in pts:
                    px = il + (s / max(max_step, 1.0)) * iw
                    cv = max(y_min, min(v, y_max))
                    py = ib - ((cv - y_min) / max(y_max - y_min, 1e-6)) * ih
                    coords.append((px, py, v))
                if len(coords) > 1:
                    poly = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
                    parts.append(
                        f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.6"/>'
                    )
                for px, py, v in coords:
                    parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}"/>')
                if coords:
                    lx, ly, lv = coords[-1]
                    parts.append(
                        f'<text x="{lx - 4:.1f}" y="{ly - 7:.1f}" text-anchor="end" '
                        f'fill="{color}" font-size="9.5" font-weight="700">{lv:.1f}%</text>'
                    )
            else:
                steps = [float(r["step"]) for r in rows]
                vals = _rolling_mean([float(r.get(key, 0.0)) * scale for r in rows], window=5)
                coords_str = []
                for s, v in zip(steps, vals):
                    px = il + (s / max(max_step, 1.0)) * iw
                    cv = max(y_min, min(v, y_max))
                    py = ib - ((cv - y_min) / max(y_max - y_min, 1e-6)) * ih
                    coords_str.append(f"{px:.1f},{py:.1f}")
                if len(coords_str) > 1:
                    parts.append(
                        f'<polyline points="{" ".join(coords_str)}" fill="none" stroke="{color}" stroke-width="2.4"/>'
                    )

        parts.append(
            f'<text x="{il:.1f}" y="{ib + 16:.1f}" fill="#64748b" font-size="9">step 0</text>'
        )
        parts.append(
            f'<text x="{ir:.1f}" y="{ib + 16:.1f}" text-anchor="end" fill="#64748b" font-size="9">step {max_step:.0f}</text>'
        )

    ly = panel_top + panel_h + 36
    lx = 24
    for name, color, rows in runs:
        parts.append(
            f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{lx + 26}" y="{ly}" fill="#e2e8f0" font-size="11" font-weight="600">'
            f"{html.escape(name)} ({len(rows)} steps)</text>"
        )
        lx += 315

    parts.append(
        f'<text x="24" y="{height - 14}" fill="#94a3b8" font-size="10">'
        "Collective scaling beats model size: Qwen3-4B swarm hits 70.8% @ 65s (3.2x 4B Solo, +27.7 pts over Qwen3-8B Solo 43.1%); "
        "8B chooses solo optimization on short 10-shard horizons."
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    runs = [
        (
            "Qwen3-1.7B CEO",
            "#94a3b8",
            _load_jsonl(Path("runs/phase3_results/phase3-ceo_time_cap_job9030073/metrics.jsonl")),
        ),
        (
            "Qwen3-4B CEO (Swarm winner)",
            "#10b981",
            _load_jsonl(Path("runs/scaling_results/scale-4b-ceo_time_cap_job9034747/metrics.jsonl")),
        ),
        (
            "Qwen3-8B CEO (Solo regime)",
            "#38bdf8",
            _load_jsonl(Path("runs/scaling_results/scale-8b-ceo_time_cap_job9034748/metrics.jsonl")),
        ),
    ]
    out = Path("assets/scaling_1_7b_4b_8b.svg")
    out.write_text(render_scaling_svg(runs), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
