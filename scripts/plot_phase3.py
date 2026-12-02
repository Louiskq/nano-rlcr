#!/usr/bin/env python3
"""Generate a 3-panel SVG comparing Phase 3 GH200 runs (Fixed Peers vs. CEO Spawn)."""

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


def render_phase3_svg(
    runs: List[Tuple[str, str, List[Dict[str, float]]]],
    title: str = "Phase 3 on Isambard-AI GH200: Fixed Peers vs. Avalon-M1 CEO Spawning",
    width: int = 980,
    height: int = 395,
) -> str:
    panels = [
        ("Training Return (%)", "train_return", 100.0, (0.0, 16.0)),
        ("Duplicate Shard Reads (%)", "train_dup_read", 100.0, (0.0, 80.0)),
        ("Comm Intensity (tok / min)", "train_comm_tpm", 1.0, (0.0, 300.0)),
    ]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="24" y="30" fill="#f8fafc" font-size="15" font-weight="700">{html.escape(title)}</text>',
        '<text x="24" y="48" fill="#94a3b8" font-size="11">'
        "Qwen3-1.7B LoRA | 12-step anchored SFT + increasing T_max | 5-step rolling mean"
        "</text>",
    ]

    pad_x = 24
    gap_x = 18
    panel_top = 66
    panel_h = 250
    panel_w = (width - 2 * pad_x - 2 * gap_x) / 3
    max_step = max((float(r["step"]) for _, _, rows in runs for r in rows), default=59.0)

    for idx, (label, key, scale, (y_min, y_max)) in enumerate(panels):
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

        if key == "train_dup_read":
            sym_y = ib - ((66.7 - y_min) / (y_max - y_min)) * ih
            parts.append(
                f'<line x1="{il:.1f}" y1="{sym_y:.1f}" x2="{ir:.1f}" y2="{sym_y:.1f}" '
                f'stroke="#ef4444" stroke-width="1" stroke-dasharray="4,3" stroke-opacity="0.7"/>'
            )
            parts.append(
                f'<text x="{ir - 2:.1f}" y="{sym_y - 4:.1f}" text-anchor="end" '
                f'fill="#fca5a5" font-size="8.5">2/3 symmetry (66.7%)</text>'
            )

        for frac in (0.0, 0.5, 1.0):
            gy = ib - frac * ih
            gval = y_min + frac * (y_max - y_min)
            parts.append(
                f'<line x1="{il:.1f}" y1="{gy:.1f}" x2="{ir:.1f}" y2="{gy:.1f}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            parts.append(
                f'<text x="{il - 6:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
                f'fill="#94a3b8" font-size="9">{gval:.0f}</text>'
            )

        for name, color, rows in runs:
            steps = [float(r["step"]) for r in rows]
            vals = _rolling_mean([float(r.get(key, 0.0)) * scale for r in rows], window=5)
            coords = []
            for s, v in zip(steps, vals):
                px = il + (s / max(max_step, 1.0)) * iw
                cv = max(y_min, min(v, y_max))
                py = ib - ((cv - y_min) / max(y_max - y_min, 1e-6)) * ih
                coords.append(f"{px:.1f},{py:.1f}")
            if len(coords) > 1:
                parts.append(
                    f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2.4"/>'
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
        "CEO spawn_agent breaks 2/3 symmetry collapse: return rises 13.7x (0.6%->8.2%), comm surges 100x, "
        "and held-out Swarm (9.7%) beats Solo (5.6%) and Board-OFF (6.9%) at Step 44."
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    base = Path("runs/phase3_results")
    runs = [
        (
            "CEO spawn (50->65s)",
            "#10b981",
            _load_jsonl(base / "phase3-ceo_time_cap_job9030073" / "metrics.jsonl"),
        ),
        (
            "Peers time_cap (45->60s)",
            "#94a3b8",
            _load_jsonl(base / "phase3_time_cap_job9030071" / "metrics.jsonl"),
        ),
        (
            "Peers no_pressure (180s)",
            "#f97316",
            _load_jsonl(base / "phase3_no_pressure_job9030072" / "metrics.jsonl"),
        ),
    ]
    out = Path("assets/phase3_ceo_vs_peers.svg")
    out.write_text(render_phase3_svg(runs), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
