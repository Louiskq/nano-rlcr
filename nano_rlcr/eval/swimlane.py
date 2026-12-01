"""Zero-dependency SVG visualizations for swarm traces and Pareto curves.

Generates GitHub-README-ready SVGs without requiring matplotlib or cairo:
1. ``render_swimlane_svg``: Parallel agent timeline over derived time ``t``,
   showing shard reads, board broadcasts, target solves, and the cumulative
   anytime-return curve.
2. ``render_pareto_svg``: Performance-latency Pareto curve comparing policies
   (e.g. Solo vs. Independent Parallel vs. Unorganized Comm vs. Coordinated
   Swarm) on ``% Targets Solved`` vs. ``Derived Latency (s)``.
"""

from __future__ import annotations

import html
from typing import Dict, List, Sequence

from nano_rlcr.env.simulator import SwarmRollout
from nano_rlcr.eval.diagnostics import BenchmarkSummary, diagnose_rollout


_CATEGORY_COLORS: Dict[str, str] = {
    "env": "#3b82f6",      # blue: read_shard
    "comm": "#a855f7",     # purple: post_board / send_dm
    "submit": "#10b981",   # emerald: submit
    "idle": "#64748b",     # slate: wait / done
    "invalid": "#ef4444",  # red: parse error
}

_SERIES_COLORS: List[str] = [
    "#94a3b8",  # slate (Solo)
    "#f97316",  # orange (Independent Parallel)
    "#eab308",  # amber (Unorganized Comm)
    "#38bdf8",  # sky (Swarm N=2)
    "#10b981",  # emerald (Swarm N=4)
    "#c084fc",  # purple (Swarm N=8 / Village)
]


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def render_swimlane_svg(
    rollout: SwarmRollout,
    title: str = "nano-rlcr Swarm Swimlane Trace",
    width: int = 960,
) -> str:
    """Render a parallel swimlane timeline SVG for a single SwarmRollout."""
    diag = diagnose_rollout(rollout)
    t_max = max(rollout.latency_config.t_max, 1.0)

    margin_left = 108
    margin_right = 28
    plot_w = width - margin_left - margin_right

    header_h = 56
    curve_h = 84
    gap_after_curve = 24
    lane_h = 34
    lane_gap = 10
    n_agents = len(rollout.agents)
    lanes_top = header_h + curve_h + gap_after_curve
    board_top = lanes_top + n_agents * (lane_h + lane_gap) + 8
    board_h = 30
    footer_top = board_top + board_h + 38
    height = footer_top + 44

    def tx(t: float) -> float:
        clamped = max(0.0, min(t, t_max))
        return margin_left + (clamped / t_max) * plot_w

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        # Header
        f'<text x="20" y="28" fill="#f8fafc" font-size="15" font-weight="700">{_esc(title)}</text>',
        f'<text x="20" y="46" fill="#94a3b8" font-size="11">'
        f'seed={rollout.instance.seed} | N={rollout.num_agents} | '
        f'board={"ON" if rollout.communication_enabled else "OFF"} | '
        f'solved={diag.solved_targets}/{diag.total_targets} ({diag.anytime_return*100:.0f}%) | '
        f'elapsed={diag.elapsed_time:.1f}s / {t_max:.0f}s | '
        f'dup_reads={diag.duplicate_shard_reads}/{diag.total_shard_reads}'
        "</text>",
    ]

    # Top panel: Anytime Return step curve
    curve_top = header_h
    curve_bottom = curve_top + curve_h
    parts.append(
        f'<rect x="{margin_left}" y="{curve_top}" width="{plot_w}" height="{curve_h}" '
        f'rx="4" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{margin_left - 10}" y="{curve_top + 14}" text-anchor="end" '
        f'fill="#94a3b8" font-size="10">100%</text>'
    )
    parts.append(
        f'<text x="{margin_left - 10}" y="{curve_bottom - 2}" text-anchor="end" '
        f'fill="#94a3b8" font-size="10">0%</text>'
    )
    parts.append(
        f'<text x="{margin_left - 10}" y="{(curve_top + curve_bottom)/2 + 3:.1f}" '
        f'text-anchor="end" fill="#cbd5e1" font-size="11" font-weight="600">Return</text>'
    )

    # Vertical time grid lines
    num_ticks = 6
    for i in range(num_ticks + 1):
        t_val = (t_max * i) / num_ticks
        x = tx(t_val)
        parts.append(
            f'<line x1="{x:.1f}" y1="{curve_top}" x2="{x:.1f}" y2="{board_top + board_h}" '
            f'stroke="#1e293b" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{board_top + board_h + 18}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="10">{t_val:.0f}s</text>'
        )

    # Step path for anytime return
    curve_pts = rollout.episode.return_curve()
    step_coords: List[str] = []
    prev_y = curve_bottom
    for ts, val in curve_pts:
        x = tx(ts)
        y = curve_bottom - val * (curve_h - 8) - 4
        if not step_coords:
            step_coords.append(f"M {x:.1f} {y:.1f}")
        else:
            step_coords.append(f"L {x:.1f} {prev_y:.1f} L {x:.1f} {y:.1f}")
        prev_y = y
    end_x = tx(min(rollout.elapsed_time, t_max))
    step_coords.append(f"L {end_x:.1f} {prev_y:.1f}")
    parts.append(
        f'<path d="{" ".join(step_coords)}" fill="none" stroke="#10b981" stroke-width="2.5"/>'
    )

    # Agent swimlanes
    for idx, agent in enumerate(rollout.agents):
        y0 = lanes_top + idx * (lane_h + lane_gap)
        parts.append(
            f'<rect x="{margin_left}" y="{y0}" width="{plot_w}" height="{lane_h}" '
            f'rx="4" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_left - 10}" y="{y0 + lane_h/2 + 4:.1f}" text-anchor="end" '
            f'fill="#e2e8f0" font-size="11" font-weight="600">{_esc(agent.agent_id)}</text>'
        )

        for turn in agent.turns:
            if turn.start_time >= t_max:
                continue
            x0 = tx(turn.start_time)
            x1 = tx(min(turn.end_time, t_max))
            bar_w = max(x1 - x0 - 1.5, 2.5)
            color = _CATEGORY_COLORS.get(turn.primary_category, "#64748b")
            parts.append(
                f'<rect x="{x0:.1f}" y="{y0 + 4}" width="{bar_w:.1f}" height="{lane_h - 8}" '
                f'rx="3" fill="{color}" fill-opacity="0.9"/>'
            )
            # Short inline label if bar is wide enough
            label = ""
            for act in turn.actions:
                if act.name == "submit" and turn.solved_targets_in_turn:
                    label = f"{turn.solved_targets_in_turn[0]}✓"
                    break
                if act.name == "read_shard":
                    label = act.content.strip().upper()
                elif act.name == "post_board" and not label:
                    label = "msg"
            if label and bar_w >= 26:
                parts.append(
                    f'<text x="{x0 + bar_w/2:.1f}" y="{y0 + lane_h/2 + 3.5:.1f}" '
                    f'text-anchor="middle" fill="#0f172a" font-size="9" font-weight="700">'
                    f"{_esc(label)}</text>"
                )

    # Shared Message Board lane
    parts.append(
        f'<rect x="{margin_left}" y="{board_top}" width="{plot_w}" height="{board_h}" '
        f'rx="4" fill="#1e1b4b" stroke="#4c1d95" stroke-width="1"/>'
    )
    parts.append(
        f'<text x="{margin_left - 10}" y="{board_top + board_h/2 + 4:.1f}" text-anchor="end" '
        f'fill="#c4b5fd" font-size="11" font-weight="600">Board ({len(rollout.board.board_messages)})</text>'
    )
    for m in rollout.board.board_messages:
        if m.timestamp <= t_max:
            cx = tx(m.timestamp)
            cy = board_top + board_h / 2
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4" fill="#c084fc" stroke="#f5d0fe" stroke-width="1"/>'
            )

    # Legend footer
    legend_items = [
        ("read_shard", _CATEGORY_COLORS["env"]),
        ("post_board / DM", _CATEGORY_COLORS["comm"]),
        ("submit", _CATEGORY_COLORS["submit"]),
        ("wait / done", _CATEGORY_COLORS["idle"]),
    ]
    lx = margin_left
    ly = footer_top + 14
    for text, color in legend_items:
        parts.append(
            f'<rect x="{lx}" y="{ly - 9}" width="11" height="11" rx="2" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{lx + 16}" y="{ly}" fill="#cbd5e1" font-size="11">{_esc(text)}</text>'
        )
        lx += 128

    parts.append(
        f'<text x="{width - margin_right}" y="{ly}" text-anchor="end" fill="#64748b" font-size="10">'
        f"Derived time (s) — nano-rlcr</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_pareto_svg(
    summaries: Sequence[BenchmarkSummary],
    t_max: float,
    title: str = "Collective Inference-Time Scaling: Anytime Return vs. Derived Latency",
    width: int = 860,
    height: int = 440,
) -> str:
    """Render a Performance-Latency Pareto SVG comparing multiple policies."""
    margin_left = 72
    margin_right = 210
    margin_top = 60
    margin_bottom = 58
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    def px(t: float) -> float:
        return margin_left + (max(0.0, min(t, t_max)) / max(t_max, 1e-6)) * plot_w

    def py(ret: float) -> float:
        return margin_top + (1.0 - max(0.0, min(ret, 1.0))) * plot_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="24" y="30" fill="#f8fafc" font-size="15" font-weight="700">{_esc(title)}</text>',
        f'<text x="24" y="48" fill="#94a3b8" font-size="11">'
        f"Mean anytime return across {summaries[0].num_episodes if summaries else 0} procedural multi-hop graphs (T_max={t_max:.0f}s)"
        "</text>",
        f'<rect x="{margin_left}" y="{margin_top}" width="{plot_w}" height="{plot_h}" '
        f'rx="4" fill="#1e293b" stroke="#334155" stroke-width="1"/>',
    ]

    # Y-axis ticks (0%..100%)
    for pct in (0, 25, 50, 75, 100):
        y = py(pct / 100.0)
        parts.append(
            f'<line x1="{margin_left}" y1="{y:.1f}" x2="{margin_left + plot_w}" y2="{y:.1f}" '
            f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{margin_left - 10}" y="{y + 4:.1f}" text-anchor="end" '
            f'fill="#94a3b8" font-size="11">{pct}%</text>'
        )

    # X-axis ticks (0..t_max)
    for i in range(6):
        t_val = (t_max * i) / 5.0
        x = px(t_val)
        parts.append(
            f'<line x1="{x:.1f}" y1="{margin_top}" x2="{x:.1f}" y2="{margin_top + plot_h}" '
            f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{margin_top + plot_h + 20}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">{t_val:.0f}s</text>'
        )

    # Axis titles
    parts.append(
        f'<text x="{margin_left + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="12" font-weight="600">Derived Latency (seconds)</text>'
    )
    parts.append(
        f'<text x="20" y="{margin_top + plot_h / 2:.1f}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="12" font-weight="600" '
        f'transform="rotate(-90 20 {margin_top + plot_h / 2:.1f})">Anytime Return (% Solved)</text>'
    )

    # Plot lines + legend
    legend_x = margin_left + plot_w + 18
    legend_y = margin_top + 16
    for idx, summary in enumerate(summaries):
        color = _SERIES_COLORS[idx % len(_SERIES_COLORS)]
        coords = " ".join(f"{px(t):.1f},{py(r):.1f}" for t, r in summary.pareto_curve)
        parts.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.6" stroke-linejoin="round"/>'
        )
        # End marker
        last_t, last_r = summary.pareto_curve[-1]
        parts.append(
            f'<circle cx="{px(last_t):.1f}" cy="{py(last_r):.1f}" r="4" fill="{color}"/>'
        )
        # Legend entry
        ly = legend_y + idx * 42
        parts.append(
            f'<line x1="{legend_x}" y1="{ly}" x2="{legend_x + 18}" y2="{ly}" '
            f'stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{legend_x + 24}" y="{ly + 4}" fill="#f8fafc" font-size="11" font-weight="600">'
            f"{_esc(summary.label)}</text>"
        )
        parts.append(
            f'<text x="{legend_x + 24}" y="{ly + 18}" fill="#94a3b8" font-size="10">'
            f"{summary.mean_return*100:.1f}% @ {summary.mean_elapsed_time:.0f}s (dup {summary.mean_duplicate_read_rate*100:.0f}%)</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts)


def render_training_curves_svg(
    history: Sequence[Dict[str, object]],
    title: str = "RLCR Training — Signs of Life",
    width: int = 920,
    height: int = 520,
) -> str:
    """Render a 2x2 SVG dashboard of key swarm RLCR training metrics."""
    panels = [
        ("Anytime Return (%)", "train_return", 100.0, "#10b981", (0.0, 100.0)),
        ("Duplicate Shard Reads (%)", "train_dup_read", 100.0, "#f97316", (0.0, 100.0)),
        ("Comm Intensity (tok / min)", "train_comm_tpm", 1.0, "#a855f7", None),
        ("Useful Work (shards + solves)", "train_useful_work", 1.0, "#38bdf8", None),
    ]

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, monospace; }",
        "</style>",
        f'<rect width="{width}" height="{height}" rx="10" fill="#0f172a"/>',
        f'<text x="24" y="30" fill="#f8fafc" font-size="15" font-weight="700">{_esc(title)}</text>',
        f'<text x="24" y="48" fill="#94a3b8" font-size="11">Steps logged: {len(history)}</text>',
    ]

    pad_x = 24
    pad_top = 64
    gap_x = 24
    gap_y = 24
    panel_w = (width - 2 * pad_x - gap_x) / 2
    panel_h = (height - pad_top - 24 - gap_y) / 2

    steps = [float(r.get("step", i)) for i, r in enumerate(history)]
    max_step = max(steps, default=1.0)
    min_step = min(steps, default=0.0)
    step_span = max(max_step - min_step, 1.0)

    for idx, (label, key, scale, color, fixed_ylim) in enumerate(panels):
        col = idx % 2
        row = idx // 2
        x0 = pad_x + col * (panel_w + gap_x)
        y0 = pad_top + row * (panel_h + gap_y)
        inner_l = x0 + 48
        inner_r = x0 + panel_w - 16
        inner_t = y0 + 28
        inner_b = y0 + panel_h - 26
        inner_w = max(inner_r - inner_l, 1.0)
        inner_h = max(inner_b - inner_t, 1.0)

        parts.append(
            f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{panel_w:.1f}" height="{panel_h:.1f}" '
            f'rx="6" fill="#1e293b" stroke="#334155" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{x0 + 12:.1f}" y="{y0 + 19:.1f}" fill="#e2e8f0" font-size="12" font-weight="600">'
            f"{_esc(label)}</text>"
        )

        vals = [float(r.get(key, 0.0)) * scale for r in history]
        if fixed_ylim is not None:
            y_min, y_max = fixed_ylim
        else:
            y_min = 0.0
            y_max = max(vals, default=1.0) * 1.15
            if y_max <= y_min:
                y_max = y_min + 1.0

        # Grid & y labels
        for frac in (0.0, 0.5, 1.0):
            gy = inner_b - frac * inner_h
            gval = y_min + frac * (y_max - y_min)
            parts.append(
                f'<line x1="{inner_l:.1f}" y1="{gy:.1f}" x2="{inner_r:.1f}" y2="{gy:.1f}" '
                f'stroke="#334155" stroke-width="1" stroke-dasharray="3,3"/>'
            )
            parts.append(
                f'<text x="{inner_l - 6:.1f}" y="{gy + 3.5:.1f}" text-anchor="end" '
                f'fill="#94a3b8" font-size="9">{gval:.0f}</text>'
            )

        if vals:
            coords = []
            for s, v in zip(steps, vals):
                px = inner_l + ((s - min_step) / step_span) * inner_w
                clamped_v = max(y_min, min(v, y_max))
                py = inner_b - ((clamped_v - y_min) / max(y_max - y_min, 1e-6)) * inner_h
                coords.append(f"{px:.1f},{py:.1f}")
            if len(coords) > 1:
                parts.append(
                    f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2.2"/>'
                )
            last_x, last_y = coords[-1].split(",")
            parts.append(
                f'<circle cx="{last_x}" cy="{last_y}" r="3.5" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{inner_r:.1f}" y="{y0 + 19:.1f}" text-anchor="end" '
                f'fill="{color}" font-size="11" font-weight="700">{vals[-1]:.1f}</text>'
            )

        parts.append(
            f'<text x="{inner_l:.1f}" y="{inner_b + 16:.1f}" fill="#64748b" font-size="9">step {min_step:.0f}</text>'
        )
        parts.append(
            f'<text x="{inner_r:.1f}" y="{inner_b + 16:.1f}" text-anchor="end" fill="#64748b" font-size="9">step {max_step:.0f}</text>'
        )

    parts.append("</svg>")
    return "\n".join(parts)
