"""Draw the report's architecture figures into paper/figures/.

    python scripts/plot_architecture.py

Produces:
  * paper/figures/model_architecture.pdf  -- decoder overview and one pre-norm block
  * paper/figures/model_shapes.pdf        -- 360M vs. 1.7B architecture comparison
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAPER = Path(__file__).resolve().parent.parent / "paper"

# Match the palette of scripts/plot_training.py and scripts/analyze_data.py.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

BLUE_BG, BLUE_EDGE = "#eef5fd", "#257de0"
ORANGE_BG, ORANGE_EDGE = "#fef3ec", "#f47230"
AQUA_BG, AQUA_EDGE = "#eafaf6", "#00b894"
NEUTRAL_BG, NEUTRAL_EDGE = "#f7f7f7", "#888888"
PANEL_BG, PANEL_EDGE = "#fafafa", "#d4d4d4"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 8.5,
        "text.color": INK,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "pdf.fonttype": 42,
    }
)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    sublabel: str = "",
    fc: str = NEUTRAL_BG,
    ec: str = NEUTRAL_EDGE,
    lw: float = 0.9,
    fontsize: float = 8.0,
    subsize: float = 6.7,
    bold: bool = False,
    radius: float = 0.14,
    zorder: int = 3,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx, cy = x + w / 2, y + h / 2
    weight = "bold" if bold else "normal"
    if sublabel:
        ax.text(
            cx,
            cy + h * 0.17,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color=INK,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            cy - h * 0.21,
            sublabel,
            ha="center",
            va="center",
            fontsize=subsize,
            color=MUTED,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            cy,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color=INK,
            zorder=zorder + 1,
        )


def draw_arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = INK,
    lw: float = 0.95,
    rad: float = 0.0,
    style: str = "-|>",
    ls: str = "-",
    ms: float = 7.2,
    zorder: int = 4,
) -> None:
    arrow = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=zorder,
    )
    ax.add_patch(arrow)


def draw_op(ax, cx: float, cy: float, symbol: str, r: float = 0.21, ec: str = INK) -> None:
    circle = plt.Circle((cx, cy), r, facecolor="white", edgecolor=ec, linewidth=1.0, zorder=5)
    ax.add_patch(circle)
    ax.text(
        cx,
        cy - 0.01,
        symbol,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=INK,
        zorder=6,
    )


def figure_architecture(path: Path) -> None:
    """Two-panel schematic: full Llama decoder (left) and one pre-norm block (right)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.65))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 9.3)
    ax.axis("off")

    # --- Panel headers ----------------------------------------------------------
    ax.text(0.25, 9.02, "Full decoder", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(
        4.65,
        9.02,
        "Inside one pre-norm block (repeated L times)",
        fontsize=9.2,
        fontweight="bold",
        color=INK,
    )

    # Vertical subtle divider between panels
    ax.plot([4.35, 4.35], [0.35, 8.80], color=GRID, linewidth=0.9, zorder=1)

    # === LEFT PANEL: FULL DECODER (bottom -> top) ===============================
    lx, lw = 0.40, 2.75
    cx = lx + lw / 2

    ax.text(cx, 0.50, "Input token IDs  (B, T)", ha="center", va="center", fontsize=7.6, color=MUTED)
    draw_arrow(ax, (cx, 0.76), (cx, 1.20))

    draw_box(
        ax,
        lx,
        1.22,
        lw,
        0.96,
        "Token Embedding",
        "embed_tokens  (V × D)",
        fc=BLUE_BG,
        ec=BLUE_EDGE,
        bold=True,
    )
    draw_arrow(ax, (cx, 2.20), (cx, 2.86))
    ax.text(cx + 0.12, 2.53, "(B, T, D)", ha="left", va="center", fontsize=6.8, color=MUTED)

    # Stack of L blocks (shadow cards to suggest repetition)
    for dx, dy in [(0.14, 0.14), (0.07, 0.07)]:
        ax.add_patch(
            FancyBboxPatch(
                (lx + dx, 2.90 + dy),
                lw,
                1.78,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor="#f2f2f2",
                edgecolor="#cccccc",
                linewidth=0.8,
                zorder=2,
            )
        )
    draw_box(
        ax,
        lx,
        2.90,
        lw,
        1.78,
        "Transformer Block",
        "× L pre-norm layers\n(32 for 360M, 24 for 1.7B)",
        fc="white",
        ec=INK,
        lw=1.1,
        bold=True,
    )
    draw_arrow(ax, (cx, 4.86), (cx, 5.48))

    draw_box(
        ax,
        lx,
        5.50,
        lw,
        0.78,
        "Final RMSNorm",
        "computed in float32",
        fc=NEUTRAL_BG,
        ec=NEUTRAL_EDGE,
    )
    draw_arrow(ax, (cx, 6.30), (cx, 6.84))

    draw_box(
        ax,
        lx,
        6.86,
        lw,
        0.96,
        "Output Projection",
        "lm_head  (D × V, no bias)",
        fc=BLUE_BG,
        ec=BLUE_EDGE,
        bold=True,
    )
    draw_arrow(ax, (cx, 7.84), (cx, 8.32))
    ax.text(
        cx, 8.54, "Next-token logits  (B, T, V)", ha="center", va="center", fontsize=7.6, color=MUTED
    )

    # Weight tying connector along right side of left panel
    tx = lx + lw + 0.44
    ax.plot(
        [lx + lw + 0.04, tx, tx, lx + lw + 0.04],
        [1.70, 1.70, 7.34, 7.34],
        color=BLUE,
        lw=1.0,
        ls="--",
        zorder=4,
    )
    draw_arrow(ax, (lx + lw + 0.22, 1.70), (lx + lw + 0.04, 1.70), color=BLUE, lw=1.0, ms=6.2)
    draw_arrow(ax, (lx + lw + 0.22, 7.34), (lx + lw + 0.04, 7.34), color=BLUE, lw=1.0, ms=6.2)
    ax.text(
        tx + 0.11,
        4.52,
        "Tied weights",
        ha="left",
        va="center",
        rotation=90,
        fontsize=7.2,
        fontweight="bold",
        color=BLUE,
    )

    # Dashed callout lines from Transformer Block to right panel
    ax.plot([lx + lw + 0.16, 4.65], [4.82, 8.72], color="#bbbbbb", lw=0.75, ls=":", zorder=1)
    ax.plot([lx + lw + 0.02, 4.65], [2.90, 0.45], color="#bbbbbb", lw=0.75, ls=":", zorder=1)

    # === RIGHT PANEL: ONE PRE-NORM BLOCK (bottom -> top) ========================
    ax.add_patch(
        FancyBboxPatch(
            (4.65, 0.45),
            8.15,
            8.30,
            boxstyle="round,pad=0.02,rounding_size=0.18",
            facecolor=PANEL_BG,
            edgecolor=PANEL_EDGE,
            linewidth=0.9,
            zorder=1,
        )
    )

    # Residual stream spine on left inside right panel
    rx = 5.25
    ax.text(rx + 0.25, 0.18, "Residual stream x", ha="center", va="center", fontsize=7.3, color=MUTED)

    y_entry = 0.56
    y_split1 = 0.80
    y_add1 = 4.44
    y_split2 = 5.02
    y_add2 = 8.16
    y_exit = 8.70

    ax.plot([rx, rx], [y_entry, y_add1 - 0.21], color=INK, lw=1.25, zorder=3)
    draw_arrow(ax, (rx, y_add1 - 0.45), (rx, y_add1 - 0.21), lw=1.25, ms=6.8)
    draw_op(ax, rx, y_add1, "+")
    ax.plot([rx, rx], [y_add1 + 0.21, y_add2 - 0.21], color=INK, lw=1.25, zorder=3)
    draw_arrow(ax, (rx, y_add2 - 0.45), (rx, y_add2 - 0.21), lw=1.25, ms=6.8)
    draw_op(ax, rx, y_add2, "+")
    draw_arrow(ax, (rx, y_add2 + 0.21), (rx, y_exit), lw=1.25, ms=7.2)
    ax.text(rx - 0.15, 2.62, "skip", ha="right", va="center", rotation=90, fontsize=6.7, color=MUTED)
    ax.text(rx - 0.15, 6.59, "skip", ha="right", va="center", rotation=90, fontsize=6.7, color=MUTED)

    # --- SUBLAYER 1: CAUSAL GQA ATTENTION (bottom half) -------------------------
    ax.add_patch(
        FancyBboxPatch(
            (5.85, 0.68),
            6.75,
            4.16,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="white",
            edgecolor="#d8e7fa",
            linewidth=0.9,
            zorder=2,
        )
    )
    ax.text(
        12.46,
        0.86,
        "Attention sublayer",
        ha="right",
        va="center",
        fontsize=6.9,
        color=BLUE,
        fontweight="bold",
    )

    # Center attention column at ax_mid = 8.80
    ax_mid = 8.80
    qx, kx, vx = 6.80, 8.80, 10.80

    # Branch off residual spine into RMSNorm1
    ax.plot([rx, ax_mid], [y_split1, y_split1], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, (ax_mid, y_split1), (ax_mid, 1.04), lw=0.95, ms=6.2)

    draw_box(ax, ax_mid - 1.25, 1.06, 2.50, 0.46, "RMSNorm", fc=NEUTRAL_BG, ec=NEUTRAL_EDGE, fontsize=7.6)

    # Fan out symmetrically to Q, K, V projections
    y_fan = 1.66
    ax.plot([ax_mid, ax_mid], [1.53, y_fan], color=INK, lw=0.9, zorder=3)
    ax.plot([qx, vx], [y_fan, y_fan], color=INK, lw=0.9, zorder=3)
    for px in (qx, kx, vx):
        draw_arrow(ax, (px, y_fan), (px, 1.82), lw=0.9, ms=5.8)

    draw_box(ax, qx - 0.66, 1.84, 1.32, 0.52, "Q proj", "H heads", fc=BLUE_BG, ec=BLUE_EDGE, fontsize=7.4, subsize=6.3)
    draw_box(ax, kx - 0.66, 1.84, 1.32, 0.52, "K proj", "G heads", fc=BLUE_BG, ec=BLUE_EDGE, fontsize=7.4, subsize=6.3)
    draw_box(ax, vx - 0.66, 1.84, 1.32, 0.52, "V proj", "G heads", fc=BLUE_BG, ec=BLUE_EDGE, fontsize=7.4, subsize=6.3)

    # RoPE on Q and K only; V bypasses RoPE
    draw_arrow(ax, (qx, 2.38), (qx, 2.58), lw=0.9, ms=5.8)
    draw_arrow(ax, (kx, 2.38), (kx, 2.58), lw=0.9, ms=5.8)
    draw_box(ax, qx - 0.52, 2.60, 1.04, 0.36, "RoPE", fc=AQUA_BG, ec=AQUA_EDGE, fontsize=7.2, radius=0.10)
    draw_box(ax, kx - 0.52, 2.60, 1.04, 0.36, "RoPE", fc=AQUA_BG, ec=AQUA_EDGE, fontsize=7.2, radius=0.10)
    ax.text(vx + 0.12, 2.78, "no RoPE", ha="left", va="center", fontsize=6.4, color=MUTED, style="italic")

    # Arrows into Causal SDPA
    draw_arrow(ax, (qx, 2.98), (qx, 3.20), lw=0.9, ms=5.8)
    draw_arrow(ax, (kx, 2.98), (kx, 3.20), lw=0.9, ms=5.8)
    draw_arrow(ax, (vx, 2.38), (vx, 3.20), lw=0.9, ms=5.8)

    draw_box(
        ax,
        6.08,
        3.22,
        5.55,
        0.58,
        "Causal Self-Attention (SDPA)",
        "repeat K, V if H > G (360M: 5 → 15)  ·  head dim d = 64",
        fc=BLUE_BG,
        ec=BLUE_EDGE,
        fontsize=7.6,
        subsize=6.3,
        bold=True,
    )

    # o_proj sits cleanly inside the attention sublayer, aligned with y_add1
    draw_arrow(ax, (ax_mid, 3.82), (ax_mid, 4.10), lw=0.9, ms=5.8)
    draw_box(
        ax,
        ax_mid - 2.10,
        4.12,
        4.20,
        0.64,
        "Output proj  (o_proj)",
        r"depth-scaled init: $\sigma = 0.02 / \sqrt{2L}$",
        fc=ORANGE_BG,
        ec=ORANGE_EDGE,
        fontsize=7.5,
        subsize=6.4,
        bold=True,
    )
    draw_arrow(ax, (ax_mid - 2.12, y_add1), (rx + 0.22, y_add1), lw=1.0, ms=6.8)

    # --- SUBLAYER 2: SwiGLU MLP (top half) --------------------------------------
    ax.add_patch(
        FancyBboxPatch(
            (5.85, 5.10),
            6.75,
            3.50,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            facecolor="white",
            edgecolor="#d5f2ea",
            linewidth=0.9,
            zorder=2,
        )
    )
    ax.text(
        12.46,
        5.28,
        "SwiGLU MLP sublayer",
        ha="right",
        va="center",
        fontsize=6.9,
        color=AQUA,
        fontweight="bold",
    )

    mx = 8.80
    gx, ux = 7.20, 10.40

    # Branch off residual spine into RMSNorm2
    ax.plot([rx, mx], [y_split2, y_split2], color=INK, lw=0.95, zorder=3)
    draw_arrow(ax, (mx, y_split2), (mx, 5.44), lw=0.95, ms=6.2)

    draw_box(ax, mx - 1.25, 5.46, 2.50, 0.46, "RMSNorm", fc=NEUTRAL_BG, ec=NEUTRAL_EDGE, fontsize=7.6)

    # Split into gate_proj -> SiLU and up_proj
    y_mfan = 6.06
    ax.plot([mx, mx], [5.93, y_mfan], color=INK, lw=0.9, zorder=3)
    ax.plot([gx, ux], [y_mfan, y_mfan], color=INK, lw=0.9, zorder=3)
    draw_arrow(ax, (gx, y_mfan), (gx, 6.22), lw=0.9, ms=5.8)
    draw_arrow(ax, (ux, y_mfan), (ux, 6.22), lw=0.9, ms=5.8)

    draw_box(ax, gx - 1.05, 6.24, 2.10, 0.48, "gate_proj  (D → M)", fc=AQUA_BG, ec=AQUA_EDGE, fontsize=7.3)
    draw_box(ax, ux - 1.05, 6.24, 2.10, 0.48, "up_proj  (D → M)", fc=AQUA_BG, ec=AQUA_EDGE, fontsize=7.3)

    # SiLU on gate branch
    draw_arrow(ax, (gx, 6.74), (gx, 6.94), lw=0.9, ms=5.8)
    draw_box(ax, gx - 0.62, 6.96, 1.24, 0.38, "SiLU", fc="white", ec=AQUA_EDGE, fontsize=7.3, radius=0.10)

    # Elementwise multiply (⊙)
    mul_x, mul_y = mx, 7.15
    draw_op(ax, mul_x, mul_y, "⊙", r=0.20, ec=AQUA_EDGE)
    draw_arrow(ax, (gx + 0.64, mul_y), (mul_x - 0.21, mul_y), lw=0.9, ms=5.8)
    ax.plot([ux, ux], [6.74, mul_y], color=INK, lw=0.9, zorder=3)
    draw_arrow(ax, (ux, mul_y), (mul_x + 0.21, mul_y), lw=0.9, ms=5.8)

    # down_proj sits cleanly inside the MLP sublayer, aligned with y_add2
    draw_arrow(ax, (mul_x, mul_y + 0.21), (mul_x, 7.82), lw=0.9, ms=5.8)
    draw_box(
        ax,
        mx - 2.15,
        7.84,
        4.30,
        0.64,
        "Down proj  (down_proj, M → D)",
        r"depth-scaled init: $\sigma = 0.02 / \sqrt{2L}$",
        fc=ORANGE_BG,
        ec=ORANGE_EDGE,
        fontsize=7.5,
        subsize=6.4,
        bold=True,
    )
    draw_arrow(ax, (mx - 2.17, y_add2), (rx + 0.22, y_add2), lw=1.0, ms=6.8)

    fig.tight_layout(pad=0.22)
    fig.savefig(path)
    plt.close(fig)


def figure_shapes(path: Path) -> None:
    """Visual comparison of the 360M and 1.7B model shapes and parameter budgets."""
    fig, (ax_geo, ax_bar) = plt.subplots(
        1, 2, figsize=(6.5, 2.85), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # === LEFT: DEPTH x WIDTH & ATTENTION HEAD GEOMETRY ==========================
    ax_geo.set_xlim(-0.15, 7.25)
    ax_geo.set_ylim(0.0, 4.75)
    ax_geo.axis("off")
    ax_geo.set_title("Depth, width and attention heads", loc="left", fontsize=8.8, color=INK, pad=6)

    # Draw proportional block stacks: height ~ L (32 vs 24), width ~ D (960 vs 2048)
    specs = [
        {
            "name": "360M",
            "sub": "SmolLM2-360M shape",
            "cx": 1.45,
            "w": 1.08,  # proportional to 960
            "h": 1.92,  # proportional to 32
            "layers": 32,
            "color": ORANGE,
            "bg": ORANGE_BG,
            "dims": "M = 2,560 · RoPE 100k",
            "attn": "GQA: 15 Q / 5 KV (3:1)",
            "q": 15,
        },
        {
            "name": "1.7B",
            "sub": "SmolLM2-1.7B shape",
            "cx": 5.30,
            "w": 2.30,  # proportional to 2048 (2.13x wider)
            "h": 1.44,  # proportional to 24 (0.75x as tall)
            "layers": 24,
            "color": BLUE,
            "bg": BLUE_BG,
            "dims": "M = 8,192 · RoPE 130k",
            "attn": "MHA: 32 Q / 32 KV (1:1)",
            "q": 32,
        },
    ]

    base_y = 2.02
    for s in specs:
        cx_s, w, h = s["cx"], s["w"], s["h"]
        x = cx_s - w / 2

        # Stack silhouette
        ax_geo.add_patch(
            FancyBboxPatch(
                (x, base_y),
                w,
                h,
                boxstyle="round,pad=0.01,rounding_size=0.06",
                facecolor=s["bg"],
                edgecolor=s["color"],
                linewidth=1.1,
                zorder=2,
            )
        )
        # Layer stripes (4 layers per band: 8 bands for 32 layers, 6 for 24)
        n_stripes = s["layers"] // 4
        for i in range(1, n_stripes):
            yy = base_y + h * i / n_stripes
            ax_geo.plot([x + 0.03, x + w - 0.03], [yy, yy], color=s["color"], lw=0.45, alpha=0.35, zorder=3)

        # Model title above stack
        ax_geo.text(
            cx_s,
            4.50,
            s["name"],
            ha="center",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color=s["color"],
        )
        ax_geo.text(cx_s, 4.18, s["sub"], ha="center", va="center", fontsize=6.6, color=MUTED)

        # Compact L / D labels directly on the stack edges
        ax_geo.text(
            cx_s,
            base_y + h / 2,
            f"L={s['layers']}\nD={960 if s['q'] == 15 else 2048:,}",
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color=INK,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.80, "pad": 1.6},
            zorder=4,
        )

        # Dimensions and attention spec cleanly below stack
        ax_geo.text(cx_s, 1.58, s["dims"], ha="center", va="center", fontsize=6.6, color=INK)
        ax_geo.text(cx_s, 1.18, s["attn"], ha="center", va="center", fontsize=6.6, color=MUTED)

        # Attention head mini-diagram
        bar_w = 2.35
        bx0 = cx_s - bar_w / 2 + 0.14
        if s["q"] == 15:
            cell = bar_w / 17.5
            for i in range(15):
                group = i // 3
                cx_box = bx0 + (i + group * 0.6) * cell
                ax_geo.add_patch(
                    plt.Rectangle((cx_box, 0.72), cell * 0.78, 0.15, facecolor=ORANGE, edgecolor="none", alpha=0.85)
                )
            for g in range(5):
                cx0 = bx0 + (g * 3 + g * 0.6) * cell
                gw = 2.78 * cell
                ax_geo.add_patch(
                    plt.Rectangle((cx0, 0.44), gw, 0.15, facecolor=ORANGE_BG, edgecolor=ORANGE, lw=0.75)
                )
        else:
            cell = bar_w / 32.0
            for i in range(32):
                cx_box = bx0 + i * cell
                ax_geo.add_patch(
                    plt.Rectangle((cx_box, 0.72), cell * 0.70, 0.15, facecolor=BLUE, edgecolor="none", alpha=0.85)
                )
                ax_geo.add_patch(
                    plt.Rectangle((cx_box, 0.44), cell * 0.70, 0.15, facecolor=BLUE_BG, edgecolor=BLUE, lw=0.55)
                )
        ax_geo.text(bx0 - 0.08, 0.795, "Q", ha="right", va="center", fontsize=6.2, color=MUTED)
        ax_geo.text(bx0 - 0.08, 0.515, "KV", ha="right", va="center", fontsize=6.2, color=MUTED)

    ax_geo.text(
        3.55,
        0.12,
        "Rectangles to scale in depth (L) and width (D); head dim d = 64 in both.",
        ha="center",
        va="center",
        fontsize=6.4,
        color=MUTED,
    )

    # === RIGHT: PARAMETER BREAKDOWN (exact counts from model.py) ================
    # 360M: emb 47.19M (13.0%), attn 78.64M (21.7%), mlp 235.93M (65.2%), norms 0.06M (0.02%)
    # 1.7B: emb 100.66M (5.9%), attn 402.65M (23.5%), mlp 1207.96M (70.6%), norms 0.10M (0.01%)
    models = ["1.7B\n(1.71B)", "360M\n(362M)"]
    emb_pct = [100.663296 / 1711.376384 * 100, 47.185920 / 361.821120 * 100]
    attn_pct = [402.653184 / 1711.376384 * 100, 78.643200 / 361.821120 * 100]
    mlp_pct = [1207.959552 / 1711.376384 * 100, 235.929600 / 361.821120 * 100]

    y = [0, 1]
    bar_h = 0.46
    ax_bar.barh(y, emb_pct, height=bar_h, color=ORANGE, label="Embedding")
    ax_bar.barh(y, attn_pct, left=emb_pct, height=bar_h, color=BLUE, label="Attention")
    left_mlp = [e + a for e, a in zip(emb_pct, attn_pct, strict=True)]
    ax_bar.barh(y, mlp_pct, left=left_mlp, height=bar_h, color=AQUA, label="SwiGLU MLP")

    # Label shares; place narrow 5.9% callout cleanly above the 1.7B orange segment
    ax_bar.text(emb_pct[1] / 2, y[1], "13.0%", ha="center", va="center", color="white", fontsize=6.2, fontweight="bold")
    ax_bar.text(1.5, y[0] + 0.30, "5.9%", ha="left", va="bottom", color=ORANGE, fontsize=6.7, fontweight="bold")
    for i in range(2):
        ax_bar.text(
            emb_pct[i] + attn_pct[i] / 2,
            y[i],
            f"{attn_pct[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=7.0,
            fontweight="bold",
        )
        ax_bar.text(
            left_mlp[i] + mlp_pct[i] / 2,
            y[i],
            f"{mlp_pct[i]:.1f}%",
            ha="center",
            va="center",
            color="white",
            fontsize=7.0,
            fontweight="bold",
        )

    ax_bar.set_yticks(y, models)
    ax_bar.set_xlim(0, 100)
    ax_bar.set_ylim(-0.55, 1.82)
    ax_bar.set_xlabel("Share of total parameters (%)", fontsize=7.6)
    ax_bar.set_title("Parameter share by component", loc="left", fontsize=8.8, color=INK, pad=6)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", color=GRID, linewidth=0.6)
    ax_bar.set_axisbelow(True)
    ax_bar.tick_params(labelsize=7.5)
    ax_bar.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 1.03),
        ncol=3,
        frameon=False,
        fontsize=6.6,
        handlelength=0.9,
        columnspacing=0.9,
        labelcolor=INK,
    )

    fig.tight_layout(pad=0.35)
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    figures = PAPER / "figures"
    figure_architecture(figures / "model_architecture.pdf")
    figure_shapes(figures / "model_shapes.pdf")
