#!/usr/bin/env python3
"""Generate publication-grade light & dark PNG charts for README.md.

Usage:
    python3 tools/docs/make_charts.py

Outputs light and dark 200-DPI PNGs into docs/charts/ for GitHub <picture> embedding:
    - multi_stream_scaling-{light,dark}.png   (Performance 140W: 1 vs 4 vs 8 concurrent streams)
    - low_power_70w-{light,dark}.png          (Low Power 70W: 8-family scaling, % of 140W retained & J/tok)
    - depth_scaling-{light,dark}.png          (prompt processing & plain decode vs context depth)
    - session_speed-{light,dark}.png          (single-stream real coding session replay + DFlash2 markers)
    - quality_eval-{light,dark}.png           (HumanEval-164, GSM8K-100, Agent-Tool-20)
    - dflash2_scaling-{light,dark}.png        (Qwen4 DFlash2 vs inline MTP S=1..16 + draft latency L=1..16)
    - blackwell_scaling-{light,dark}.png      (NVIDIA Blackwell 1x/2x RTX 5090 multi-stream + v0.38.6 speedups)
    - blackwell_depth-{light,dark}.png        (NVIDIA Blackwell 4K -> 1M prompt processing & plain decode vs depth)
    - blackwell_session-{light,dark}.png      (NVIDIA Blackwell coding session replay)
"""
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-osmos")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import matplotlib.ticker as ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "charts"

THEMES = {
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F8FAFC",
        "fg": "#1F2328",
        "muted": "#57606A",
        "grid": "#E2E8F0",
        "spine": "#CBD5E1",
        "s1": "#3B82F6",       # Blue
        "s4": "#10B981",       # Emerald
        "s8": "#F59E0B",       # Amber
        "he": "#2563EB",       # Royal Blue
        "gsm": "#059669",      # Emerald
        "tool": "#D97706",     # Amber
        "models": {
            "osmos1.7b-q4": "#9333EA", # Vivid Violet (osmos1.7b Q4_0-QAT)
            "osmos1.7b-q8": "#6D28D9", # Deep Violet (osmos1.7b Q8_0)
            "osmos1.7b":  "#7C3AED",  # Violet
            "MiniCPM5":   "#DC2626",  # Crimson Red
            "MiniCPM5-int4": "#EF4444", # Bright Scarlet (MiniCPM5 --int4 W4A4)
            "Qwen4-GSQ":  "#0891B2",  # Vivid Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#B45309",  # Rich Gold/Amber
            "osmos35b":   "#16A34A",  # Vivid Emerald-Green (osmos35b Q2_0-QAT)
            "Qwen4-FP8":  "#0D9488",  # Deep Teal (lossless FP8)
            "Qwen4-FP8-int4": "#14B8A6", # Vivid Turquoise (Qwen4-FP8 --int4 W4A4)
            "NemoChonk-int4": "#2563EB", # Electric Royal Blue (NemoChonk-Nano 95B --int4 W4A4)
            "NemoChonk-Q1": "#0EA5E9", # Bright Cerulean (NemoChonk-Nano 95B IQ1_M single-5090)
            "NemoChonk-Q5": "#0284C7", # Vivid Sky-Blue (NemoChonk-Nano 95B + Q5_K/Q5_KR overlay)
            "NemoChonk-Q8": "#0369A1", # Deep Cerulean (NemoChonk-Nano 95B + Q8_0 overlay)
            "NemoChonk":    "#4338CA", # Deep Royal Indigo (NemoChonk-Nano 95B lossless)
            "NemoFlash-Q5": "#1D4ED8", # Royal Cobalt (NemoChonk-Flash 422B + Q5_K/Q5_KR overlay)
            "Muse-Glimmer": "#0F766E", # Rich Pine-Teal (Muse-Glimmer-1.5 30B dense W4A8)
            "Muse-int4":  "#059669",  # Emerald-Teal (Muse-Glimmer-1.5 --int4 W4A4+FQ4)
            "Ink2-Mini":  "#0284C7",  # Sky Blue
            "Qwen3.8":    "#059669",  # Emerald
            "DS-GSQ":     "#D97706",  # Warm Amber (DeepSeek GSQ-RCO Coder)
            "DS-1214-s":  "#E11D48",  # Vivid Rose-Crimson (DeepSeek-1214-s 128 GB flagship)
            "DS-1214-UD": "#BE185D",  # Deep Magenta (Unsloth DeepSeek-1214 UD-IQ1_M)
            "DS-1214":    "#9F1239",  # Deep Crimson (DeepSeek-1214 Q2-floor)
            "DS-1214-Q2XL": "#7C2D12", # Deep Rust-Umber (Unsloth DeepSeek-1214 UD-Q2_K_XL)
            "DeepSeek":   "#EA580C",  # Orange (DeepSeek-1017)
            "Hy4-flash":  "#DB2777",  # Rose
            "Hy4.1-flash": "#DB2777", # Vivid Rose (Hy4.1-flash 180B lossless INT4)
            "Ink2-Small": "#4F46E5",  # Indigo
            "DS-Lossless": "#9333EA", # Royal Purple (502 GB Lossless DeepSeek-1214)
        },
    },
    "dark": {
        "bg": "#0D1117",
        "panel": "#131922",
        "fg": "#E6EDF3",
        "muted": "#8B949E",
        "grid": "#242C38",
        "spine": "#30363D",
        "s1": "#60A5FA",       # Bright Blue
        "s4": "#34D399",       # Bright Emerald
        "s8": "#FBBF24",       # Bright Amber
        "he": "#60A5FA",
        "gsm": "#34D399",
        "tool": "#FBBF24",
        "models": {
            "osmos1.7b-q4": "#E879F9", # Bright Orchid-Violet (osmos1.7b Q4_0-QAT)
            "osmos1.7b-q8": "#A78BFA", # Soft Violet (osmos1.7b Q8_0)
            "osmos1.7b":  "#C084FC",  # Soft Violet
            "MiniCPM5":   "#F87171",  # Bright Coral Red
            "MiniCPM5-int4": "#FB923C", # Vivid Orange-Coral (MiniCPM5 --int4 W4A4)
            "Qwen4-GSQ":  "#22D3EE",  # Bright Cyan (GSQ-RCO)
            "Qwen4-Q4":   "#FACC15",  # Bright Gold
            "osmos35b":   "#4ADE80",  # Bright Green (osmos35b Q2_0-QAT)
            "Qwen4-FP8":  "#2DD4BF",  # Bright Teal (lossless FP8)
            "Qwen4-FP8-int4": "#5EEAD4", # Luminous Aqua (Qwen4-FP8 --int4 W4A4)
            "NemoChonk-int4": "#60A5FA", # Luminous Blue (NemoChonk-Nano 95B --int4 W4A4)
            "NemoChonk-Q1": "#38BDF8", # Electric Sky-Blue (NemoChonk-Nano 95B IQ1_M single-5090)
            "NemoChonk-Q5": "#7DD3FC", # Bright Ice-Sky (NemoChonk-Nano 95B + Q5_K/Q5_KR overlay)
            "NemoChonk-Q8": "#38BDF8", # Vivid Cerulean (NemoChonk-Nano 95B + Q8_0 overlay)
            "NemoChonk":    "#818CF8", # Vivid Indigo (NemoChonk-Nano 95B lossless)
            "NemoFlash-Q5": "#3B82F6", # Royal Cobalt (NemoChonk-Flash 422B + Q5_K/Q5_KR overlay)
            "Muse-Glimmer": "#14B8A6", # Bright Pine-Teal (Muse-Glimmer-1.5 30B dense W4A8)
            "Muse-int4":  "#34D399",  # Bright Emerald (Muse-Glimmer-1.5 --int4 W4A4+FQ4)
            "Ink2-Mini":  "#0EA5E9",  # Sky Cyan
            "Qwen3.8":    "#34D399",  # Mint Emerald
            "DS-GSQ":     "#F59E0B",  # Bright Amber (DeepSeek GSQ-RCO Coder)
            "DS-1214-s":  "#FB7185",  # Bright Rose-Coral (DeepSeek-1214-s 128 GB flagship)
            "DS-1214-UD": "#E879F9",  # Bright Fuchsia (Unsloth DeepSeek-1214 UD-IQ1_M)
            "DS-1214":    "#F43F5E",  # Vivid Rose (DeepSeek-1214 Q2-floor)
            "DS-1214-Q2XL": "#FDBA74", # Warm Peach-Amber (Unsloth DeepSeek-1214 UD-Q2_K_XL)
            "DeepSeek":   "#FB923C",  # Bright Orange (DeepSeek-1017)
            "Hy4-flash":  "#F472B6",  # Bright Rose
            "Hy4.1-flash": "#F472B6", # Bright Rose (Hy4.1-flash 180B lossless INT4)
            "Ink2-Small": "#818CF8",  # Soft Indigo
            "DS-Lossless": "#A855F7", # Bright Purple (502 GB Lossless DeepSeek-1214)
        },
    },
}


def setup_rc(t):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans"],
        "axes.edgecolor": t["spine"],
        "axes.facecolor": t["panel"],
        "figure.facecolor": t["bg"],
        "text.color": t["fg"],
        "axes.labelcolor": t["fg"],
        "xtick.color": t["fg"],
        "ytick.color": t["muted"],
        "grid.color": t["grid"],
        "grid.linewidth": 0.8,
        "axes.linewidth": 0.9,
    })


def style_ax(ax, t, grid_axis="y"):
    ax.set_facecolor(t["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(t["spine"])
    ax.spines["bottom"].set_color(t["spine"])
    ax.grid(axis=grid_axis, linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Chart 1: Multi-Stream Decode Scaling (1 vs 4 vs 8 concurrent streams)
# ---------------------------------------------------------------------------
def make_multi_stream(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(30.0, 5.8), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[19.2, 2.2], wspace=0.075)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # MoE & dense flagship models incl. opt-in --int4 W4A4 (drafted decode_bench.py, bit-exact across 1/4/8 streams)
    labels_f = [
        "MiniCPM5\n--int4 · 15B",
        "Qwen4-GSQ\n35B GSQ · 32K",
        "osmos35b\n35B QAT · 32K",
        "Qwen4-FP8\n--int4 · 35B",
        "Qwen4-Q4\n35B Q4 · 32K",
        "MiniCPM5\n15B Q8 · 32K",
        "Qwen4-FP8\n35B FP8 · 32K*",
        "Muse-Glimmer\n30B Dense*",
        "NemoChonk Q8\n95B · 32K",
        "NemoChonk Q1\n95B Q8 · 32K",
        "Muse-Glimmer\n--int4 · 30B*",
        "NemoChonk\n--int4 · 95B*",
        "NemoChonk\n95B Lossless",
        "Ink2-Mini\n26B · 1M",
        "DS-1214-s Q5\n768B · 32K",
        "Hy4.1-flash\n180B INT4*",
        "DS-1214-UD\n768B · 32K",
        "DS-1214\n768B Q2 · 32K",
        "DS-1214 Q2XL\n200GB · 32K*",
        "Ink2-Small\n512K q8*",
        "DS-1214\n502GB Lossless*",
        "Nemo-Flash Q5\n422B Q5_KR*",
    ]
    is_int4_f = ["--int4" in lb for lb in labels_f]
    s1_f = [131.5, 145.5, 100.2,  87.1, 100.5,  98.1,  74.0,  60.8,  57.4,  81.6,  26.0,  54.9,  57.6,  35.9, 32.0, 38.9, 27.6, 20.8, 16.0, 13.6,  8.3,  9.6]
    s4_f = [322.0, 272.8, 246.0, 226.1, 219.6, 204.9, 182.5, 219.6, 136.9, 143.5,  97.9, 115.5, 115.0, 106.5, 60.0, 62.9, 48.8, 41.6, 30.9, 28.9, 12.4, 11.6]
    s8_f = [410.5, 355.3, 328.9, 324.3, 295.3, 277.8, 272.9, 264.2, 185.1, 174.4, 159.8, 154.0, 151.4, 138.0, 78.8, 67.7, 65.4, 55.4, 31.2, 24.7,  8.2,  0.0]

    x = np.arange(len(labels_f))
    w = 0.26
    b1 = ax1.bar(x - w, s1_f, width=w, color=t["s1"], label="1 stream", zorder=3, edgecolor="none")
    b4 = ax1.bar(x,     s4_f, width=w, color=t["s4"], label="4 streams", zorder=3, edgecolor="none")
    b8 = ax1.bar(x + w, s8_f, width=w, color=t["s8"], label="8 streams", zorder=3, edgecolor="none")
    for bars in (b1, b4, b8):
        for bar, flag in zip(bars, is_int4_f):
            if flag:
                bar.set_hatch("///")
                bar.set_edgecolor(t["bg"])
                bar.set_linewidth(0.5)

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_f, fontsize=7.5, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=10, fontweight="semibold", labelpad=8)
    ax1.set_ylim(0, 462)
    ax1.set_title("MoE & Dense Flagship Models (Speculative Drafted · Hatched = Opt-In --int4 W4A4)", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            if h <= 0:
                continue
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 4.0,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=6.7, fontweight="semibold", color=t["fg"],
            )

    # Compact helpers (osmos1.7b-q4 v0.39.2 & osmos1.7b-q8 plain decode_bench.py)
    x2 = np.array([0.0, 1.0])
    w2 = 0.255
    c1 = ax2.bar(x2 - w2, [165.7, 106.9], width=w2, color=t["s1"], zorder=3)
    c4 = ax2.bar(x2,      [598.0, 374.5], width=w2, color=t["s4"], zorder=3)
    c8 = ax2.bar(x2 + w2, [772.4, 617.0], width=w2, color=t["s8"], zorder=3)

    style_ax(ax2, t, "y")
    ax2.set_xticks([0.0, 1.0])
    ax2.set_xticklabels(["osmos1.7b-q4\n1.7B · plain", "osmos1.7b-q8\n1.7B · plain"], fontsize=8.8, fontweight="medium")
    ax2.set_xlim(-0.55, 1.55)
    ax2.set_ylim(0, 845)
    ax2.set_title("Compact Helpers", fontsize=10.5, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (c1, c4, c8):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 10,
                f"{h:.0f}", ha="center", va="bottom",
                fontsize=7.8, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Performance (140W) — Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=t["s1"], edgecolor="none", label="1 stream"),
            Patch(facecolor=t["s4"], edgecolor="none", label="4 streams"),
            Patch(facecolor=t["s8"], edgecolor="none", label="8 streams"),
            Patch(facecolor=t["muted"], edgecolor=t["bg"], hatch="///", label="Opt-in --int4 W4A4"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.915),
        ncol=4, frameon=False, fontsize=9.6, handlelength=1.5, columnspacing=1.8,
    )
    fig.text(
        0.5, 0.015,
        "AMD Strix Halo 128 GB (performance 140W) · osmos v0.39.2 (MiniCPM5, NemoChonk Q8, Ink2-Mini, DS-1214-s Q5, osmos1.7b-q4 updated; historical rows v0.37–v0.38) · decode_bench.py (2K/128, 0 hash diffs)  ·  "
        "*S=16 peaks: Qwen4-FP8 356.2, Muse-Glimmer 306.5, NemoChonk --int4 198.8; Hy4.1-flash: Hy4-tokenized 2K/128; Ink2-Small & DS-1214 Lossless peak at S=4; Nemo-Flash Q5 S=1/2/4",
        ha="center", va="bottom", fontsize=7.1, color=t["muted"],
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.78, bottom=0.145)
    fig.savefig(OUT_DIR / f"multi_stream_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 1b: Low Power (70W power-saver) 8-Family Scaling, Retention & Energy (J/tok)
# ---------------------------------------------------------------------------
def make_low_power_70w(mode):
    t = THEMES[mode]
    setup_rc(t)

    # All 8 model families measured apples-to-apples on the exact same v0.39.2 binary and prompt sets
    # at both power-saver (70W cap) and performance (140W cap), 0 token diffs across modes & profiles.
    # (label, color_key, s1_70, s4_70, s8_70, s1_140, s8_140, w70, w140)
    # Note: Qwen4-FP8 S=4/S=8 use clean post-prefill decode (prompts150/qwen early EOS).
    flagship = [
        ("MiniCPM5\n15B · 50.9W",     "MiniCPM5",     94.22, 202.73, 272.78,  98.07, 277.78, 50.9,  82.3),
        ("NemoChonk Q8\n95B · 44.5W", "NemoChonk-Q8", 55.01, 130.37, 165.26,  57.36, 185.09, 44.5,  74.0),
        ("Qwen4-FP8*\n35B · 46.1W",   "Qwen4-FP8",    55.52, 105.90, 158.40,  55.83, 161.38, 46.1,  77.3),
        ("Ink2-Mini\n26B · 56.0W",    "Ink2-Mini",    35.23, 101.48, 127.84,  35.91, 138.04, 56.0,  95.4),
        ("Muse-Glimmer\n30B · 54.9W", "Muse-Glimmer", 63.89, 119.08, 115.92,  66.97, 151.61, 54.9, 113.3),
        ("DS-1214-s Q5\n768B · 50.7W","DS-1214-s",    31.77,  55.66,  71.30,  31.95,  78.76, 50.7,  91.0),
        ("Hy4.1-flash\n180B · 48.8W", "Hy4.1-flash",  24.16,  59.24,  57.46,  24.87,  62.30, 48.8,  84.6),
    ]
    helper = ("osmos1.7b-q4\n1.7B · 59.5W", "osmos1.7b-q4", 169.76, 550.12, 712.53, 176.43, 758.45, 59.5, 104.2)
    all8 = flagship + [helper]

    fig = plt.figure(figsize=(16.8, 9.6), dpi=200)
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.12, 1.0], hspace=0.40)
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[7.2, 1.45], wspace=0.11)
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.10, 1.0], wspace=0.26)

    ax_main = fig.add_subplot(top_gs[0])
    ax_tiny = fig.add_subplot(top_gs[1])
    ax_ret  = fig.add_subplot(bot_gs[0])
    ax_jtok = fig.add_subplot(bot_gs[1])

    # Top-left: 7 flagship families at 70W (1 vs 4 vs 8 streams, drafted)
    x = np.arange(len(flagship))
    w = 0.255
    b1 = ax_main.bar(x - w, [r[2] for r in flagship], width=w, color=t["s1"], zorder=3)
    b4 = ax_main.bar(x,     [r[3] for r in flagship], width=w, color=t["s4"], zorder=3)
    b8 = ax_main.bar(x + w, [r[4] for r in flagship], width=w, color=t["s8"], zorder=3)

    style_ax(ax_main, t, "y")
    ax_main.set_xticks(x)
    ax_main.set_xticklabels([r[0] for r in flagship], fontsize=8.4, fontweight="medium")
    ax_main.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.6, fontweight="semibold", labelpad=7)
    ax_main.set_ylim(0, 315)
    ax_main.set_title("Low Power (70W) Multi-Stream Decode — Flagship Families (Drafted · Actual Package W)", fontsize=10.3, fontweight="semibold", pad=10, color=t["fg"])

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            ax_main.text(
                bar.get_x() + bar.get_width() / 2, h + 4.0,
                f"{h:.1f}", ha="center", va="bottom",
                fontsize=7.3, fontweight="semibold", color=t["fg"],
            )

    # Top-right: Compact 1.7B helper on its own scale
    x2 = np.array([0.0])
    w2 = 0.24
    c1 = ax_tiny.bar(x2 - w2, [helper[2]], width=w2, color=t["s1"], zorder=3)
    c4 = ax_tiny.bar(x2,      [helper[3]], width=w2, color=t["s4"], zorder=3)
    c8 = ax_tiny.bar(x2 + w2, [helper[4]], width=w2, color=t["s8"], zorder=3)
    style_ax(ax_tiny, t, "y")
    ax_tiny.set_xticks([0.0])
    ax_tiny.set_xticklabels([helper[0]], fontsize=8.4, fontweight="medium")
    ax_tiny.set_xlim(-0.55, 0.55)
    ax_tiny.set_ylim(0, 810)
    ax_tiny.set_title("Compact Helper", fontsize=10.3, fontweight="semibold", pad=10, color=t["fg"])
    for bars in (c1, c4, c8):
        for bar in bars:
            h = bar.get_height()
            ax_tiny.text(
                bar.get_x() + bar.get_width() / 2, h + 12.0,
                f"{h:.0f}", ha="center", va="bottom",
                fontsize=8.0, fontweight="semibold", color=t["fg"],
            )

    # Bottom-left: Speed retained at 70W vs 140W (%) for S=1 and S=8 (sorted by S=8 retention descending)
    ret_rows = []
    for r in all8:
        short = r[0].split("\n")[0]
        r1 = r[2] / r[5] * 100.0
        r8 = r[4] / r[6] * 100.0
        ret_rows.append((r8, r1, short, r[7], r[8]))
    ret_rows.sort(key=lambda z: (-z[0], -z[1]))

    xr = np.arange(len(ret_rows))
    wr = 0.34
    br1 = ax_ret.bar(xr - wr / 2, [z[1] for z in ret_rows], width=wr, color=t["s1"], label="1 stream", zorder=3)
    br8 = ax_ret.bar(xr + wr / 2, [z[0] for z in ret_rows], width=wr, color=t["s8"], label="8 streams", zorder=3)
    ax_ret.axhline(100.0, color=t["muted"], linestyle=":", linewidth=0.95, alpha=0.65, zorder=1)
    ax_ret.axhline(90.0,  color=t["s4"],    linestyle="--", linewidth=0.9, alpha=0.60, zorder=1)

    style_ax(ax_ret, t, "y")
    ax_ret.set_xticks(xr)
    ax_ret.set_xticklabels([f"{z[2]}\n{int(z[3] + 0.5)} vs {int(z[4] + 0.5)}W" for z in ret_rows], fontsize=7.6, fontweight="medium")
    ax_ret.set_ylim(0, 123)
    ax_ret.set_yticks([0, 20, 40, 60, 80, 90, 100])
    ax_ret.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "90%", "100%"], fontsize=8.4)
    ax_ret.set_ylabel("Speed Retained vs 140W (%)", fontsize=9.4, fontweight="semibold", labelpad=6)
    ax_ret.set_title("Speed Retained at 70W vs 140W (Actual W Shown Below)", fontsize=10.2, fontweight="semibold", pad=10, color=t["fg"])
    ax_ret.legend(loc="upper right", ncol=2, frameon=False, fontsize=8.0)

    for bars in (br1, br8):
        for bar in bars:
            h = bar.get_height()
            ax_ret.text(
                bar.get_x() + bar.get_width() / 2, h + 1.8,
                f"{h:.0f}%", ha="center", va="bottom",
                fontsize=7.0, fontweight="semibold", color=t["fg"], zorder=5,
                bbox=dict(facecolor=t["panel"], edgecolor="none", pad=0.5, alpha=0.85),
            )

    # Bottom-right: Energy cost per token at S=8 drafted (J/tok, lower is better) — 140W vs 70W
    j_rows = []
    for r in all8:
        short = r[0].split("\n")[0]
        j140 = r[8] / r[6]
        j70  = r[7] / r[4]
        sav  = (1.0 - j70 / j140) * 100.0
        j_rows.append((j70, j140, sav, short, r[1]))
    j_rows.sort(key=lambda z: z[0])

    yj = np.arange(len(j_rows))[::-1]
    hj = 0.35
    style_ax(ax_jtok, t, "x")
    ax_jtok.barh(yj + hj / 2, [z[1] for z in j_rows], height=hj, color=t["muted"], alpha=0.50, label="Performance (140W)", zorder=3)
    ax_jtok.barh(yj - hj / 2, [z[0] for z in j_rows], height=hj, color=[t["models"][z[4]] for z in j_rows], label="Low Power (70W)", zorder=3)

    ax_jtok.set_yticks(yj)
    ax_jtok.set_yticklabels([z[3] for z in j_rows], fontsize=8.4, fontweight="semibold")
    ax_jtok.set_xlim(0, 1.82)
    ax_jtok.set_xlabel("Energy per Token at 8 Streams (J/tok — lower is better)", fontsize=9.3, fontweight="semibold", labelpad=6)
    ax_jtok.set_title("Energy Cost per Token: 140W vs 70W (−33% to −39%)", fontsize=10.2, fontweight="semibold", pad=10, color=t["fg"])
    ax_jtok.legend(
        handles=[
            Patch(facecolor=t["muted"], alpha=0.50, label="Performance (140W · 74–113W avg)"),
            Patch(facecolor=t["s4"], edgecolor="none", label="Low Power (70W · 45–60W avg)"),
        ],
        loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=7.8,
    )

    for yi, (j70, j140, sav, _, ckey) in zip(yj, j_rows):
        ax_jtok.text(j140 + 0.025, yi + hj / 2, f"{j140:.2f}", va="center", ha="left", fontsize=7.3, color=t["muted"], fontweight="medium")
        ax_jtok.text(j70 + 0.025,  yi - hj / 2, f"{j70:.2f} J/tok (−{sav:.0f}%)", va="center", ha="left", fontsize=7.6, color=t["models"][ckey], fontweight="bold")

    fig.suptitle(
        "Low Power (70W power-saver) — 8-Family Decode Scaling, Speed Retention & Energy",
        fontsize=13.5, fontweight="bold", y=0.978, color=t["fg"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=t["s1"], edgecolor="none", label="1 stream"),
            Patch(facecolor=t["s4"], edgecolor="none", label="4 streams"),
            Patch(facecolor=t["s8"], edgecolor="none", label="8 streams"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.935),
        ncol=3, frameon=False, fontsize=9.6, handlelength=1.5, columnspacing=2.0,
    )
    fig.text(
        0.5, 0.012,
        "AMD Strix Halo 128 GB (powerprofilesctl set power-saver vs performance) · osmos v0.39.2 · decode_bench.py (2K prompt / 128 decode, 0 token diffs between 70W and 140W)\n"
        "Actual package draw measured via amdgpu PPT (44.5–59.5 W at 70W vs 74.0–113.3 W at 140W) · *Qwen4-FP8 S=4/S=8 report clean post-prefill decode; Hy4.1-flash S=8 clean is 59.7 tok/s (92.9% of 140W)",
        ha="center", va="bottom", fontsize=7.3, color=t["muted"], linespacing=1.38,
    )

    fig.subplots_adjust(left=0.058, right=0.985, top=0.865, bottom=0.105)
    fig.savefig(OUT_DIR / f"low_power_70w-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 2: Prompt Processing & Decode Speed Across Context Depth (4K -> 1M)
# ---------------------------------------------------------------------------
def make_depth_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    # Uniform depth sweep across active packs (performance mode; Ink2-Small from v0.29.x)
    d_base = [4, 16, 32, 64, 128]  # K tokens

    pp_v22 = {
        "osmos1.7b-q4": ([4, 16, 32, 64, 128, 256, 508], [8624.0, 7433.2, 7064.6, 6571.4, 6079.9, 5639.6, 5239.2]),
        "osmos1.7b-q8": ([4, 16, 32, 64, 128, 256, 508], [8657.9, 7429.4, 7002.7, 6550.8, 6153.6, 5767.1, 5318.7]),
        "MiniCPM5":   (d_base, [4440.4, 3358.2, 2523.0, 1668.2, 973.9]),
        "Qwen4-FP8-int4": ([4, 32, 128], [2901.0, 2770.0, 2576.0]),
        "osmos35b":   (d_base, [2630.2, 2599.2, 2575.8, 2508.1, 2405.1]),
        "Qwen4-FP8":  (d_base, [2410.1, 2411.8, 2380.3, 2329.3, 2238.5]),
        "Qwen4-GSQ":  (d_base, [2351.9, 2316.4, 2297.3, 2250.3, 2150.3]),
        "Qwen4-Q4":   (d_base, [2301.9, 2277.5, 2247.4, 2204.4, 2120.7]),
        "NemoChonk-int4": (d_base, [2067.0, 2083.0, 2026.0, 1955.0, 1794.0]),
        "NemoChonk-Q8": (d_base, [2007.4, 2008.0, 1968.0, 1890.1, 1722.0]),
        "Ink2-Mini":  (d_base, [1516.4, 1548.4, 1476.9, 1336.0, 1094.8]),
        "Hy4.1-flash": (d_base, [511.6, 773.0, 763.5, 750.9, 718.7]),
        "DS-1214-s":  (d_base, [182.7,  464.1,  594.7,  651.7,  636.9]),
        "Muse-int4":  ([4, 32, 128], [772.0, 634.0, 422.0]),
        "Muse-Glimmer": (d_base, [661.9, 633.4, 598.8, 554.1, 479.8]),
        "Ink2-Small": (d_base, [388.2,  392.5,  383.7,  365.4,  318.1]),
    }

    # Measured full-prompt 0->D endpoints (Qwen4 256K/512K/1M v0.30.1; NemoChonk --int4/Q8 4K-1M v0.34.2; Muse-Glimmer 4K-340K v0.35.4; Hy4.1-flash 4K-1M v0.38.0)
    pp_ext = {
        "MiniCPM5":   ([128, 256],            [973.9,  532.5]),
        "osmos35b":   ([128, 256, 512, 1024], [2405.1, 2153.8, 1846.6, 1433.1]),
        "Qwen4-FP8":  ([128, 256, 512, 1024], [2238.5, 2053.1, 1760.2, 1379.4]),
        "Qwen4-GSQ":  ([128, 256, 512, 1024], [2150.3, 1952.2, 1699.5, 1340.5]),
        "Qwen4-Q4":   ([128, 256, 512, 1024], [2120.7, 1929.4, 1701.8, 1333.6]),
        "Ink2-Mini":  ([128, 256, 512],       [1094.8, 811.9,  522.9]),
        "NemoChonk-int4": ([128, 256, 512, 1024], [1794.0, 1555.0, 1184.0, 800.0]),
        "NemoChonk-Q8": ([128, 256, 512, 1024], [1722.0, 1499.8, 1107.5, 720.6]),
        "Hy4.1-flash": ([128, 256, 512, 1024], [718.7, 678.7, 611.9, 510.5]),
        "DS-1214-s":  ([128, 256],            [636.9,  570.7]),
        "Muse-Glimmer": ([128, 256, 340],     [479.8,  392.1,  351.4]),
        "Ink2-Small": ([128, 256],            [318.1,  266.8]),
    }

    # Uniform plain single-stream decode vs depth (zero draft-text acceptance noise)
    dec_v22 = {
        "osmos1.7b-q4": ([4, 16, 32, 64, 128, 256, 508], [157.37, 150.37, 149.81, 147.10, 142.67, 137.24, 127.48]),
        "osmos1.7b-q8": ([4, 16, 32, 64, 128, 256, 508], [105.90, 102.55, 102.10, 101.28, 99.31, 96.89, 91.85]),
        "MiniCPM5":   (d_base, [68.40, 63.23, 58.33, 49.63, 37.69]),
        "Qwen4-GSQ":  (d_base, [54.83, 54.02, 54.86, 53.36, 50.47]),
        "osmos35b":   (d_base, [51.13, 50.52, 50.76, 49.47, 47.14]),
        "Qwen4-Q4":   (d_base, [47.25, 47.27, 47.08, 46.47, 44.53]),
        "Qwen4-FP8":  (d_base, [29.84, 29.59, 29.57, 29.23, 28.50]),
        "NemoChonk-int4": (d_base, [36.4, 36.1, 35.9, 35.4, 34.7]),
        "NemoChonk-Q8": (d_base, [34.62, 34.66, 34.45, 34.02, 33.26]),
        "Ink2-Mini":  (d_base, [28.85, 27.59, 26.24, 23.68, 19.76]),
        "Ink2-Small": (d_base, [22.64, 22.06, 21.15, 19.67, 17.23]),
        "DS-1214-s":  (d_base, [18.20, 17.24, 17.88, 18.19, 18.15]),
        "Hy4.1-flash": (d_base, [16.27, 17.06, 16.94, 16.75, 16.46]),
        "Muse-Glimmer": (d_base, [14.61, 14.44, 14.39, 13.74, 13.64]),
    }
    dec_ext = {
        "MiniCPM5":   ([128, 256],            [37.69, 26.46]),
        "Qwen4-GSQ":  ([128, 256, 512, 1024], [50.47, 46.89, 41.81, 35.72]),
        "osmos35b":   ([128, 256, 512, 1024], [47.14, 43.89, 39.33, 33.94]),
        "Qwen4-Q4":   ([128, 256, 512, 1024], [44.53, 42.12, 38.44, 33.63]),
        "Qwen4-FP8":  ([128, 256, 512, 1024], [28.50, 27.27, 25.52, 23.09]),
        "NemoChonk-Q8": ([128, 256, 512, 1024], [33.26, 31.10, 29.18, 25.87]),
        "Ink2-Mini":  ([128, 256],            [19.76, 14.91]),
        "DS-1214-s":  ([128, 256],            [18.15, 17.00]),
        "Hy4.1-flash": ([128, 256, 512, 1024], [16.46, 16.01, 15.14, 13.73]),
        "Muse-Glimmer": ([128, 256, 340],     [13.64, 12.88, 12.74]),
    }

    fig = plt.figure(figsize=(15.0, 6.2), dpi=200)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.20)

    # Left panel: Prompt Processing (4K -> 1M, log y)
    ax_pp = fig.add_subplot(outer[0])
    style_ax(ax_pp, t, "both")
    ax_pp.set_xscale("log", base=2)
    ax_pp.set_yscale("log")

    order = [
        "osmos1.7b-q4", "osmos1.7b-q8", "MiniCPM5", "Qwen4-FP8-int4", "osmos35b",
        "Qwen4-GSQ", "Qwen4-Q4", "Qwen4-FP8", "NemoChonk-int4", "NemoChonk-Q8",
        "Ink2-Mini", "Hy4.1-flash", "DS-1214-s", "Muse-int4", "Muse-Glimmer", "Ink2-Small",
    ]
    label_map = {
        "DS-1214-s": "DS-1214-s Q5",
        "Qwen4-FP8-int4": "Qwen4-FP8 --int4",
        "NemoChonk-int4": "NemoChonk --int4",
        "Muse-int4": "Muse --int4",
    }
    legend_labels = [label_map.get(n, n) for n in order]
    markers = {
        "osmos1.7b-q4": "o", "osmos1.7b-q8": "8", "MiniCPM5": "X", "Qwen4-FP8-int4": "^", "osmos35b": "h",
        "Qwen4-GSQ": "p", "Qwen4-Q4": "*", "Qwen4-FP8": "d", "NemoChonk-int4": "v", "NemoChonk-Q8": "D",
        "Ink2-Mini": "s", "Hy4.1-flash": "o", "DS-1214-s": "H", "Muse-int4": "<", "Muse-Glimmer": ">", "Ink2-Small": "P",
    }

    handles = []
    for name in order:
        col = t["models"][name]
        xs, ys = pp_v22[name]
        ls = "-." if name.endswith("-int4") else "-"
        ln, = ax_pp.plot(
            xs, ys, color=col, linewidth=2.2, linestyle=ls, marker=markers[name], markersize=5.8,
            label=name, zorder=6 if name in ("osmos35b", "Qwen4-FP8-int4", "NemoChonk-int4") else (5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4),
        )
        handles.append(ln)
        if name in pp_ext:
            ex, ey = pp_ext[name]
            ax_pp.plot(
                ex, ey, color=col, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3,
            )
            ax_pp.plot(
                ex[1:], ey[1:], color=col, linestyle="none",
                marker=markers[name], markersize=5.8,
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=6 if name in ("osmos35b", "NemoChonk-int4") else (5 if name in ("Qwen4-FP8", "Qwen4-GSQ") else 4),
            )

    # End-of-line value tags on left panel (hand-tuned offsets for zero collisions)
    pp_tags = {
        "osmos1.7b-q8":   (508,  5318.7, "5,319 (q8)",          (6, 6)),
        "osmos1.7b-q4":   (508,  5239.2, "5,239 (q4)",          (6, -6)),
        "Qwen4-FP8-int4": (128,  2576.0, "2,576 (FP8 --int4)",  (6, 11)),
        "MiniCPM5":       (256,  532.5,  "533",                 (6, -7)),
        "DS-1214-s":      (256,  570.7,  "571",                 (6, 5)),
        "osmos35b":       (1024, 1433.1, "1,433 (osmos35b)",    (6, 13)),
        "Qwen4-FP8":      (1024, 1379.4, "1,379 (FP8)",         (6, 4)),
        "Qwen4-GSQ":      (1024, 1340.5, "1,341 (GSQ)",         (6, -5)),
        "Qwen4-Q4":       (1024, 1333.6, "1,334 (Q4)",          (6, -14)),
        "NemoChonk-int4": (1024, 800.0,  "800 (Nemo --int4)",   (6, 5)),
        "NemoChonk-Q8":   (1024, 720.6,  "721 (Nemo Q8)",       (6, -6)),
        "Hy4.1-flash":    (1024, 510.5,  "511 (Hy4.1)",         (6, 0)),
        "Ink2-Mini":      (512,  522.9,  "523",                 (6, -7)),
        "Muse-int4":      (4,    772.0,  "772→422 (Muse --int4)", (4, 10)),
        "Muse-Glimmer":   (340,  351.4,  "351 (Muse)",          (6, -1)),
        "Ink2-Small":     (256,  266.8,  "267 (Ink2-S)",        (6, -10)),
    }
    for name, (px, py, txt, (dx, dy)) in pp_tags.items():
        ax_pp.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center", ha="left",
        )

    ax_pp.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_pp.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_pp.xaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_xlim(3.3, 4200)

    yt = [150, 250, 400, 600, 1000, 2000, 4000, 8000]
    ax_pp.set_yticks(yt)
    ax_pp.set_yticklabels(["150", "250", "400", "600", "1K", "2K", "4K", "8K"], fontsize=8.8)
    ax_pp.yaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_ylim(140, 11500)
    ax_pp.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_ylabel("Prompt Prefill Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_title("Prompt Processing vs Context Depth (0 → D)", fontsize=10.8, fontweight="semibold", pad=10)

    # Subtle callout for cold 4K SSD Engram warmup on DeepSeek
    ax_pp.annotate(
        "cold 4K SSD\nEngram warmup",
        xy=(4, 190.6), xytext=(11, 185),
        fontsize=7.4, color=t["muted"], va="center",
        arrowprops=dict(arrowstyle="->", color=t["muted"], lw=0.8, shrinkA=2, shrinkB=4),
    )

    # Right panel: Single-Stream Plain Decode Speed vs Context Depth (4K -> 256K, log y)
    ax_dec = fig.add_subplot(outer[1])
    style_ax(ax_dec, t, "both")
    ax_dec.set_xscale("log", base=2)
    ax_dec.set_yscale("log")

    for name in order:
        if name not in dec_v22:
            continue
        col = t["models"][name]
        xs, ys = dec_v22[name]
        ls = "-." if name.endswith("-int4") else "-"
        ax_dec.plot(xs, ys, color=col, linewidth=2.3, linestyle=ls, marker=markers[name], markersize=5.8, zorder=4)
        if name in dec_ext:
            ex, ey = dec_ext[name]
            ax_dec.plot(ex, ey, color=col, linewidth=1.8, linestyle="--", alpha=0.85, zorder=3)
            ax_dec.plot(
                ex[1:], ey[1:], color=col, linestyle="none",
                marker=markers[name], markersize=5.8,
                markerfacecolor=t["panel"], markeredgewidth=1.7, zorder=4,
            )

    # Clean non-overlapping value tags on right panel (4K -> 1M)
    ax_dec.annotate(
        "157.4", xy=(4, 157.37), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b-q4"], ha="center",
    )
    ax_dec.annotate(
        "127.5 @ 508K (q4)", xy=(508, 127.48), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos1.7b-q4"], va="center",
    )
    ax_dec.annotate(
        "105.9", xy=(4, 105.90), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["osmos1.7b-q8"], ha="center",
    )
    ax_dec.annotate(
        "91.9 @ 508K (q8)", xy=(508, 91.85), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos1.7b-q8"], va="center",
    )
    ax_dec.annotate(
        "68.4", xy=(4, 68.40), xytext=(0, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="center",
    )
    ax_dec.annotate(
        "54.8", xy=(4, 54.83), xytext=(-2, 7), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], ha="center",
    )
    ax_dec.annotate(
        "35.7 @ 1M (GSQ)", xy=(1024, 35.72), xytext=(6, 13), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-GSQ"], va="center",
    )
    ax_dec.annotate(
        "33.9 @ 1M (o35b)", xy=(1024, 33.94), xytext=(6, 1), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["osmos35b"], va="center",
    )
    ax_dec.annotate(
        "47.3", xy=(4, 47.25), xytext=(0, -12), textcoords="offset points",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Qwen4-Q4"], ha="center",
    )
    ax_dec.annotate(
        "33.6 @ 1M (Q4)", xy=(1024, 33.63), xytext=(6, -9), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-Q4"], va="center",
    )
    ax_dec.annotate(
        "34.7 @ 128K (Nemo --int4)", xy=(128, 34.7), xytext=(175, 55.5), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["NemoChonk-int4"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=t["models"]["NemoChonk-int4"], lw=0.75, alpha=0.75, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "25.9 @ 1M (Nemo Q8)", xy=(1024, 25.87), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["NemoChonk-Q8"], va="center",
    )
    ax_dec.annotate(
        "23.1 @ 1M (FP8)", xy=(1024, 23.09), xytext=(6, -8), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-FP8"], va="center",
    )
    ax_dec.annotate(
        "26.5 @ 256K", xy=(256, 26.46), xytext=(360, 21.2), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["MiniCPM5"], ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=t["models"]["MiniCPM5"], lw=0.7, alpha=0.65, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "17.0 @ 256K (DS-1214-s Q5)", xy=(256, 17.00), xytext=(320, 18.2), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["DS-1214-s"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["DS-1214-s"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "13.7 @ 1M (Hy4.1)", xy=(1024, 13.73), xytext=(6, 0), textcoords="offset points",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Hy4.1-flash"], va="center", ha="left",
    )
    ax_dec.annotate(
        "14.9 @ 256K (Ink2-Mini)", xy=(256, 14.91), xytext=(225, 11.1), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Ink2-Mini"], va="center", ha="right",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Ink2-Mini"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )
    ax_dec.annotate(
        "12.7 @ 340K (Muse · −6.6% @ 128K)", xy=(340, 12.74), xytext=(420, 11.1), textcoords="data",
        fontsize=7.8, fontweight="semibold", color=t["models"]["Muse-Glimmer"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Muse-Glimmer"], lw=0.8, alpha=0.75, shrinkA=2, shrinkB=3),
    )

    yt_dec = [10, 15, 20, 30, 40, 60, 80, 100, 150]
    ax_dec.set_yticks(yt_dec)
    ax_dec.set_yticklabels(["10", "15", "20", "30", "40", "60", "80", "100", "150"], fontsize=8.8)
    ax_dec.yaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_ylim(9.4, 195)
    ax_dec.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_dec.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_dec.xaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_xlim(3.3, 5200)
    ax_dec.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_ylabel("Plain Decode Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_title("Single-Stream Plain Decode vs Context Depth", fontsize=10.8, fontweight="semibold", pad=10)

    fig.suptitle(
        "Context-Depth Scaling: Prompt Processing & Decode Speed (4K → 1M)",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=handles, labels=legend_labels,
        loc="upper center", bbox_to_anchor=(0.5, 0.928),
        ncol=6, frameon=False, fontsize=7.8, handlelength=1.6, columnspacing=1.0,
    )
    fig.text(
        0.5, 0.014,
        "Solid: default sweep (4K–128K; 4K–508K for osmos1.7b) · Dash-dot: opt-in --int4 W4A4 (NemoChonk 4K–1M; Qwen4-FP8 & Muse prefill 4K–128K) · "
        "Dashed: 256K–1M endpoints\n"
        "Plain decode isolates per-architecture KV scaling without draft acceptance variance (see table below for drafted decode)",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"], linespacing=1.4,
    )

    fig.subplots_adjust(left=0.058, right=0.985, top=0.745, bottom=0.165)
    fig.savefig(OUT_DIR / f"depth_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3: Single-Stream Coding Session Decode Speed (Split: Flagship + 1.7B Helpers)
# ---------------------------------------------------------------------------
def make_session_speed(mode):
    t = THEMES[mode]
    setup_rc(t)

    # (label, color_key, speed, dflash2_speed_or_None, is_int4, note)
    flagship = [
        ("Qwen4-GSQ (35B)",      "Qwen4-GSQ",      137.1, 96.0, False, "137.1 tok/s  ·  1M · inline MTP (154.2 greedy · 20.3 GiB)  |  --dflash2: 96.0"),
        ("Qwen4-Q4 (35B)",       "Qwen4-Q4",       124.6, 77.4, False, "124.6 tok/s  ·  1M · inline MTP (129.1 greedy · 20.4 GiB)  |  --dflash2: 77.4"),
        ("osmos35b (35B)",       "osmos35b",       113.2, 86.8, False, "113.2 tok/s  ·  1M · Q2 QAT · MTP (133.6 greedy · 20.8 GiB)  |  --dflash2: 86.8"),
        ("Qwen4-FP8 --int4",     "Qwen4-FP8-int4", 102.4, None, True,  "102.4 tok/s  ·  1M · W4A4 (115.8 greedy · 10.4 s · 22.2 GiB) · MTP"),
        ("Muse-Glimmer (30B)",   "Muse-Glimmer",    95.3, None, False, "95.3 tok/s   ·  1M · 30B dense W4A8 · FQ4 DFlash2 (114.3 greedy · 31.0 s · 23.1 GiB)"),
        ("MiniCPM5 --int4",      "MiniCPM5-int4",   91.0, None, True,  "91.0 tok/s   ·  512K · W4A4 (97.9 greedy · 9.4 s · 9.6 GiB) · DSpark"),
        ("Ink2-Mini (26B)",      "Ink2-Mini",       90.9, None, False, "90.9 tok/s   ·  1M · T=1.0 (91.0 greedy · 23.3 s · 28.0 GiB) · q8 KV"),
        ("Qwen4-FP8 (35B)",      "Qwen4-FP8",       89.7, 53.5, False, "89.7 tok/s   ·  1M · lossless FP8 · MTP (94.3 greedy · 31.2 plain · v0.38.0)  |  --dflash2: 53.5"),
        ("NemoChonk Q1 (95B)",   "NemoChonk-Q1",    82.5, None, False, "82.5 tok/s   ·  1M · IQ1_M + --q8-dense · 40.4 plain · 15.6 s · Q4 KV · MTP (v0.38.0)"),
        ("Muse --int4 (30B)",    "Muse-int4",       76.6, None, True,  "76.6 tok/s   ·  1M · W4A4+FQ4 · FQ4 DFlash2 (92.8 greedy · 35.4 s · 23.9 GiB)"),
        ("MiniCPM5 (15B)",       "MiniCPM5",        76.3, None, False, "76.3 tok/s   ·  512K · T=1.0 · Q8_0 · 14.0 s · 12.0 GiB · DSpark"),
        ("NemoChonk Q8 (95B)",   "NemoChonk-Q8",    74.7, None, False, "74.7 tok/s   ·  1M · --q8-dense · 38.5 plain · 18.7 s · 60.1 GiB · MTP (v0.38.0)"),
        ("NemoChonk --int4",     "NemoChonk-int4",  63.8, None, True,  "63.8 tok/s   ·  1M · 95B W4A4 (61.4 greedy · 19.5 s · 53.8 GiB) · MTP"),
        ("NemoChonk (95B)",      "NemoChonk",       62.3, None, False, "62.3 tok/s   ·  1M · lossless MXFP4+BF16 · 30.6 plain · 20.6 s · 62.4 GiB · MTP (v0.38.0)"),
        ("DS-1214-s Q5 (768B)",  "DS-1214-s",       48.1, None, False, "48.1 tok/s   ·  1M · --q5k-dense · greedy (39.2 sampled · 63.2 s) · 17.3 GiB · DSpark"),
        ("Hy4.1-flash (180B)",   "Hy4.1-flash",     43.6, None, False, "43.6 tok/s   ·  1M · 180B lossless INT4 · 17.4 plain · 33.1 s · 84 GiB · DFly2.1 (v0.38.0)"),
        ("DS-1214-UD (768B)",    "DS-1214-UD",      43.0, None, False, "43.0 tok/s   ·  1M · Unsloth UD-IQ1_M · greedy (39.1 sampled · 44.4 Q5) · DSpark"),
        ("DS-1214 (768B)",       "DS-1214",         39.5, None, False, "39.5 tok/s   ·  1M · Q2 floor · greedy (30.0 sampled · 35.9 Q5) · DSpark"),
        ("Ink2-Small (512K)",    "Ink2-Small",      36.0, None, False, "36.0 tok/s   ·  512K · T=1.0 · q8 KV · drafted"),
        ("DS-1214 Q2XL (768B)",  "DS-1214-Q2XL",    29.2, None, False, "29.2 tok/s   ·  1M · 200 GB UD-Q2_K_XL · greedy (26.9 T=1.0 · 34.3 Q5) · DSpark"),
        ("DS-1214 Lossless",     "DS-Lossless",     13.6, None, False, "13.6 tok/s   ·  1M · 502 GB MXFP4+MXFP8 · greedy (12.0 T=1.0 · 15.2 Q5) · DSpark"),
        ("Nemo-Flash Q5 (422B)", "NemoFlash-Q5",    11.7, None, False, "11.7 tok/s   ·  1M · 24B active · --q5k-dense Q5_KR (9.9 Q8 · 6.8 lossless) · 171.2 s"),
    ]
    helpers = [
        ("osmos1.7b-q4 (1.7B)", "osmos1.7b-q4", 301.8, None, False, "301.8 tok/s  ·  512K · Q4_0-QAT · DFlash2 (302.4 greedy · 5.4 s · 7.5 GiB)"),
        ("osmos1.7b-q8 (1.7B)", "osmos1.7b-q8", 236.5, None, False, "236.5 tok/s  ·  512K · Q8_0 · DFlash2 (244.0 greedy · 6.1 s · 8.1 GiB)"),
    ]

    fig = plt.figure(figsize=(15.8, 11.4), dpi=200)
    gs = gridspec.GridSpec(2, 1, height_ratios=[len(flagship), 2.7], hspace=0.22)
    ax_f = fig.add_subplot(gs[0])
    ax_h = fig.add_subplot(gs[1])

    # Top panel: MoE & Dense Flagship Models
    style_ax(ax_f, t, "x")
    yf = np.arange(len(flagship))[::-1]
    bf = ax_f.barh(
        yf, [r[2] for r in flagship], height=0.66,
        color=[t["models"][r[1]] for r in flagship], zorder=3, edgecolor="none",
    )
    for bar, r in zip(bf, flagship):
        if r[4]:
            bar.set_hatch("///")
            bar.set_edgecolor(t["bg"])
            bar.set_linewidth(0.6)

    df2_y = [yi for yi, r in zip(yf, flagship) if r[3] is not None]
    df2_x = [r[3] for r in flagship if r[3] is not None]
    ax_f.scatter(
        df2_x, df2_y, marker="D", s=44,
        facecolor=t["bg"], edgecolor=t["fg"], linewidth=1.6, zorder=5,
        label="Opt-in --dflash2 (greedy, 8/8 bit-exact, −1.1–1.5 GiB VRAM)",
    )
    int4_patch = Patch(facecolor=t["models"]["Qwen4-FP8-int4"], edgecolor=t["bg"], hatch="///",
                       label="Opt-in --int4 W4A4 (0-ULP bit-exact, up to 1.70×–1.83× less VRAM)")
    h_leg, l_leg = ax_f.get_legend_handles_labels()
    h_leg.append(int4_patch)
    l_leg.append(int4_patch.get_label())

    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([r[0] for r in flagship], fontsize=9.0, fontweight="semibold")
    ax_f.set_xlim(0, 335)
    ax_f.set_xlabel("Median Decode Speed (tok/s)", fontsize=9.5, fontweight="semibold", labelpad=5)
    ax_f.set_title("MoE & Dense Flagship Models (15B–768B)", fontsize=10.8, fontweight="semibold", pad=8, color=t["fg"])
    ax_f.legend(handles=h_leg, labels=l_leg, loc="lower right", frameon=True,
                facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.0)

    for bar, r in zip(bf, flagship):
        bw = bar.get_width()
        w = max(bw, r[3] or 0)
        ax_f.text(
            w + 3.2, bar.get_y() + bar.get_height() / 2,
            r[5], va="center", ha="left", fontsize=7.9, fontweight="medium", color=t["fg"],
        )

    # Bottom panel: Compact 1.7B Helpers (own scale so flagship bars stay wide)
    style_ax(ax_h, t, "x")
    yh = np.arange(len(helpers))[::-1]
    bh = ax_h.barh(
        yh, [r[2] for r in helpers], height=0.58,
        color=[t["models"][r[1]] for r in helpers], zorder=3, edgecolor="none",
    )
    ax_h.set_yticks(yh)
    ax_h.set_yticklabels([r[0] for r in helpers], fontsize=9.0, fontweight="semibold")
    ax_h.set_xlim(0, 660)
    ax_h.set_xlabel("Median Decode Speed (tok/s)", fontsize=9.5, fontweight="semibold", labelpad=5)
    ax_h.set_title("Compact Helpers (1.7B · Separate Scale)", fontsize=10.8, fontweight="semibold", pad=8, color=t["fg"])

    for bar, r in zip(bh, helpers):
        ax_h.text(
            bar.get_width() + 7.0, bar.get_y() + bar.get_height() / 2,
            r[5], va="center", ha="left", fontsize=8.0, fontweight="medium", color=t["fg"],
        )

    fig.suptitle(
        "Single-Stream Coding Session Decode Speed (osmos-api Replay)",
        fontsize=13.2, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.text(
        0.5, 0.012,
        "osmos v0.38.0 · tools/serve/session_bench.py --fast · real multi-turn rig coding session · 100% drafted == plain == --dflash2 bit-exact, 0 loops",
        ha="center", va="bottom", fontsize=7.6, color=t["muted"],
    )

    fig.subplots_adjust(left=0.155, right=0.985, top=0.915, bottom=0.075)
    fig.savefig(OUT_DIR / f"session_speed-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 4: Coding, Math & Tool-Calling Quality
# ---------------------------------------------------------------------------
def make_quality_eval(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig, ax = plt.subplots(figsize=(23.6, 5.2), dpi=200)
    style_ax(ax, t, "y")

    packs = [
        "DS-1214-UD\n(P=4 · max)",
        "NemoChonk\n(P=8 · high)",
        "NemoChonk\n--int4 (P=8)",
        "NemoChonk Q8\n(P=8 · high)",
        "DS-1214-s Q5\n(P=8 · max)",
        "Ink2-Small\n(P=4 · high)",
        "Qwen4-Q4\n(P=8 · high)",
        "Qwen4-FP8\n(P=8 · high)",
        "Qwen4-FP8\n--int4 (P=8)",
        "Muse-Glimmer\n(P=8 · high)",
        "DS-1214-s\n(P=8 · max)",
        "DS-1214\n(P=4 · max)",
        "Ink2-Mini\n(P=8 · high)",
        "Muse-Glimmer\n--int4 (P=8)",
        "MiniCPM5\nQ8 (P=8)",
        "Hy4.1-flash*\n(P=8 · high)",
        "MiniCPM5\n--int4 (P=8)",
        "osmos1.7b*\n(v-r15 · high)",
    ]
    is_int4 = ["--int4" in p for p in packs]
    he   = [97.0, 96.3, 95.1, 95.1, 95.1, 93.9, 93.9, 93.3, 92.1, 92.1, 92.1, 92.1, 92.1, 90.2, 86.6, 84.1, 78.7, 67.1]
    gsm  = [97.0, 97.0, 99.0, 98.0, 98.0, 97.0, 99.0, 99.0, 99.0, 98.0, 98.0, 97.0, 96.0, 98.0, 96.0, 96.0, 97.0, 94.0]
    tool = [None, None, None, None, None, 95.0, None, None, None, None, None, None, 80.0, None, None, None, None, 70.0]

    x = np.arange(len(packs))
    w = 0.255
    b1 = ax.bar(x - w, he,   width=w, color=t["he"],   label="HumanEval-164", zorder=3)
    b2 = ax.bar(x,     gsm,  width=w, color=t["gsm"],  label="GSM8K-100",     zorder=3)
    b3 = ax.bar(x + w, [v or 0 for v in tool], width=w, color=t["tool"], label="Agent-Tool-20", zorder=3)
    for bars in (b1, b2, b3):
        for bar, flag in zip(bars, is_int4):
            if flag and bar.get_height() > 0:
                bar.set_hatch("///")
                bar.set_edgecolor(t["bg"])
                bar.set_linewidth(0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(packs, fontsize=8.1, fontweight="medium")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=9.0)
    ax.set_ylabel("Pass / Accuracy (%)", fontsize=10, fontweight="semibold", labelpad=8)

    for bars, vals in ((b1, he), (b2, gsm), (b3, tool)):
        for bar, v in zip(bars, vals):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 1.5,
                "n/a" if v is None else f"{h:.1f}" if h % 1 else f"{h:.0f}",
                ha="center", va="bottom", fontsize=7.1, fontweight="semibold", color=t["fg"],
            )

    fig.suptitle(
        "Coding, Math & Tool-Calling Quality (Shipped Defaults & Opt-In --int4 W4A4)",
        fontsize=13.2, fontweight="bold", y=0.97, color=t["fg"],
    )
    fig.legend(
        handles=[
            Patch(facecolor=t["he"], edgecolor="none", label="HumanEval-164 (code)"),
            Patch(facecolor=t["gsm"], edgecolor="none", label="GSM8K-100 (math)"),
            Patch(facecolor=t["tool"], edgecolor="none", label="Agent-Tool-20 (tool calling)"),
            Patch(facecolor=t["muted"], edgecolor=t["bg"], hatch="///", label="Opt-in --int4 W4A4"),
        ],
        loc="upper center", bbox_to_anchor=(0.5, 0.905),
        ncol=4, frameon=False, fontsize=9.4, handlelength=1.5, columnspacing=1.8,
    )
    fig.text(
        0.5, 0.015,
        "End-to-end through osmos-api (ctx=16384, max_tokens=4096) · 0 HTTP/engine/tool-parse errors · 0-ULP identical across plain, MTP, DFlash2 & DFly2.1 "
        "(finished: Hy4.1 138/140 HE & 96/97 GSM; Nemo Q8 156/158; Muse 151/151 W4A8, 148/150 --int4; MiniCPM5 --int4 129/133)",
        ha="center", va="bottom", fontsize=7.3, color=t["muted"],
    )

    fig.subplots_adjust(left=0.052, right=0.988, top=0.815, bottom=0.165)
    fig.savefig(OUT_DIR / f"quality_eval-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 5: Qwen4 DFlash2 (--dflash2) vs Inline MTP Scaling & Draft Latency
# ---------------------------------------------------------------------------
def make_dflash2_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(16.8, 5.55), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.75, 1.0], wspace=0.20)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left panel: DFlash2 vs Inline MTP clean aggregate decode across S=1..16 (decode_bench.py, Qwen prompts, 0 hash diffs)
    labels = [
        "GSQ\nS=1", "GSQ\nS=4", "GSQ\nS=8", "GSQ\nS=16",
        "o35b\nS=1", "o35b\nS=4", "o35b\nS=8", "o35b\nS=16",
        "Q4\nS=1",  "Q4\nS=4",  "Q4\nS=8",
        "FP8\nS=1", "FP8\nS=8", "FP8\nS=16",
        "GSQ T3\nS=1", "GSQ T3\nS=4",
    ]
    mtp_vals = [85.3, 165.1, 241.7, 290.6, 73.9, 160.8, 226.4, 280.8, 79.6, 141.4, 201.3, 46.7, 142.5, 178.8, 59.5, 97.4]
    df2_vals = [89.2, 172.3, 253.0, 310.0, 76.1, 167.1, 243.0, 303.0, 94.0, 155.3, 218.5, 51.5, 148.4, 194.1, 65.1, 103.7]

    x = np.arange(len(labels))
    w = 0.36
    c_mtp = t["muted"]
    c_df2 = t["models"]["Qwen4-GSQ"]
    b_mtp = ax1.bar(x - w / 2, mtp_vals, width=w, color=c_mtp, alpha=0.72, label="Inline MTP (default)", zorder=3)
    b_df2 = ax1.bar(x + w / 2, df2_vals, width=w, color=c_df2, label="DFlash2 (--dflash2)", zorder=3)

    # Subtle vertical dividers separating packs
    for sep in (3.5, 7.5, 10.5, 13.5):
        ax1.axvline(sep, color=t["grid"], linestyle=":", linewidth=1.1, zorder=1)

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax1.set_ylim(0, 360)
    ax1.set_title("End-to-End Multi-Stream Decode: DFlash2 vs Inline MTP", fontsize=10.6, fontweight="semibold", pad=10)

    for bm, bd, vm, vd in zip(b_mtp, b_df2, mtp_vals, df2_vals):
        pct = (vd - vm) / vm * 100.0
        # Centered green/accent delta pill cleanly above the taller bar, value numbers side-by-side without touching
        ax1.text(
            bm.get_x() + bm.get_width() * 0.45, vm + 3.0,
            f"{vm:.0f}", ha="center", va="bottom",
            fontsize=6.5, fontweight="medium", color=t["muted"],
        )
        ax1.text(
            bd.get_x() + bd.get_width() * 0.55, vd + 3.0,
            f"{vd:.0f}", ha="center", va="bottom",
            fontsize=7.0, fontweight="bold", color=t["fg"],
        )
        ax1.text(
            (bm.get_x() + bd.get_x() + bd.get_width()) / 2, max(vm, vd) + 17.0,
            f"+{pct:.1f}%", ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=c_df2,
        )

    # Right panel: Draft round latency oseq_draft_all (nctx=2048) across L=1..16 lanes (before vs after v0.29.1)
    lanes = [1, 2, 4, 8, 16]
    gsq_after  = [2.51, 2.67, 3.34, 4.78, 9.12]
    fp8_after  = [3.53, 3.73, 4.23, 5.70, 9.06]
    gsq_before = [5.40, 9.00, 14.20, 24.50, 49.00]
    fp8_before = [7.00, 10.50, 16.00, 27.10, 54.20]

    style_ax(ax2, t, "both")
    ax2.set_xscale("log", base=2)
    c_gsq = t["models"]["Qwen4-GSQ"]
    c_fp8 = t["models"]["Qwen4-FP8"]

    ax2.plot(lanes, gsq_before, color=c_gsq, linestyle="--", linewidth=1.7, alpha=0.55, marker="o", markersize=4.5,
             label="GSQ before (F32 ring, 8-lane cap)")
    ax2.plot(lanes, fp8_before, color=c_fp8, linestyle="--", linewidth=1.7, alpha=0.55, marker="s", markersize=4.5,
             label="FP8 before (F32 ring, 8-lane cap)")
    ax2.plot(lanes, gsq_after, color=c_gsq, linewidth=2.4, marker="o", markersize=6.0, zorder=5,
             label="GSQ v0.29.1 (attn_df16 + 96K + 16-lane)")
    ax2.plot(lanes, fp8_after, color=c_fp8, linewidth=2.4, marker="s", markersize=6.0, zorder=5,
             label="FP8 v0.29.1 (attn_df16 + 96K + 16-lane)")

    ax2.annotate(
        "4.78 ms\n(5.1× faster)", xy=(8, 4.78), xytext=(4.8, 10.2),
        fontsize=7.5, fontweight="semibold", color=c_gsq, ha="center",
        arrowprops=dict(arrowstyle="->", color=c_gsq, lw=1.0, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        "9.1 ms @ L=16\n0.57 ms/agent\n(5.4–6.0×)", xy=(16, 9.12), xytext=(16.2, 19.5),
        fontsize=7.4, fontweight="semibold", color=t["fg"], ha="right",
        arrowprops=dict(arrowstyle="->", color=t["fg"], lw=1.0, shrinkA=2, shrinkB=4),
    )
    ax2.annotate(
        "49–54 ms\n(2× 8-lane passes)", xy=(16, 51.6), xytext=(6.2, 47.0),
        fontsize=7.3, color=t["muted"], ha="center",
        arrowprops=dict(arrowstyle="->", color=t["muted"], lw=0.9, shrinkA=2, shrinkB=4),
    )

    ax2.set_xticks(lanes)
    ax2.set_xticklabels(["1", "2", "4", "8", "16"], fontsize=9.0)
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_xlim(0.85, 22.0)
    ax2.set_ylim(0, 60)
    ax2.set_xlabel("Concurrent Agent Lanes (L)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax2.set_ylabel("Draft Round Wall Time (ms, lower is better)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax2.set_title("Draft Round Scaling (oseq_draft_all, nctx=2048)", fontsize=10.6, fontweight="semibold", pad=10)
    ax2.legend(loc="upper left", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=7.2)

    fig.suptitle(
        "Qwen4 DFlash2 (--dflash2): Multi-Stream Decode Speedup & 16-Lane Draft Scaling",
        fontsize=13.2, fontweight="bold", y=0.975, color=t["fg"],
    )
    ax1.legend(loc="upper left", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.3)
    fig.text(
        0.5, 0.015,
        "AMD Strix Halo 128 GB (performance) · osmos v0.29.2 · decode_bench.py (Qwen-tokenized 2K/128, ctx=32K; S=16 @ 48K) · 0 hash diffs (drafted == plain == MTP) · −1.15–1.55 GiB VRAM vs MTP",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"],
    )

    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.16)
    fig.savefig(OUT_DIR / f"dflash2_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 6: NVIDIA Blackwell (1x & 2x RTX 5090) Multi-Stream Decode & v0.38.6 Speedups
# ---------------------------------------------------------------------------
def make_blackwell_scaling(mode):
    t = THEMES[mode]
    setup_rc(t)

    fig = plt.figure(figsize=(23.2, 6.05), dpi=200)
    gs = gridspec.GridSpec(1, 2, width_ratios=[2.02, 1.0], wspace=0.19)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # Left panel: Best-of-mode aggregate decode scaling (1 vs 4 vs 8 streams, 0-ULP bit-exact, v0.38.6)
    labels = [
        "osmos35b\n35B QAT\n1×5090",
        "Qwen4-FP8\n--int4\n1×5090",
        "Qwen4-FP8\nLossless\n2×5090",
        "NemoChonk Q8\n95B MXFP4\n2×5090",
        "NemoChonk Q1\n95B IQ1_M\n1×5090",
        "NemoChonk BF16\n95B Lossless\n2×5090",
        "Muse-Glimmer\n30B Dense\n1×5090",
        "Hy4.1-flash\n180B INT4†\n2×5090",
        "NemoChonk BF16\n95B Offload*\n1×5090+CPU",
        "DS-1214-s Q5\n768B Stream*\n2×5090+CPU",
        "Hy4.1-flash\n180B INT4†\n1×5090+CPU",
        "DS-1214-s Q5\n768B Stream*\n1×5090+CPU",
        "DS-1214 Q2XL\n768B Stream*\n2×5090+CPU",
    ]
    is_int4 = ["--int4" in lb for lb in labels]
    # Best of drafted/plain per stream count (S=8=0 for S=4-only configs)
    s1 = [299.4,  326.6,  266.5, 329.5, 272.0, 249.7, 208.4, 106.5, 114.0,  71.7,  61.9,  46.3, 31.6]
    s4 = [792.3,  810.6,  685.9, 631.1, 557.4, 536.0, 505.1, 203.6, 172.0, 143.8, 133.7, 102.7, 94.9]
    s8 = [1276.8, 1260.4, 1111.1, 864.1, 831.5, 795.9, 685.2, 332.7, 188.7,   0.0,   0.0,   0.0,  0.0]

    x = np.arange(len(labels))
    w = 0.265
    b1 = ax1.bar(x - w, s1, width=w, color=t["s1"], label="1 stream", zorder=3)
    b4 = ax1.bar(x,     s4, width=w, color=t["s4"], label="4 streams", zorder=3)
    b8 = ax1.bar(x + w, s8, width=w, color=t["s8"], label="8 streams", zorder=3)
    for bars in (b1, b4, b8):
        for bar, flag in zip(bars, is_int4):
            if flag and bar.get_height() > 0:
                bar.set_hatch("///")
                bar.set_edgecolor(t["bg"])
                bar.set_linewidth(0.5)

    style_ax(ax1, t, "y")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5, fontweight="medium")
    ax1.set_ylabel("Aggregate Decode Throughput (tok/s)", fontsize=9.8, fontweight="semibold", labelpad=7)
    ax1.set_ylim(0, 1430)
    ax1.set_title("Multi-Stream Decode Scaling on 1× & 2× RTX 5090 (0-ULP Bit-Exact)", fontsize=10.5, fontweight="semibold", pad=10)

    for bars in (b1, b4, b8):
        for bar in bars:
            h = bar.get_height()
            if h <= 0:
                continue
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 13.0,
                f"{h:.0f}" if h >= 100 else f"{h:.1f}",
                ha="center", va="bottom", fontsize=6.5, fontweight="semibold", color=t["fg"],
            )

    # Right panel: v0.38.5 -> v0.38.6 Blackwell speedup across all 4 optimized families (higher is better)
    metrics = [
        "Hy4.1 180B (2×5090)\nDFly2.1 S=1",
        "DS-1214 Q2XL (2×5090)\nDSpark S=4",
        "DS-1214-s Q5 (2×5090)\nDSpark S=1",
        "DS-1214-s Q5 (2×5090)\nDSpark S=4",
        "Hy4.1 180B (2×5090)\nAuto-Skip S=8",
        "osmos35b (1×5090)\n4K Prefill",
        "Qwen4-FP8 (2×5090)\nDFlash2 S=1",
        "Nemo Q8 (2×5090)\n4K Prefill",
    ]
    v_before = [56.5,  51.4,  44.0,  97.7, 223.2, 7168.0, 182.2, 7470.2]
    v_after  = [106.5, 94.9,  71.7, 143.8, 324.9, 9953.9, 217.0, 8245.3]
    colors_r = [
        t["models"]["Hy4.1-flash"], t["models"]["DS-1214-Q2XL"], t["models"]["DS-1214-s"], t["models"]["DS-1214-s"],
        t["models"]["Hy4.1-flash"], t["models"]["osmos35b"], t["models"]["Qwen4-FP8"], t["models"]["NemoChonk-Q8"],
    ]
    speedups = [b / a for a, b in zip(v_before, v_after)]
    y2 = np.arange(len(metrics))[::-1]
    h2 = 0.35

    style_ax(ax2, t, "x")
    ax2.set_xscale("log")
    ax2.barh(y2 + h2 / 2, v_before, height=h2, color=t["muted"], alpha=0.52, label="v0.38.5 (before)", zorder=3)
    ax2.barh(y2 - h2 / 2, v_after,  height=h2, color=colors_r, zorder=3)
    # Proxy legend entry for v0.38.6
    h_r, l_r = ax2.get_legend_handles_labels()
    h_r.append(Patch(facecolor=t["models"]["Hy4.1-flash"], edgecolor="none", label="v0.38.6 (after)"))
    l_r.append("v0.38.6 (after)")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(metrics, fontsize=7.8, fontweight="semibold")
    ax2.set_xlim(25, 115000)
    ax2.set_xlabel("Throughput (tok/s, log scale — higher is better)", fontsize=9.3, fontweight="semibold", labelpad=6)
    ax2.set_title("v0.38.5 → v0.38.6 Blackwell Speedups (0-ULP)", fontsize=10.3, fontweight="semibold", pad=10)
    ax2.legend(handles=h_r, labels=l_r, loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=7.6)

    for yi, a, b, sp, col in zip(y2, v_before, v_after, speedups, colors_r):
        sa = f"{a/1000:.2f}K" if a >= 1000 else f"{a:.1f}"
        sb = f"{b/1000:.2f}K" if b >= 1000 else f"{b:.1f}"
        pct = (sp - 1.0) * 100.0
        tag = f"{sb}  ({sp:.2f}×)" if sp >= 1.25 else f"{sb}  (+{pct:.1f}%)"
        ax2.text(a * 1.10, yi + h2 / 2, sa, va="center", ha="left", fontsize=7.0, color=t["muted"], fontweight="medium")
        ax2.text(b * 1.10, yi - h2 / 2, tag, va="center", ha="left", fontsize=7.4, color=col, fontweight="bold")

    ax1.legend(
        handles=[
            Patch(facecolor=t["s1"], edgecolor="none", label="1 stream"),
            Patch(facecolor=t["s4"], edgecolor="none", label="4 streams"),
            Patch(facecolor=t["s8"], edgecolor="none", label="8 streams"),
            Patch(facecolor=t["muted"], edgecolor=t["bg"], hatch="///", label="Opt-in --int4 W4A4"),
        ],
        loc="upper right", frameon=True, facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.4,
    )
    fig.suptitle(
        "NVIDIA Blackwell (1× & 2× RTX 5090): Multi-Stream Scaling & v0.38.6 Speedups",
        fontsize=13.2, fontweight="bold", y=0.968, color=t["fg"],
    )
    fig.text(
        0.5, 0.012,
        "2× RTX 5090 (sm_120, 32 GB each) · Threadripper 7960X · 96 GB DDR5-6400 · Samsung 990 PRO · osmos v0.38.6 · 0-ULP bit-exact (drafted == plain == 1×GPU == 2×GPU)\n"
        "†Hy4.1-flash (180B INT4 + --picks): 106.5 S=1 DFly2.1, 324.9 S=8 auto-skip / 332.7 plain, 2,294 tok/s 4K PP  ·  "
        "*Auto-hybrid AVX-512 CPU + GPU offload on RAM-spilled 768B/180B packs  ·  -250 kernel spills (443 → 193)",
        ha="center", va="bottom", fontsize=7.2, color=t["muted"], linespacing=1.35,
    )

    fig.subplots_adjust(left=0.042, right=0.985, top=0.865, bottom=0.195)
    fig.savefig(OUT_DIR / f"blackwell_scaling-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 6b: NVIDIA Blackwell Long-Context Scaling (4K -> 1M, reused == 0)
# ---------------------------------------------------------------------------
def make_blackwell_depth(mode):
    t = THEMES[mode]
    setup_rc(t)

    # Measured fresh-prompt 0->D prefill & 64-tok plain decode (reused == 0, --no-slots --no-cache-prompt, v0.38.6)
    pp = {
        "Qwen4-FP8":      ([4, 16, 32, 64, 128, 256, 512, 1024], [9968.4, 9675.8, 9450.6, 9279.7, 9013.5, 8528.2, 7449.2, 6053.2]),
        "Qwen4-FP8-int4": ([4, 16, 32, 64, 128, 256, 512],       [8748.4, 8885.5, 8766.0, 8592.9, 8301.6, 7720.5, 6507.7]),
        "NemoChonk-Q8":   ([4, 16, 32, 64, 128, 256, 512, 1024], [8526.2, 8337.1, 8190.8, 8074.0, 7829.6, 7295.0, 6298.5, 4852.3]),
        "osmos35b":       ([4, 16, 32, 64, 128, 256, 512, 1024], [6419.1, 7016.1, 7132.5, 6991.3, 6775.8, 6387.4, 5527.7, 4417.3]),
        "NemoChonk-Q1":   ([4, 16, 32, 64, 128, 256, 512, 1024], [4972.1, 5037.4, 4931.2, 4867.8, 4740.3, 4483.7, 3985.2, 3216.5]),
        "Muse-Glimmer":   ([4, 16, 32, 64, 128, 256],            [6487.2, 5611.9, 5139.4, 4319.0, 3441.0, 2383.4]),
        "Hy4.1-flash":    ([4, 16, 32, 64, 128, 256, 512, 1024], [1899.5, 1904.1, 1894.7, 1881.7, 1856.9, 1802.8, 1713.3, 1527.9]),
        "DS-1214-s":      ([4, 16, 32, 64, 128, 256],            [ 986.8, 1536.6, 1684.6, 1777.8, 1799.0, 1788.2]),
    }
    dec = {
        "Qwen4-FP8":      ([4, 16, 32, 64, 128, 256, 512, 1024], [126.26, 126.58, 127.94, 126.05, 123.65, 118.69, 115.22, 109.02]),
        "Qwen4-FP8-int4": ([4, 16, 32, 64, 128, 256, 512],       [157.30, 159.13, 163.34, 160.02, 154.94, 149.61, 143.64]),
        "NemoChonk-Q8":   ([4, 16, 32, 64, 128, 256, 512, 1024], [195.11, 188.62, 185.19, 178.22, 168.36, 152.76, 131.28, 106.54]),
        "osmos35b":       ([4, 16, 32, 64, 128, 256, 512, 1024], [140.72, 145.19, 146.68, 144.20, 139.41, 134.56, 130.30, 122.93]),
        "NemoChonk-Q1":   ([4, 16, 32, 64, 128, 256, 512, 1024], [162.50, 156.17, 158.89, 153.73, 145.50, 134.50, 117.56,  98.59]),
        "Muse-Glimmer":   ([4, 16, 32, 64, 128, 256],            [ 86.78,  80.14,  80.06,  60.63,  60.48,  45.65]),
        "Hy4.1-flash":    ([4, 16, 32, 64, 128, 256, 512, 1024], [ 63.18,  55.19,  54.98,  56.42,  51.77,  51.77,  53.27,  48.86]),
        "DS-1214-s":      ([4, 16, 32, 64, 128, 256],            [ 40.32,  38.62,  37.22,  36.26,  35.43,  33.69]),
    }

    order = [
        "Qwen4-FP8", "Qwen4-FP8-int4", "NemoChonk-Q8", "osmos35b",
        "NemoChonk-Q1", "Muse-Glimmer", "Hy4.1-flash", "DS-1214-s",
    ]
    labels = {
        "Qwen4-FP8":      "Qwen4-FP8 (2×5090)",
        "Qwen4-FP8-int4": "Qwen4-FP8 --int4 (1×5090)",
        "NemoChonk-Q8":   "NemoChonk Q8 (2×5090)",
        "osmos35b":       "osmos35b (1×5090)",
        "NemoChonk-Q1":   "NemoChonk Q1 --kv-q4 (1×5090)",
        "Muse-Glimmer":   "Muse-Glimmer 30B (1×5090)",
        "Hy4.1-flash":    "Hy4.1-flash 180B (2×5090)",
        "DS-1214-s":      "DS-1214-s Q5 768B (2×5090)",
    }
    markers = {
        "Qwen4-FP8": "d", "Qwen4-FP8-int4": "^", "NemoChonk-Q8": "D", "osmos35b": "h",
        "NemoChonk-Q1": "v", "Muse-Glimmer": ">", "Hy4.1-flash": "o", "DS-1214-s": "H",
    }

    fig = plt.figure(figsize=(15.4, 6.2), dpi=200)
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.20)

    ax_pp = fig.add_subplot(outer[0])
    style_ax(ax_pp, t, "both")
    ax_pp.set_xscale("log", base=2)
    ax_pp.set_yscale("log")

    handles = []
    for name in order:
        col = t["models"][name]
        xs, ys = pp[name]
        ls = "-." if name.endswith("-int4") else "-"
        ln, = ax_pp.plot(
            xs, ys, color=col, linewidth=2.3, linestyle=ls,
            marker=markers[name], markersize=6.0, label=labels[name], zorder=5,
        )
        handles.append(ln)

    # Hand-tuned end-of-line tags (zero overlaps)
    pp_tags = {
        "Qwen4-FP8":      (1024, 6053.2, "6,053 (FP8 2×)",       (6,  2)),
        "NemoChonk-Q8":   (1024, 4852.3, "4,852 (Nemo Q8)",       (6,  4)),
        "osmos35b":       (1024, 4417.3, "4,417 (osmos35b 1×)",   (6, -6)),
        "NemoChonk-Q1":   (1024, 3216.5, "3,217 (Nemo Q1 1×)",    (6,  0)),
        "Muse-Glimmer":   ( 256, 2383.4, "2,383 @ 256K (Muse)",   (6,  0)),
        "Hy4.1-flash":    (1024, 1527.9, "1,528 (Hy4.1 180B)",    (6,  0)),
    }
    for name, (px, py, txt, (dx, dy)) in pp_tags.items():
        ax_pp.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center", ha="left",
        )
    # Clean callouts for mid-depth endpoints that sit near 1M curves
    ax_pp.annotate(
        "6,508 @ 512K (--int4)", xy=(512, 6507.7), xytext=(720, 9600), textcoords="data",
        fontsize=8.0, fontweight="semibold", color=t["models"]["Qwen4-FP8-int4"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["Qwen4-FP8-int4"], lw=0.85, alpha=0.8, shrinkA=2, shrinkB=4),
    )
    ax_pp.annotate(
        "1,788 @ 256K (DS 768B)", xy=(256, 1788.2), xytext=(155, 1180), textcoords="data",
        fontsize=8.0, fontweight="semibold", color=t["models"]["DS-1214-s"], va="center", ha="left",
        arrowprops=dict(arrowstyle="-", color=t["models"]["DS-1214-s"], lw=0.85, alpha=0.8, shrinkA=2, shrinkB=4),
    )

    ax_pp.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_pp.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_pp.xaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_xlim(3.3, 6200)
    yt_pp = [1000, 1500, 2000, 3000, 5000, 7500, 10000]
    ax_pp.set_yticks(yt_pp)
    ax_pp.set_yticklabels(["1K", "1.5K", "2K", "3K", "5K", "7.5K", "10K"], fontsize=8.8)
    ax_pp.yaxis.set_minor_locator(ticker.NullLocator())
    ax_pp.set_ylim(850, 12500)
    ax_pp.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_ylabel("Prompt Prefill Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_pp.set_title("Prompt Processing vs Context Depth (0 → D)", fontsize=10.8, fontweight="semibold", pad=10)

    # Right panel: Plain single-stream decode vs depth (4K -> 1M, log y)
    ax_dec = fig.add_subplot(outer[1])
    style_ax(ax_dec, t, "both")
    ax_dec.set_xscale("log", base=2)
    ax_dec.set_yscale("log")

    for name in order:
        col = t["models"][name]
        xs, ys = dec[name]
        ls = "-." if name.endswith("-int4") else "-"
        ax_dec.plot(
            xs, ys, color=col, linewidth=2.3, linestyle=ls,
            marker=markers[name], markersize=6.0, zorder=5,
        )

    dec_tags = {
        "Qwen4-FP8-int4": ( 512, 143.64, "143.6 @ 512K (--int4)", (6,  4)),
        "osmos35b":       (1024, 122.93, "122.9 @ 1M (osmos35b)", (6,  6)),
        "Qwen4-FP8":      (1024, 109.02, "109.0 @ 1M (FP8 2×)",   (6,  4)),
        "NemoChonk-Q8":   (1024, 106.54, "106.5 @ 1M (Nemo Q8)",  (6, -5)),
        "NemoChonk-Q1":   (1024,  98.59, "98.6 @ 1M (Nemo Q1)",   (6, -12)),
        "Hy4.1-flash":    (1024,  48.86, "48.9 @ 1M (Hy4.1)",     (6,  2)),
        "Muse-Glimmer":   ( 256,  45.65, "45.7 @ 256K (Muse)",    (6, -7)),
        "DS-1214-s":      ( 256,  33.69, "33.7 @ 256K (DS 768B)", (6,  0)),
    }
    for name, (px, py, txt, (dx, dy)) in dec_tags.items():
        ax_dec.annotate(
            txt, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.0, fontweight="semibold", color=t["models"][name], va="center", ha="left",
        )
    # 4K start callouts on top curves
    ax_dec.annotate("195.1", xy=(4, 195.11), xytext=(0, 7), textcoords="offset points",
                    fontsize=7.8, fontweight="semibold", color=t["models"]["NemoChonk-Q8"], ha="center")
    ax_dec.annotate("162.5", xy=(4, 162.50), xytext=(-1, 7), textcoords="offset points",
                    fontsize=7.6, fontweight="semibold", color=t["models"]["NemoChonk-Q1"], ha="center")
    ax_dec.annotate("86.8", xy=(4, 86.78), xytext=(0, 7), textcoords="offset points",
                    fontsize=7.6, fontweight="semibold", color=t["models"]["Muse-Glimmer"], ha="center")

    yt_dec = [30, 40, 50, 60, 80, 100, 125, 150, 200]
    ax_dec.set_yticks(yt_dec)
    ax_dec.set_yticklabels(["30", "40", "50", "60", "80", "100", "125", "150", "200"], fontsize=8.8)
    ax_dec.yaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_ylim(28, 235)
    ax_dec.set_xticks([4, 16, 32, 64, 128, 256, 512, 1024])
    ax_dec.set_xticklabels(["4K", "16K", "32K", "64K", "128K", "256K", "512K", "1M"], fontsize=8.8)
    ax_dec.xaxis.set_minor_locator(ticker.NullLocator())
    ax_dec.set_xlim(3.3, 6800)
    ax_dec.set_xlabel("Context Depth (tokens)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_ylabel("Plain Decode Speed (tok/s, log scale)", fontsize=9.8, fontweight="semibold", labelpad=6)
    ax_dec.set_title("Single-Stream Plain Decode vs Context Depth", fontsize=10.8, fontweight="semibold", pad=10)

    fig.suptitle(
        "NVIDIA Blackwell (1× & 2× RTX 5090): Context-Depth Scaling (4K → 1M)",
        fontsize=13.5, fontweight="bold", y=0.975, color=t["fg"],
    )
    fig.legend(
        handles=handles, labels=[labels[n] for n in order],
        loc="upper center", bbox_to_anchor=(0.5, 0.922),
        ncol=4, frameon=False, fontsize=8.1, handlelength=1.8, columnspacing=1.3,
    )
    fig.text(
        0.5, 0.014,
        "2× RTX 5090 (sm_120, 32 GB each) · osmos v0.38.6 · fresh 0→D prompt prefill + 64-tok plain decode (--no-slots --no-cache-prompt, reused == 0)\n"
        "osmos35b (28.3 GiB) & NemoChonk Q1 --kv-q4 fit full 1M context on a single RTX 5090 · Qwen4-FP8 (2×5090) prefills 1M tokens in 173 s at 6,053 tok/s",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"], linespacing=1.4,
    )

    fig.subplots_adjust(left=0.056, right=0.985, top=0.765, bottom=0.165)
    fig.savefig(OUT_DIR / f"blackwell_depth-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 7: NVIDIA Blackwell Single-Stream Coding Session Replay Speed (osmos-api)
# ---------------------------------------------------------------------------
def make_blackwell_session(mode):
    t = THEMES[mode]
    setup_rc(t)

    # (label, color_key, drafted_tps, plain_tps_or_None, is_int4, note)
    rows = [
        ("NemoChonk Q1 (95B · 1×5090)",     "NemoChonk-Q1",   284.5, 219.6, False, "284.5 tok/s  ·  4.9 s wall · 0.16 s TTFT p50 · 8/8 in-place · plain 219.6 (8/8 exact)"),
        ("NemoChonk Q8 (95B · 2×5090)",     "NemoChonk-Q8",   272.9, None,  False, "272.9 tok/s  ·  5.7 s wall · 0.13 s TTFT p50 · 8/8 in-place · inline MTP"),
        ("osmos35b (35B · 1×5090)",         "osmos35b",       251.3, 155.7, False, "251.3 tok/s  ·  5.5 s wall · 0.13 s TTFT p50 · 8/8 in-place · plain 155.7 (8/8 exact)"),
        ("Qwen4-FP8 --int4 (35B · 1×5090)", "Qwen4-FP8-int4", 249.2, 159.0, True,  "249.2 tok/s  ·  7.5 s wall · 0.26 s TTFT p50 · W4A4 + MTP · plain 159.0 (8/8 exact)"),
        ("Qwen4-FP8 (35B · 2×5090)",        "Qwen4-FP8",      221.6, None,  False, "221.6 tok/s  ·  8.5 s wall · 0.27 s TTFT p50 · lossless FP8 · inline MTP"),
        ("NemoChonk BF16 (95B · 2×5090*)",  "NemoChonk",      210.1, None,  False, "210.1 tok/s  ·  7.2 s wall · 0.16 s TTFT p50 · lossless BF16 + 24T CPU · 8/8 in-place"),
        ("Muse-Glimmer (30B · 1×5090)",     "Muse-Glimmer",   193.4, 89.6,  False, "193.4 tok/s  ·  7.8 s wall · 0.13 s TTFT p50 · 8/8 in-place · plain 89.6 (2.16×, 8/8 exact)"),
        ("NemoChonk BF16 (95B · 1×5090*)",  "NemoChonk-Q5",   118.5, None,  False, "118.5 tok/s  · 17.8 s wall · 0.76 s TTFT p50 · 29+29 GiB offload · 8/8 == 2×5090"),
        ("DS-1214-s Q5 (768B · 2×5090*)",   "DS-1214-s",       51.8, None,  False, "51.8 tok/s   · 51.8 s wall · 1.75 s TTFT p50 · 58.5+37.9 GiB + NVMe · 8/8 in-place"),
        ("DS-1214-s Q5 (768B · 1×5090*)",   "DS-1214-UD",      33.4, None,  False, "33.4 tok/s   · 66.8 s wall · 1.94 s TTFT p50 · single 5090 + 24T CPU · 8/8 == 2×5090"),
        ("DS-1214 Q2XL (768B · 2×5090*)",   "DS-1214",         30.4, None,  False, "30.4 tok/s   · 94.6 s wall · 3.51 s TTFT p50 · 58.5+79.3 GiB + NVMe · 8/8 in-place"),
        ("DS-1214 Q2XL (768B · 1×5090*)",   "DS-1214-Q2XL",    22.6, None,  False, "22.6 tok/s   · 125.4 s wall · 5.56 s TTFT p50 · single 5090 + 24T CPU · 8/8 == 2×5090"),
    ]

    fig, ax = plt.subplots(figsize=(15.8, 7.0), dpi=200)
    style_ax(ax, t, "x")
    y = np.arange(len(rows))[::-1]
    bars = ax.barh(
        y, [r[2] for r in rows], height=0.64,
        color=[t["models"][r[1]] for r in rows], zorder=3, edgecolor="none",
    )
    for bar, r in zip(bars, rows):
        if r[4]:
            bar.set_hatch("///")
            bar.set_edgecolor(t["bg"])
            bar.set_linewidth(0.6)

    py = [yi for yi, r in zip(y, rows) if r[3] is not None]
    px = [r[3] for r in rows if r[3] is not None]
    ax.scatter(
        px, py, marker="D", s=46,
        facecolor=t["bg"], edgecolor=t["fg"], linewidth=1.6, zorder=5,
        label="Plain decode (drafter off, 8/8 bit-exact vs drafted)",
    )
    int4_patch = Patch(facecolor=t["models"]["Qwen4-FP8-int4"], edgecolor=t["bg"], hatch="///",
                       label="Opt-in --int4 W4A4 (0-ULP bit-exact)")
    h_leg, l_leg = ax.get_legend_handles_labels()
    h_leg.append(int4_patch)
    l_leg.append(int4_patch.get_label())

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.8, fontweight="semibold")
    ax.set_xlim(0, 645)
    ax.set_xlabel("Median Coding-Session Decode Speed (tok/s)", fontsize=9.6, fontweight="semibold", labelpad=6)
    ax.legend(handles=h_leg, labels=l_leg, loc="lower right", frameon=True,
              facecolor=t["bg"], edgecolor=t["spine"], fontsize=8.0)

    for bar, r in zip(bars, rows):
        ax.text(
            bar.get_width() + 6.5, bar.get_y() + bar.get_height() / 2,
            r[5], va="center", ha="left", fontsize=7.8, fontweight="medium", color=t["fg"],
        )

    fig.suptitle(
        "NVIDIA Blackwell (1× & 2× RTX 5090): Coding Session Replay Speed (osmos-api)",
        fontsize=13.0, fontweight="bold", y=0.968, color=t["fg"],
    )
    fig.text(
        0.5, 0.014,
        "osmos v0.37.1 · tools/serve/session_bench.py --fast (8-step real multi-turn rig coding session, greedy, 0 loops, 8/8 parsed) · *with 24T CPU offload · 100% 0-ULP (drafted == plain == 1×GPU == 2×GPU)",
        ha="center", va="bottom", fontsize=7.5, color=t["muted"],
    )

    fig.subplots_adjust(left=0.21, right=0.985, top=0.905, bottom=0.105)
    fig.savefig(OUT_DIR / f"blackwell_session-{mode}.png", dpi=200, facecolor=t["bg"])
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("light", "dark"):
        make_multi_stream(mode)
        make_low_power_70w(mode)
        make_depth_scaling(mode)
        make_session_speed(mode)
        make_quality_eval(mode)
        make_dflash2_scaling(mode)
        make_blackwell_scaling(mode)
        make_blackwell_depth(mode)
        make_blackwell_session(mode)
    print(f"Generated 18 charts in {OUT_DIR}")


if __name__ == "__main__":
    main()
