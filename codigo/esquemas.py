"""Schematic figures of the short paper (English): flowchart of the proposed workflow and the complete architecture.

Blue outline: parts of the PASDNet of Yang et al. (2025). Yellow: what this work adds (local wavelets of the coloured
MLP, mixed training recipe and symmetric inference). Saída em figuras/. Uso: python codigo/esquemas.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

from figuras import BLUE, FIGURES, GRID, INK, MUTED, YELLOW

BLUE_TINT = "#e3eefa"
YELLOW_TINT = "#fdf0d0"
NEUTRAL_TINT = "#f4f3f0"
STYLES = {"yang": (BLUE, BLUE_TINT), "ours": (YELLOW, YELLOW_TINT), "neutral": (MUTED, NEUTRAL_TINT)}


def box(ax, x, y, width, height, text, kind, size=8.5, weight="normal"):
    """Rounded box with centred text; returns its (left, right, bottom, top, centre x, centre y)."""
    edge, face = STYLES[kind]
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.2,rounding_size=0.8", facecolor=face, edgecolor=edge, linewidth=1.4))
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size, color=INK, weight=weight, linespacing=1.35)
    return {"left": x, "right": x + width, "bottom": y, "top": y + height, "cx": x + width / 2, "cy": y + height / 2}


def arrow(ax, start, end, color=INK, style="-|>", dashed=False, connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11, color=color, linewidth=1.2, linestyle="--" if dashed else "-", connectionstyle=connection, shrinkA=2, shrinkB=2))


def legend(fig, y):
    handles = [Patch(facecolor=BLUE_TINT, edgecolor=BLUE, label="PASDNet of Yang et al. (2025)"), Patch(facecolor=YELLOW_TINT, edgecolor=YELLOW, label="added in this work"), Patch(facecolor=NEUTRAL_TINT, edgecolor=MUTED, label="data")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y), ncol=3, frameon=False, fontsize=9)


def flowchart():
    fig, ax = plt.subplots(figsize=(12, 4.6))
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 46)
    ax.axis("off")
    field = box(ax, 1, 16, 13, 12, "Field seismic\n(Marlim)", "neutral")
    statistical = box(ax, 19, 28, 23, 12, "Statistical wavelet\nsingle, zero phase (43 Hz)\n+ dilations 20–50 Hz", "yang")
    mlp = box(ax, 19, 3, 23, 15, "Coloured MLP\nretrained with blue reflectivity\nlocal wavelets per region\nand time window (43 → 26 Hz)", "ours")
    recipe_a = box(ax, 47, 28, 21, 12, "Recipe A (50% of traces)\nwhite $r$ $\\ast$ statistical bank", "yang")
    marmousi = box(ax, 47, 19.5, 21, 5, "Marmousi II reflectivity (90%)", "neutral", size=8)
    recipe_b = box(ax, 47, 3, 21, 13, "Recipe B (50% of traces)\nblue $r$ ($f^{\\beta}$, $\\beta \\in [0.25, 1]$)\n$\\ast$ MLP local bank", "ours")
    training = box(ax, 73, 12, 20, 20, "PASDNet training\n1D U-Net\nphysics-assisted loss\n+ noise 0–20 dB,\npolarity and time reversal", "yang")
    inference = box(ax, 98, 25, 21, 15, "Symmetric inference\n$\\hat{r} = \\frac{1}{4}[f(s) - f(-s)$\n$+ Rf(Rs) - Rf(-Rs)]$", "ours")
    output = box(ax, 98, 4, 21, 12, "Reflectivity\nMarmousi held-out block,\nblind Marlim wells", "neutral")
    arrow(ax, (field["right"], field["cy"] + 3), (statistical["left"], statistical["cy"]))
    arrow(ax, (field["right"], field["cy"] - 3), (mlp["left"], mlp["cy"]))
    arrow(ax, (statistical["right"], statistical["cy"]), (recipe_a["left"], recipe_a["cy"]))
    arrow(ax, (mlp["right"], mlp["cy"] - 1), (recipe_b["left"], recipe_b["cy"] - 1))
    arrow(ax, (marmousi["cx"], marmousi["top"]), (marmousi["cx"], recipe_a["bottom"]))
    arrow(ax, (marmousi["cx"], marmousi["bottom"]), (marmousi["cx"], recipe_b["top"]))
    arrow(ax, (recipe_a["right"], recipe_a["cy"]), (training["left"], training["cy"] + 5))
    arrow(ax, (recipe_b["right"], recipe_b["cy"]), (training["left"], training["cy"] - 5))
    arrow(ax, (training["right"], training["cy"] + 4), (inference["left"], inference["cy"]))
    arrow(ax, (inference["cx"], inference["bottom"]), (inference["cx"], output["top"]))
    ax.text(95.5, 33.5, "$f$", fontsize=10, color=INK, ha="center")
    ax.text(30.5, 43, "wavelet estimation", fontsize=9, color=MUTED, ha="center")
    ax.text(57.5, 43, "training data", fontsize=9, color=MUTED, ha="center")
    ax.text(83, 43, "network", fontsize=9, color=MUTED, ha="center")
    ax.text(108.5, 43, "application", fontsize=9, color=MUTED, ha="center")
    legend(fig, 0.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIGURES / "14_fluxograma.png", dpi=250)


def unet_panel(ax):
    """1D U-Net of the PASDNet: blocks with height proportional to the trace length and width to log2 of the channels."""
    ax.set_xlim(-1.5, 15.5)
    ax.set_ylim(-9.0, 2.2)
    ax.axis("off")
    channels = [16, 32, 64, 128, 256]
    lengths = [512, 256, 128, 64, 32]
    heights = [1.9, 1.45, 1.1, 0.85, 0.65]
    widths = [0.35 + 0.12 * k for k in range(5)]
    step = 1.75
    centres = {}
    for level in range(5):
        y = -level * step
        sides = [("enc", 1.4 + level * 1.15)] if level == 4 else [("enc", 1.4 + level * 1.15), ("dec", 12.6 - level * 1.15)]
        for side, x in sides:
            width, height = widths[level], heights[level]
            ax.add_patch(FancyBboxPatch((x - width / 2, y - height / 2), width, height, boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=BLUE_TINT, edgecolor=BLUE, linewidth=1.2))
            ax.text(x, y - height / 2 - 0.28, f"{channels[level]} × {lengths[level]}", ha="center", va="top", fontsize=7.5, color=INK)
            centres[side, level] = (x, y, width, height)
    for level in range(4):
        x0, y0, w0, h0 = centres["enc", level]
        x1, y1, w1, h1 = centres["enc", level + 1]
        arrow(ax, (x0, y0 - h0 / 2 - 0.55), (x1 - w1 / 2 - 0.05, y1 + 0.15), color=BLUE, connection="arc3,rad=0.25")
        xd, yd, wd, hd = centres["dec", level]
        source = centres["enc", 4] if level == 3 else centres["dec", level + 1]
        arrow(ax, (source[0] + source[2] / 2 + 0.05, source[1] + 0.15), (xd, yd - hd / 2 - 0.55), color=MUTED, connection="arc3,rad=0.25")
        arrow(ax, (x0 + w0 / 2 + 0.1, y0), (xd - wd / 2 - 0.1, yd), color=GRID, dashed=True)
    x0, y0, w0, h0 = centres["enc", 0]
    xd, yd, wd, hd = centres["dec", 0]
    ax.text(-1.2, y0, "trace $s$\n1 × 512", ha="center", va="center", fontsize=8, color=INK)
    arrow(ax, (-0.55, y0), (x0 - w0 / 2 - 0.1, y0))
    ax.text(0.55, y0 + 0.25, "conv 3", ha="center", fontsize=7, color=MUTED)
    ax.text(15.1, yd, "$\\hat{r}$\n1 × 512", ha="center", va="center", fontsize=8, color=INK)
    arrow(ax, (xd + wd / 2 + 0.1, yd), (14.6, yd))
    ax.text(13.85, yd + 0.25, "conv 1", ha="center", fontsize=7, color=MUTED)
    ax.text(7.0, 1.55, "copy and concatenate (skip connections)", ha="center", fontsize=8, color=MUTED)
    notes = "block: [conv1d (kernel 3) → batch norm → ReLU] × 2      down: max pool /2      up: transposed conv ×2      680,833 parameters"
    ax.text(7.0, -8.75, notes, ha="center", fontsize=7.8, color=MUTED)
    ax.set_title("(a) PASDNet: 1D U-Net applied trace by trace (channels × samples)", color=INK, fontsize=10, loc="left")


def training_panel(ax):
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 40)
    ax.axis("off")
    data = box(ax, 1, 24, 15, 12, "training trace $s$\nRecipe A or B\n(+ wavelet $w$, label $r$)", "neutral", size=8)
    network = box(ax, 21, 25, 11, 10, "PASDNet\n$f$", "yang", size=9)
    forward = box(ax, 37, 25, 12, 10, "$\\hat{s} = w \\ast \\hat{r}$\n(convolution)", "yang", size=8.5)
    loss = box(ax, 8, 4, 46, 12, "$\\mathcal{L} = \\|w \\ast \\hat{r} - s\\|^2 + \\lambda_1 \\|\\hat{r} - r\\|^2 + \\lambda_2 \\|\\hat{r}\\|_1$\nphysics + label + sparsity,   $\\lambda_1 = 10$,   $\\lambda_2 = 10^{-4}$\n70 epochs, 3 seeds", "yang", size=8.5)
    arrow(ax, (data["right"], data["cy"]), (network["left"], network["cy"]))
    arrow(ax, (network["right"], network["cy"]), (forward["left"], forward["cy"]))
    ax.text(34.5, 31.5, "$\\hat{r}$", fontsize=9, ha="center", color=INK)
    arrow(ax, (forward["cx"], forward["bottom"]), (forward["cx"], loss["top"]))
    arrow(ax, (network["cx"], network["bottom"]), (network["cx"], loss["top"]))
    arrow(ax, (data["cx"], data["bottom"]), (data["cx"] + 2, loss["top"]))
    ax.set_title("(b) training with the physics-assisted loss", color=INK, fontsize=10, loc="left")


def symmetry_panel(ax):
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 40)
    ax.axis("off")
    source = box(ax, 0.5, 15, 8, 8, "field\ntrace $s$", "neutral", size=8)
    inputs = ["$s$", "$-s$", "$Rs$", "$-Rs$"]
    outputs = ["$f(s)$", "$-f(-s)$", "$Rf(Rs)$", "$-Rf(-Rs)$"]
    rows = [33, 24, 15, 6]
    mean = box(ax, 48, 14, 11, 10, "mean\n$\\hat{r}$", "ours", size=9)
    for text_in, text_out, y in zip(inputs, outputs, rows):
        left = box(ax, 13, y - 2, 7, 4.5, text_in, "ours", size=8)
        network = box(ax, 24, y - 2, 7, 4.5, "$f$", "yang", size=8.5)
        right = box(ax, 35, y - 2, 9.5, 4.5, text_out, "ours", size=8)
        arrow(ax, (source["right"], source["cy"]), (left["left"], left["cy"]))
        arrow(ax, (left["right"], left["cy"]), (network["left"], network["cy"]))
        arrow(ax, (network["right"], network["cy"]), (right["left"], right["cy"]))
        arrow(ax, (right["right"], right["cy"]), (mean["left"], mean["cy"]))
    ax.text(27.5, 38.5, "same weights", ha="center", fontsize=8, color=MUTED)
    ax.text(30, 0.2, "$R$: time reversal. The average is odd in polarity and commutes with $R$, as the deconvolution\nwith a zero-phase wavelet; no retraining, 4 passes of the network.", ha="center", fontsize=7.5, color=MUTED)
    ax.set_title("(c) symmetric inference", color=INK, fontsize=10, loc="left")


def architecture():
    fig = plt.figure(figsize=(12, 8.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.15, 1])
    unet_panel(fig.add_subplot(grid[0, :]))
    training_panel(fig.add_subplot(grid[1, 0]))
    symmetry_panel(fig.add_subplot(grid[1, 1]))
    legend(fig, 0.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIGURES / "15_arquitetura.png", dpi=250)


if __name__ == "__main__":
    flowchart()
    architecture()
