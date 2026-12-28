"""Figura didática, em português: como um traço de treino é montado na receita do Yang e na nossa receita B.
Uso: python codigo/didatico.py"""

import matplotlib.pyplot as plt
import numpy as np

from dados import LOCAL_BANK, STATISTICAL_WAVELET, colour, marmousi_reflectivity
from figuras import BLUE, FIGURES, GRID, INK, MUTED, YELLOW, style
from wavelets import DT_MS, YANG_FREQUENCIES, mean_frequency, wavelet_set

TRACE = 400
SEGMENT = slice(150, 400)
BETA = 0.7
NOISE_DB = 10
SHOWN_DILATIONS = [20, 30, 40, 50]
LOCAL_SHOWN = [0, 1, 20, 21]


def blur(reflectivity, wavelet, rng):
    clean = np.convolve(reflectivity, wavelet, mode="same")
    noise = np.convolve(rng.normal(size=reflectivity.size), wavelet, mode="same")
    noise *= np.linalg.norm(clean) / np.linalg.norm(noise) * 10 ** (-NOISE_DB / 20)
    return clean + noise


def trace_panel(ax, values, color, title):
    time_ms = np.arange(values.size) * DT_MS
    ax.plot(time_ms, values / np.abs(values).max(), color=color, linewidth=1.1)
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.set_xlim(time_ms[0], time_ms[-1])
    ax.set_ylim(-1.15, 1.15)
    ax.set_yticks([])
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    style(ax)


def main():
    rng = np.random.default_rng(1)
    reflectivity = marmousi_reflectivity()[TRACE]
    blue = colour(reflectivity[None], np.array([BETA]))[0]
    yang_bank = wavelet_set(np.load(STATISTICAL_WAVELET))
    local = np.load(LOCAL_BANK)
    yang_wavelet = yang_bank[1 + list(YANG_FREQUENCIES).index(30)]
    our_wavelet = local[LOCAL_SHOWN[1]] / np.abs(local[LOCAL_SHOWN[1]]).max()
    time_ms = (np.arange(yang_bank.shape[1]) - yang_bank.shape[1] // 2) * DT_MS
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.4), gridspec_kw={"width_ratios": [1, 1.5, 1.5]})
    ax = axes[0, 0]
    for nominal in SHOWN_DILATIONS:
        wavelet = yang_bank[1 + list(YANG_FREQUENCIES).index(nominal)]
        ax.plot(time_ms, wavelet, color=BLUE, linewidth=1, alpha=0.4 + 0.6 * (nominal == 30), label=f"esticada/comprimida: {mean_frequency(wavelet):.0f} Hz" + (" (usada em c)" if nominal == 30 else ""))
    ax.plot(time_ms, yang_bank[0], color=INK, linewidth=1.8, label=f"wavelet estatística: {mean_frequency(yang_bank[0]):.0f} Hz")
    ax.set_title("(a) banco do Yang: a mesma forma,\nesticada e comprimida (17 wavelets)", color=INK, fontsize=10, loc="left")
    ax = axes[1, 0]
    for index, line in zip(LOCAL_SHOWN, ("-", "--", "-", "--")):
        wavelet = local[index] / np.abs(local[index]).max()
        half = "topo" if index % 2 == 0 else "base"
        ax.plot(time_ms, wavelet, color=YELLOW, linestyle=line, linewidth=1.8 if index == LOCAL_SHOWN[1] else 1, label=f"região {index // 2 + 1}, {half}: {mean_frequency(wavelet):.0f} Hz" + (" (usada em f)" if index == LOCAL_SHOWN[1] else ""))
    ax.set_title("(d) nosso banco: wavelets locais do campo\n(32 regiões × topo e base, 64 wavelets)", color=INK, fontsize=10, loc="left")
    for ax in axes[:, 0]:
        ax.set_xlim(-80, 80)
        ax.set_ylim(-0.55, 2.1)
        ax.set_yticks([])
        ax.axhline(0, color=GRID, linewidth=0.8)
        ax.legend(frameon=False, fontsize=7.5, loc="upper center")
        style(ax)
    axes[1, 0].set_xlabel("tempo (ms)", color=INK)
    trace_panel(axes[0, 1], reflectivity[SEGMENT], INK, "(b) refletividade do Marmousi, como está: as camadas")
    trace_panel(axes[0, 2], blur(reflectivity, yang_wavelet, rng)[SEGMENT], BLUE, "(c) traço de treino = (b) borrada por uma wavelet de (a) + ruído")
    trace_panel(axes[1, 1], blue[SEGMENT], INK, "(e) a mesma refletividade, deixada azul: mais detalhe fino")
    trace_panel(axes[1, 2], blur(blue, our_wavelet, rng)[SEGMENT], YELLOW, "(f) traço de treino = (e) borrada por uma wavelet de (d) + ruído")
    for ax in axes[1, 1:]:
        ax.set_xlabel("tempo (ms)", color=INK)
    fig.text(0.005, 0.73, "receita do Yang", rotation=90, color=INK, fontsize=11, va="center", weight="bold")
    fig.text(0.005, 0.27, "nossa receita B", rotation=90, color=INK, fontsize=11, va="center", weight="bold")
    fig.text(0.5, 0.005, "A rede aprende a ir de (c) para (b), ou de (f) para (e). Na receita mista, metade dos traços vem de cada linha.", color=MUTED, fontsize=9, ha="center")
    fig.tight_layout(rect=(0.015, 0.03, 1, 1))
    fig.savefig(FIGURES / "didatico_receitas.png", dpi=200)
    print("written", FIGURES / "didatico_receitas.png")


if __name__ == "__main__":
    main()
