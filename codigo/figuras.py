"""Figuras do paper, a partir de resultados/ e bancos/. As do paper vão em inglês (o EAGE exige); 12 e 13 também em português.

12   Yang × nossa: Marmousi por wavelet e poços do Marlim
13   seção do Marmousi (Fig. 2 sugerida)
16   wavelets do Yang × locais da MLP colorida: forma, espectro e frequência com o tempo no Marlim
17   bancos de treino do Yang e o nosso
Paleta: Yang/PASDNet em azul, nossa em amarelo, verdade em tinta. Uso: python codigo/figuras.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bancos import FREQUENCY_STARTS, FREQUENCY_WINDOW
from dados import LOCAL_BANK, MLP_WAVELET, ROOT, STATISTICAL_WAVELET
from wavelets import DT_MS, dilated_to, mean_frequency, wavelet_set

RESULTS = ROOT / "resultados"
FIGURES = ROOT / "figuras"
FREQUENCIES = ROOT / "bancos/frequencias_colorida.npy"
TIME_WINDOW_MS = (1900, 4300)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, YELLOW = "#2a78d6", "#eb6834", "#eda100"
YANG_COLORS = {"PASDNet": BLUE, "nossa": YELLOW}
NAMES = {"PASDNet do paper (Yang)": "PASDNet", "misto + simetria (nossa)": "nossa"}
MARMOUSI_SCENARIOS = ["estatística 43 Hz", "MLP representativa 34 Hz", "não estacionária 48 a 32 Hz", "não estacionária 43 a 26 Hz (MLP colorida)"]
WELL_ORDER = {"1-BRSA-15-RJS": "1-BRSA-15", "6-BRSA-817-RJS": "6-BRSA-817", "4-MLL-4-RJS": "4-MLL-4", "9-MLL-33D-RJS": "9-MLL-33D"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


YANG_TEXT = {
    "pt": {
        "labels": {"PASDNet": "PASDNet (Yang et al., 2025), wavelet estatística única", "nossa": "nossa: misto + simetria"},
        "scenarios": ["estatística\n43 Hz", "MLP\n34 Hz", "variável\n48 a 32 Hz", "variável\n43 a 26 Hz"],
        "mean": "média dos 4",
        "ylabel_a": "r com a refletividade verdadeira",
        "title_a": "(a) Marmousi II, bloco fora do treino (média de 5, 10 e 20 dB)",
        "ylabel_b": "r com a refletividade do poço",
        "title_b": "(b) Marlim, poços cegos",
        "note": "barras de erro: desvio padrão entre 3 treinos",
        "file": "12_yang_vs_nossa.png",
    },
    "en": {
        "labels": {"PASDNet": "PASDNet (Yang et al., 2025), single statistical wavelet", "nossa": "ours: mixed recipe + symmetry"},
        "scenarios": ["statistical\n43 Hz", "MLP\n34 Hz", "time-varying\n48 to 32 Hz", "time-varying\n43 to 26 Hz"],
        "mean": "mean of 4",
        "ylabel_a": "r with the true reflectivity",
        "title_a": "(a) Marmousi II, block unseen in training (mean of 5, 10 and 20 dB)",
        "ylabel_b": "r with the well reflectivity",
        "title_b": "(b) Marlim, blind wells",
        "note": "error bars: standard deviation over 3 trainings",
        "file": "12_yang_vs_ours_en.png",
    },
}


def figure_yang(language):
    text = YANG_TEXT[language]
    marmousi = pd.read_csv(RESULTS / "marmousi.csv").replace(NAMES)
    by_seed = marmousi.groupby(["wavelet", "método", "semente"])["r"].mean().groupby(["wavelet", "método"]).agg(["mean", "std"])
    wells = pd.read_csv(RESULTS / "pocos.csv").replace(NAMES)
    wells = wells[wells["método"].isin(YANG_COLORS)]
    per_seed = wells.groupby(["poço", "método", "semente"])["r"].mean()
    mean_of_wells = per_seed.groupby(["método", "semente"]).mean()
    well_stats = per_seed.groupby(["poço", "método"]).agg(["mean", "std"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    for k, (method, color) in enumerate(YANG_COLORS.items()):
        x = np.arange(len(MARMOUSI_SCENARIOS)) + (k - 0.5) * 0.18
        stats = [by_seed.loc[(name, method)] for name in MARMOUSI_SCENARIOS]
        ax.errorbar(x, [s["mean"] for s in stats], [s["std"] for s in stats], color=color, marker="o", markersize=8, linewidth=0, elinewidth=1.5, capsize=3, label=text["labels"][method])
    ax.set_xticks(range(len(MARMOUSI_SCENARIOS)), text["scenarios"])
    ax.set_ylim(0.9, 0.96)
    ax.set_xlim(-0.5, len(MARMOUSI_SCENARIOS) - 0.5)
    ax.set_ylabel(text["ylabel_a"], color=INK)
    ax.set_title(text["title_a"], color=INK, fontsize=10)
    style(ax)
    ax = axes[1]
    groups = [*WELL_ORDER.values(), text["mean"]]
    for k, (method, color) in enumerate(YANG_COLORS.items()):
        x = np.arange(len(groups)) + (k - 0.5) * 0.38
        means = [well_stats.loc[(well, method), "mean"] for well in WELL_ORDER] + [mean_of_wells[method].mean()]
        spread = [well_stats.loc[(well, method), "std"] for well in WELL_ORDER] + [mean_of_wells[method].std()]
        ax.bar(x, means, 0.36, color=color, label=text["labels"][method])
        ax.errorbar(x, means, spread, color=INK, linewidth=0, elinewidth=1, capsize=3)
    ax.axvline(len(WELL_ORDER) - 0.5, color=GRID, linewidth=1)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel(text["ylabel_b"], color=INK)
    ax.set_title(text["title_b"], color=INK, fontsize=10)
    style(ax)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2, frameon=False, fontsize=9)
    fig.text(0.5, 0.005, text["note"], color=MUTED, fontsize=8, ha="center")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGURES / text["file"], dpi=200)


MARMOUSI_FIRST_MS = 560
MARMOUSI_ZOOM = slice(320, 448)
MARMOUSI_TRACE = 51
SECTION_TEXT = {
    "pt": {
        "panels": ["(a) refletividade verdadeira", "(b) sísmica: wavelet de 43 a 26 Hz, 10 dB", "(c) PASDNet (Yang): r = {:.3f}", "(d) nossa: r = {:.3f}"],
        "zoom": ["(e) verdadeira, zoom", "(f) Yang, zoom: r = {:.3f}", "(g) nossa, zoom: r = {:.3f}"],
        "trace": "(h) traço {}, zoom",
        "legend": ["verdadeira", "PASDNet (Yang)", "nossa: misto + simetria"],
        "time": "tempo (ms)",
        "traces": "traço do bloco de teste",
        "title": "Marmousi II, bloco fora do treino das duas redes",
        "file": "13_marmousi_secao.png",
    },
    "en": {
        "panels": ["(a) true reflectivity", "(b) seismic: wavelet from 43 to 26 Hz, 10 dB", "(c) PASDNet (Yang): r = {:.3f}", "(d) ours: r = {:.3f}"],
        "zoom": ["(e) true, zoom", "(f) Yang, zoom: r = {:.3f}", "(g) ours, zoom: r = {:.3f}"],
        "trace": "(h) trace {}, zoom",
        "legend": ["true", "PASDNet (Yang)", "ours: mixed recipe + symmetry"],
        "time": "time (ms)",
        "traces": "trace of the test block",
        "title": "Marmousi II, block unseen in training by both networks",
        "file": "13_marmousi_section_en.png",
    },
}


def section_panel(ax, section, title, samples=slice(None)):
    shown = section[:, samples]
    first = MARMOUSI_FIRST_MS + (samples.start or 0) * DT_MS
    clip = np.percentile(np.abs(section), 99)
    ax.imshow(shown.T, cmap="gray_r", vmin=-clip, vmax=clip, aspect="auto", extent=(0, len(section), first + shown.shape[1] * DT_MS, first), interpolation="none")
    ax.set_title(title, color=INK, fontsize=9)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def figure_marmousi_section(language):
    text = SECTION_TEXT[language]
    data = np.load(RESULTS / "marmousi_secao.npz")
    truth = data["refletividade"]
    r = lambda prediction: np.mean([np.corrcoef(p, t)[0, 1] for p, t in zip(prediction, truth)])
    panels = [(truth, text["panels"][0]), (data["sismica"], text["panels"][1]), (data["paper"], text["panels"][2].format(r(data["paper"]))), (data["proposta"], text["panels"][3].format(r(data["proposta"])))]
    fig, axes = plt.subplots(2, 4, figsize=(12, 8), gridspec_kw={"height_ratios": [1.5, 1]})
    top = MARMOUSI_FIRST_MS + MARMOUSI_ZOOM.start * DT_MS
    bottom = MARMOUSI_FIRST_MS + MARMOUSI_ZOOM.stop * DT_MS
    for ax, (section, title) in zip(axes[0], panels):
        section_panel(ax, section, title)
        ax.add_patch(plt.Rectangle((0.5, top), len(truth) - 1, bottom - top, fill=False, edgecolor=ORANGE, linewidth=1.2, linestyle="--"))
        ax.axvline(MARMOUSI_TRACE + 0.5, color=MUTED, linewidth=0.6, linestyle=":")
    zoom_r = lambda prediction: np.mean([np.corrcoef(p[MARMOUSI_ZOOM], t[MARMOUSI_ZOOM])[0, 1] for p, t in zip(prediction, truth)])
    zoomed = [(truth, text["zoom"][0]), (data["paper"], text["zoom"][1].format(zoom_r(data["paper"]))), (data["proposta"], text["zoom"][2].format(zoom_r(data["proposta"])))]
    for ax, (section, title) in zip(axes[1], zoomed):
        section_panel(ax, section, title, MARMOUSI_ZOOM)
    ax = axes[1, 3]
    time_ms = MARMOUSI_FIRST_MS + np.arange(truth.shape[1])[MARMOUSI_ZOOM] * DT_MS
    for name, label, color, width in zip(("refletividade", "paper", "proposta"), text["legend"], (INK, BLUE, YELLOW), (1.2, 1.4, 1.6)):
        trace = data[name][MARMOUSI_TRACE, MARMOUSI_ZOOM]
        ax.plot(trace / np.abs(trace).max(), time_ms, color=color, linewidth=width, label=label)
    ax.set_ylim(time_ms[-1], time_ms[0])
    ax.set_xlim(-0.6, 2.6)
    ax.set_xticks([-0.5, 0, 0.5, 1])
    ax.set_title(text["trace"].format(MARMOUSI_TRACE), color=INK, fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    style(ax)
    ax.grid(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(text["time"], color=INK, fontsize=9)
    for ax in axes[1, :3]:
        ax.set_xlabel(text["traces"], color=INK, fontsize=9)
    fig.suptitle(text["title"], color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIGURES / text["file"], dpi=200)


def figure_wavelets():
    """A wavelet estatística do Yang, dilatada, contra as wavelets locais da MLP colorida."""
    yang_bank = wavelet_set(np.load(STATISTICAL_WAVELET))
    local = np.load(LOCAL_BANK)
    halves = {"upper": local[0::2].mean(axis=0), "lower": local[1::2].mean(axis=0)}
    time_ms = (np.arange(yang_bank.shape[1]) - yang_bank.shape[1] // 2) * DT_MS
    frequency_hz = np.fft.rfftfreq(1024, DT_MS / 1000)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for (half, ours), line in zip(halves.items(), ("-", "--")):
        ours = ours / np.abs(ours).max()
        frequency = mean_frequency(ours)
        yang = dilated_to(yang_bank[0], [frequency])[0]
        for wavelet, color, label in ((yang, BLUE, f"Yang: statistical wavelet dilated to {frequency:.0f} Hz"), (ours, YELLOW, f"ours: mean local MLP wavelet, {half} half ({frequency:.0f} Hz)")):
            axes[0].plot(time_ms, wavelet, color=color, linestyle=line, linewidth=1.6, label=label)
            spectrum = np.abs(np.fft.rfft(wavelet, 1024))
            axes[1].plot(frequency_hz, spectrum / spectrum.max(), color=color, linestyle=line, linewidth=1.6)
    axes[0].set_xlim(-100, 100)
    axes[0].axhline(0, color=MUTED, linewidth=0.6)
    axes[0].set_xlabel("time (ms)", color=INK)
    axes[0].set_ylabel("amplitude", color=INK)
    axes[0].set_title("(a) wavelets matched in mean frequency", color=INK, fontsize=10)
    axes[1].set_xlim(0, 100)
    axes[1].set_xlabel("frequency (Hz)", color=INK)
    axes[1].set_ylabel("normalized amplitude spectrum", color=INK)
    axes[1].set_title("(b) amplitude spectra of the wavelets in (a)", color=INK, fontsize=10)
    ax = axes[2]
    centers = TIME_WINDOW_MS[0] + (np.array(FREQUENCY_STARTS) + FREQUENCY_WINDOW / 2) * DT_MS
    field = np.load(FREQUENCIES)
    bank_frequencies = mean_frequency(yang_bank)
    ax.axhspan(bank_frequencies.min(), bank_frequencies.max(), color=BLUE, alpha=0.1, linewidth=0, label=f"Yang: dilation bank ({bank_frequencies.min():.0f} to {bank_frequencies.max():.0f} Hz)")
    ax.axhline(bank_frequencies[0], color=BLUE, linewidth=1.5, linestyle="--", label=f"Yang: single statistical wavelet ({bank_frequencies[0]:.0f} Hz)")
    ax.errorbar(centers, field.mean(axis=1), field.std(axis=1), color=YELLOW, marker="o", markersize=7, linewidth=2, capsize=3, label="ours: local wavelets of the coloured MLP\n(3,500 field traces, mean ± s.d.)")
    ax.set_ylim(0, 60)
    ax.set_xlabel("time of the window centre (ms)", color=INK)
    ax.set_ylabel("mean frequency of the wavelet (Hz)", color=INK)
    ax.set_title("(c) Marlim: local wavelet frequency with time", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    for ax in axes:
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(FIGURES / "16_wavelets_en.png", dpi=200)


def figure_banks():
    """Os bancos de treino do Yang e da nossa receita B: espectros e frequências médias."""
    yang_bank = wavelet_set(np.load(STATISTICAL_WAVELET))
    dilations = wavelet_set(np.load(MLP_WAVELET))
    local = np.load(LOCAL_BANK)
    frequency_hz = np.fft.rfftfreq(1024, DT_MS / 1000)
    spectrum = lambda wavelet: np.abs(np.fft.rfft(wavelet, 1024)) / np.abs(np.fft.rfft(wavelet, 1024)).max()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.9))
    for k, wavelet in enumerate(yang_bank[1:]):
        axes[0].plot(frequency_hz, spectrum(wavelet), color=BLUE, linewidth=0.8, alpha=0.6, label="16 dilations (20 to 50 Hz nominal)" if k == 0 else None)
    axes[0].plot(frequency_hz, spectrum(yang_bank[0]), color=INK, linewidth=1.8, label="statistical wavelet of the survey")
    axes[0].set_title("(a) Yang: one shape, 17 wavelets", color=INK, fontsize=10)
    for k, wavelet in enumerate(local):
        axes[1].plot(frequency_hz, spectrum(wavelet), color=YELLOW, linewidth=0.7, alpha=0.5, label="64 local wavelets (32 regions × 2 time halves)" if k == 0 else None)
    for k, wavelet in enumerate(dilations[1:]):
        axes[1].plot(frequency_hz, spectrum(wavelet), color=YELLOW, linewidth=0.8, linestyle="--", alpha=0.8, label="16 dilations of the mean MLP wavelet" if k == 0 else None)
    axes[1].plot(frequency_hz, spectrum(dilations[0]), color=INK, linewidth=1.8, label="mean wavelet of the coloured MLP")
    axes[1].set_title("(b) ours, recipe B: field shapes, 81 wavelets", color=INK, fontsize=10)
    for ax in axes[:2]:
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("frequency (Hz)", color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    axes[0].set_ylabel("normalized amplitude spectrum", color=INK)
    ax = axes[2]
    rows = [
        ("Yang: dilations", mean_frequency(yang_bank[1:]), BLUE, "o"),
        ("ours: dilations", mean_frequency(dilations[1:]), YELLOW, "o"),
        ("ours: local, upper half", mean_frequency(local[0::2]), YELLOW, "^"),
        ("ours: local, lower half", mean_frequency(local[1::2]), YELLOW, "v"),
    ]
    rng = np.random.default_rng(0)
    for k, (label, values, color, marker) in enumerate(rows):
        ax.scatter(values, k + rng.uniform(-0.1, 0.1, len(values)), color=color, marker=marker, s=40, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(11, k - 0.3, label, color=INK, fontsize=8.5, va="center")
    field = np.load(FREQUENCIES).mean(axis=1)
    ax.axvspan(field.min(), field.max(), color=MUTED, alpha=0.12, linewidth=0, label=f"Marlim field wavelet, top to base ({field.max():.0f} to {field.min():.0f} Hz)")
    ax.set_yticks([])
    ax.set_ylim(len(rows) - 0.6, -0.6)
    ax.set_xlim(10, 60)
    ax.set_xlabel("mean frequency of the wavelet (Hz)", color=INK)
    ax.set_title("(c) frequencies covered by each bank", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    for ax in axes:
        style(ax)
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.3, top=0.93, wspace=0.2)
    fig.savefig(FIGURES / "17_bancos_en.png", dpi=200)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    for language in ("pt", "en"):
        figure_yang(language)
        figure_marmousi_section(language)
    figure_wavelets()
    figure_banks()
    print("figuras gravadas em", FIGURES)
