"""Tab. 1 do paper: teste sintético no Marmousi II, PASDNet do Yang contra a nossa proposta (misto + simetria).

Refletividade: os últimos 10% dos traços do Marmousi II (103), que nenhuma das redes usou no treino.
Wavelets: a estatística do Yang (43 Hz), a da MLP (34 Hz) e duas que variam no tempo (48 a 32 Hz e 43 a 26 Hz).
Ruído de banda limitada de 5, 10 e 20 dB, 10 realizações, 3 sementes de cada rede.
O PASDNet do Yang com a simetria é a ablação: quanto do ganho vem só da simetria.
Métrica: r por traço com a refletividade verdadeira. Intervalo da diferença: bootstrap sobre pedaços de 10 traços vizinhos.
Grava resultados/marmousi.csv, resultados/marmousi_intervalos.csv e resultados/marmousi_secao.npz (seção da Fig. 2:
43 a 26 Hz, 10 dB, primeira realização, semente 0).
Uso: python codigo/marmousi.py [--modelos pasta]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dados import ROOT, marmousi_reflectivity, split
from pasdnet import group_average, load_model, predict
from wavelets import nonstationary

SCENARIOS = ROOT / "dados/wavelets_cenarios.npz"
OUTPUT = ROOT / "resultados"
PAPER = "PASDNet do paper (Yang)"
PROPOSAL = "misto + simetria (nossa)"
PAPER_SYMMETRY = "PASDNet do paper + simetria (ablação)"
SEEDS = [0, 1, 2]
NOISE_LEVELS = [5, 10, 20]
N_REALIZATIONS = 10
N_TIME = 512
PIECE = 10
PROFILES = {"não estacionária 48 a 32 Hz": (48, 32), "não estacionária 43 a 26 Hz (MLP colorida)": (43, 26)}
SECTION = ("não estacionária 43 a 26 Hz (MLP colorida)", 10)


def scenarios():
    """Nome -> função (refletividade) -> sísmica sem ruído, com a wavelet do cenário."""
    data = np.load(SCENARIOS)
    stationary = lambda w: lambda x: np.array([np.convolve(t, w, mode="same") for t in x])
    out = {"estatística 43 Hz": stationary(data["estatistica"]), "MLP representativa 34 Hz": stationary(data["mlp"])}
    for name, (top, bottom) in PROFILES.items():
        out[name] = lambda x, top=top, bottom=bottom: nonstationary(x, data["banco"], data["frequencias"], np.linspace(top, bottom, N_TIME))
    return out


def per_trace_r(prediction, truth):
    return np.array([np.corrcoef(p, t)[0, 1] for p, t in zip(prediction, truth)])


def summary(table, rng):
    """r médio dos métodos, diferença e intervalo de 90% sobre pedaços de geologia, por wavelet e no total."""
    table = table.assign(peça=table["traço"] // PIECE)
    rows = []
    groups = [(wavelet, part) for wavelet, part in table.groupby("wavelet", sort=False)] + [("todas", table)]
    for wavelet, part in groups:
        per_piece = part.groupby(["peça", "método"])["r"].mean().unstack("método")
        difference = per_piece[PROPOSAL] - per_piece[PAPER]
        draws = [rng.choice(difference.values, len(difference)).mean() for _ in range(4000)]
        scenario_means = part.groupby(["wavelet", "S/N (dB)", "método"])["r"].mean().unstack("método")
        rows.append(
            {
                "wavelet": wavelet,
                PAPER: part.loc[part["método"] == PAPER, "r"].mean(),
                PAPER_SYMMETRY: part.loc[part["método"] == PAPER_SYMMETRY, "r"].mean(),
                PROPOSAL: part.loc[part["método"] == PROPOSAL, "r"].mean(),
                "diferença": difference.mean(),
                "5%": np.percentile(draws, 5),
                "95%": np.percentile(draws, 95),
                "cenários melhores": (scenario_means[PROPOSAL] > scenario_means[PAPER]).mean(),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", type=Path, default=ROOT / "modelos")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    truth = split(marmousi_reflectivity())[1]
    reflectivity = np.tile(truth, (N_REALIZATIONS, 1))
    papers = [load_model(args.modelos / f"yang_seed{seed}.pt") for seed in SEEDS]
    proposals = [load_model(args.modelos / f"misto_seed{seed}.pt") for seed in SEEDS]
    rows, section = [], {}
    for scenario, convolve in scenarios().items():
        for snr_db in NOISE_LEVELS:
            clean, noise = convolve(reflectivity), convolve(rng.normal(size=reflectivity.shape))
            gain = np.linalg.norm(clean, axis=1, keepdims=True) / np.linalg.norm(noise, axis=1, keepdims=True)
            seismic = clean + noise * gain * 10 ** (-snr_db / 20)
            seismic = seismic / np.abs(seismic).max()
            for seed in SEEDS:
                found = {PAPER: predict(papers[seed], seismic), PAPER_SYMMETRY: group_average(papers[seed], seismic), PROPOSAL: group_average(proposals[seed], seismic)}
                for method, prediction in found.items():
                    r = per_trace_r(prediction, reflectivity)
                    rows += [{"wavelet": scenario, "S/N (dB)": snr_db, "método": method, "semente": seed, "traço": k % len(truth), "r": v} for k, v in enumerate(r)]
                if (scenario, snr_db) == SECTION and seed == 0:
                    section = {"refletividade": truth, "sismica": seismic[: len(truth)], "paper": found[PAPER][: len(truth)], "proposta": found[PROPOSAL][: len(truth)]}
        print(scenario, flush=True)
    table = pd.DataFrame(rows)
    OUTPUT.mkdir(exist_ok=True)
    table.to_csv(OUTPUT / "marmousi.csv", index=False)
    np.savez(OUTPUT / "marmousi_secao.npz", **section)
    print(table.groupby(["wavelet", "método"], sort=False)["r"].mean().unstack("método").round(3).to_string())
    result = summary(table, rng)
    print(result.round(3).to_string(index=False))
    result.to_csv(OUTPUT / "marmousi_intervalos.csv", index=False)
