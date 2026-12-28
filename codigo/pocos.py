"""Tab. 2 do paper: os 4 poços cegos do Marlim, PASDNet e PASDNet-DA do Yang contra a nossa proposta (misto + simetria).

A rede recebe o traço inteiro (601 amostras, 1.900 a 4.300 ms), dividido pela escala do campo da semente, sem wavelet.
Em cada amostra de tempo do poço, vale a predição do traço que o poço cruza ali (9-MLL-33D é desviado: 49 traços).
Deslocamento de cada poço: o que melhor amarra o sintético do poço à sísmica, o mesmo para todos os métodos.
Métricas no intervalo perfilado, média das 3 sementes:
    r            correlação com a refletividade do poço
    r filtrado   os dois sinais passam antes por uma Ricker de 45 Hz
    r 5–15 Hz    os dois sinais passam antes por um passa-banda Butterworth de 5 a 15 Hz (camadas espessas)
Intervalo de 90% da diferença para a referência (PASDNet e, em separado, PASDNet-DA): bootstrap circular em blocos de 100 ms dentro de cada poço, 4.000 sorteios,
com os 4 poços e sem o 6-BRSA-817 (sem perfil sônico).
Grava resultados/pocos.csv e resultados/pocos_intervalos.csv.
Uso: python codigo/pocos.py [--modelos pasta]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from dados import ROOT
from pasdnet import group_average, load_model, predict
from wavelets import DT_MS

WELLS = ROOT / "dados/pocos.npz"
SCALES = ROOT / "modelos/escala_campo.npy"
OUTPUT = ROOT / "resultados"
SEISMIC = "Sísmica (sem deconvolução)"
PAPER = "PASDNet do paper (Yang)"
PAPER_DA = "PASDNet-DA do paper (Yang)"
PAPER_SYMMETRY = "PASDNet do paper + simetria (ablação)"
PROPOSAL = "misto + simetria (nossa)"
METHODS = [SEISMIC, PAPER, PAPER_SYMMETRY, PROPOSAL, PAPER_DA]
SEEDS = [0, 1, 2]
NO_SONIC_WELL = "6-BRSA-817-RJS"
FILTER_HZ = 45
BLOCK = 25
N_BOOTSTRAP = 4000


def ricker(frequency):
    t = np.arange(-32, 33) * DT_MS / 1000
    a = (np.pi * frequency * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def ricker_filter(x):
    return np.convolve(x, ricker(FILTER_HZ), mode="same")


def band_filter(x, low=5, high=15):
    sos = butter(4, [low, high], btype="band", fs=1000 / DT_MS, output="sos")
    return sosfiltfilt(sos, x)


METRICS = {"r": np.asarray, "r filtrado": ricker_filter, "r 5–15 Hz": band_filter}


def load_wells():
    """Poço -> dict com sísmica dos traços (traço, 601), traço de cada amostra, rc, intervalo perfilado e deslocamento."""
    data = np.load(WELLS)
    wells = {}
    for name in data["pocos"]:
        start, stop = data[f"{name}|perfil"]
        wells[name] = {
            "seismic": data[f"{name}|sismica"],
            "trace_of_sample": data[f"{name}|traco_da_amostra"],
            "rc": data[f"{name}|rc"],
            "log": slice(start, stop),
            "shift": int(data[f"{name}|deslocamento"]),
        }
    return wells, slice(*data["janela"])


def along_well(well, values, window):
    """Predição do traço usado em cada amostra de tempo do poço, zero fora da janela predita."""
    full = np.zeros((len(values), len(well["rc"])))
    full[:, window] = values
    return full[well["trace_of_sample"], np.arange(len(well["rc"]))]


def predictions(wells, window, models_folder):
    """(poço, método, semente) -> série no eixo de tempo do poço, já deslocada pela amarração."""
    scales = np.load(SCALES)
    out = {}
    for seed in SEEDS:
        yang = load_model(models_folder / f"yang_seed{seed}.pt")
        adapted = load_model(models_folder / f"yang_da_seed{seed}.pt")
        misto = load_model(models_folder / f"misto_seed{seed}.pt")
        for name, well in wells.items():
            x = well["seismic"] / scales[seed]
            found = {PAPER: predict(yang, x), PAPER_SYMMETRY: group_average(yang, x), PROPOSAL: group_average(misto, x), PAPER_DA: predict(adapted, x)}
            for method, values in found.items():
                out[name, method, seed] = np.roll(along_well(well, values, window), well["shift"])
    for name, well in wells.items():
        out[name, SEISMIC, 0] = np.roll(along_well(well, well["seismic"], window), well["shift"])
    return out


def seeds_of(method):
    return [0] if method == SEISMIC else SEEDS


def logged_samples(well):
    valid = np.flatnonzero(np.isfinite(well["rc"]))
    return valid[(valid >= well["log"].start) & (valid < well["log"].stop)]


def well_table(wells, series):
    rows = []
    for name, well in wells.items():
        valid = logged_samples(well)
        for method in METHODS:
            for seed in seeds_of(method):
                row = {"poço": name, "método": method, "semente": seed}
                for metric, transform in METRICS.items():
                    row[metric] = np.corrcoef(transform(np.nan_to_num(well["rc"]))[valid], transform(series[name, method, seed])[valid])[0, 1]
                rows.append(row)
    return pd.DataFrame(rows)


def row_correlation(a, b):
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))


def block_bootstrap(wells, series, transform, reference=PAPER):
    """r médio de cada método, diferença para a referência e intervalo de 90%. Cada amostra do intervalo perfilado tem a mesma
    chance de ser sorteada, as pontas incluídas (blocos circulares)."""
    rng = np.random.default_rng(0)
    observed = np.zeros(len(METHODS))
    draws = np.zeros((N_BOOTSTRAP, len(METHODS)))
    for name, well in wells.items():
        valid = logged_samples(well)
        n_blocks = int(np.ceil(len(valid) / BLOCK))
        starts = rng.integers(len(valid), size=(N_BOOTSTRAP, n_blocks))
        samples = valid[((starts[:, :, None] + np.arange(BLOCK)) % len(valid)).reshape(N_BOOTSTRAP, -1)]
        well_rc = transform(np.nan_to_num(well["rc"]))
        for k, method in enumerate(METHODS):
            for seed in seeds_of(method):
                shifted = transform(series[name, method, seed])
                weight = 1 / len(seeds_of(method)) / len(wells)
                observed[k] += np.corrcoef(well_rc[valid], shifted[valid])[0, 1] * weight
                draws[:, k] += row_correlation(well_rc[samples], shifted[samples]) * weight
    k_reference = METHODS.index(reference)
    difference = draws - draws[:, [k_reference]]
    low, high = np.percentile(difference, [5, 95], axis=0)
    return pd.DataFrame({"método": METHODS, "r": observed, "diferença": observed - observed[k_reference], "5%": low, "95%": high})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelos", type=Path, default=ROOT / "modelos")
    args = parser.parse_args()
    wells, window = load_wells()
    series = predictions(wells, window, args.modelos)
    table = well_table(wells, series)
    OUTPUT.mkdir(exist_ok=True)
    table.to_csv(OUTPUT / "pocos.csv", index=False)
    by_well = table.groupby(["método", "poço"], sort=False)[list(METRICS)].mean()
    print(by_well.unstack("poço").round(3).to_string())
    print(table.groupby(["método", "semente"], sort=False)[list(METRICS)].mean().groupby("método", sort=False).mean().round(3).to_string())
    intervals = []
    subsets = {"todos os poços": wells, "sem 6-817": {k: v for k, v in wells.items() if k != NO_SONIC_WELL}}
    for subset, group in subsets.items():
        for metric, transform in METRICS.items():
            for reference in (PAPER, PAPER_DA):
                interval = block_bootstrap(group, series, transform, reference).assign(métrica=metric, poços=subset, referência=reference)
                intervals.append(interval)
                print(subset, "|", metric, "| referência:", reference, "\n", interval.round(3).to_string(index=False), flush=True)
    pd.concat(intervals).to_csv(OUTPUT / "pocos_intervalos.csv", index=False)
