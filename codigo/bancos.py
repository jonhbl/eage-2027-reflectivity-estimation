"""Nosso banco de wavelets, montado uma vez antes do treino, com a MLP colorida aplicada aos 3.500 traços do Marlim.

banco_mlp_colorida.npy     64 wavelets locais: 32 regiões (k-means das posições) × 2 metades do tempo
                           (topo 1.900–3.096 ms, 300 amostras; base 3.100–4.300 ms, 301 amostras). A MLP estima uma wavelet
                           por trecho de traço, e as wavelets de cada região e metade são promediadas.
wavelet_mlp_colorida.npy   wavelet média: a MLP nas 512 amostras centrais (2.076–4.120 ms) de cada traço, promediada
frequencias_colorida.npy   frequência média da wavelet de cada traço em 4 janelas de 256 amostras (só diagnóstico e figuras)
Uso: python codigo/bancos.py  (grava em bancos/; os arquivos congelados são os usados no paper)
"""

import numpy as np

from dados import ROOT
from mlp import load_mlp, padded, predict_wavelets
from wavelets import mean_frequency

MARLIM = ROOT / "dados/marlim_tracos.npz"
N_REGIONS = 32
FREQUENCY_WINDOW = 256
FREQUENCY_STARTS = [0, 115, 230, 345]


def marlim_traces():
    """(3.500 traços, 601 amostras de 1.900 a 4.300 ms) e a região k-means de cada traço."""
    data = np.load(MARLIM)
    return data["tracos"], data["regioes"]


def local_bank(model, traces, regions):
    half = traces.shape[1] // 2
    bank = []
    for k in range(N_REGIONS):
        for part in (slice(None, half), slice(half, None)):
            mean = predict_wavelets(model, padded(traces[regions == k][:, part])).mean(axis=0)
            bank.append(mean / np.abs(mean).max())
    return np.array(bank)


def mean_wavelet(model, traces):
    start = (traces.shape[1] - 512) // 2
    mean = predict_wavelets(model, padded(traces[:, start : start + 512])).mean(axis=0)
    return mean / np.abs(mean).max()


def window_frequencies(model, traces):
    """(4 janelas, 3.500 traços) em Hz."""
    return np.array([mean_frequency(predict_wavelets(model, padded(traces[:, start : start + FREQUENCY_WINDOW]))) for start in FREQUENCY_STARTS])


if __name__ == "__main__":
    model = load_mlp()
    traces, regions = marlim_traces()
    out = ROOT / "bancos"
    np.save(out / "banco_mlp_colorida.npy", local_bank(model, traces, regions))
    np.save(out / "wavelet_mlp_colorida.npy", mean_wavelet(model, traces))
    np.save(out / "frequencias_colorida.npy", window_frequencies(model, traces))
    print("bancos gravados em", out)
