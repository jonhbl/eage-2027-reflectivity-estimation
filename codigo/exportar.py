"""Congela, a partir do repositório Seismic-Deconvolution, tudo o que a comparação PASDNet × nossa estratégia usa.

Rodado uma vez. Depois disso, nenhum script desta pasta precisa do repositório, dos SEG-Y ou dos perfis de poço.

dados/marmousi_refletividade.npy   refletividade do Marmousi II em tempo, 4 ms: (1024 traços, 512 amostras)
dados/wavelet_estatistica.npy      wavelet estatística do Marlim (a do Yang), 512 amostras
dados/marlim_tracos.npz            3.500 traços do Marlim a mais de 500 m dos poços (1.900 a 4.300 ms) e a região k-means
dados/overthrust_tracos.npy        traços do Overthrust, só para retreinar a MLP colorida
dados/wavelets_cenarios.npz        wavelets dos cenários de teste no Marmousi
dados/pocos.npz                    por poço: traços sísmicos, refletividade, intervalo perfilado e deslocamento da amarração
modelos/*.pt                       pesos (state_dict) do PASDNet do Yang, da misto e da MLP colorida
modelos/escala_campo.npy           divisor do dado de campo de cada semente
bancos/*.npy                       banco local da MLP colorida, wavelet média e frequências por janela
"""

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = Path("C:/Users/jbl/Documents/Projects/Seismic-Deconvolution")
sys.path.insert(0, str(REPO))
os.chdir(REPO)

import numpy as np
import torch

import EAGE.comparacao_chai_pasdnet_nossa.metricas as metricas
from EAGE.comparacao_chai_pasdnet_nossa.metodos import PASDNET_STAT, RESULTS, load_pasdnet_model
from EAGE.melhorias_lorena.avaliar_realista import scenarios
from EAGE.melhorias_lorena.mlp import OUTPUT
from EAGE.melhorias_pasdnet.avaliar_pocos import well_cubes
from EAGE.melhorias_pasdnet.treinar import STATISTICAL_WAVELET, local_traces, overthrust_traces
from EAGE.pasdnet_2025.data import field_data, marmousi_reflectivity
from EAGE.wavelet_regional.regional import statistical_wavelet
from EAGE.wavelet_regional.teste_sintetico import FREQUENCIES
from EAGE.yang_anterior.wells import TIME_WINDOW_MS, DT_MS, load_trace_tree, load_wells
from pinn_attention_film_unet.avaliar_realista import frequency_bank, wavelets
from src.preprocessing import resize_wavelet
import src.well_tie as wt

SEEDS = [0, 1, 2]


def export_marmousi():
    np.save(ROOT / "dados/marmousi_refletividade.npy", marmousi_reflectivity())


def export_marlim():
    seismic, labels = local_traces()
    field, scale = field_data(load_trace_tree(), np.random.default_rng(0))
    assert np.array_equal(seismic, field)
    statistical = resize_wavelet(statistical_wavelet(field / scale), 512)
    assert np.allclose(statistical, np.load(STATISTICAL_WAVELET))
    np.savez(ROOT / "dados/marlim_tracos.npz", tracos=seismic.astype(np.float32), regioes=labels)
    shutil.copy(STATISTICAL_WAVELET, ROOT / "dados/wavelet_estatistica.npy")
    np.save(ROOT / "dados/overthrust_tracos.npy", overthrust_traces())


def export_scenarios():
    """As duas wavelets estacionárias do teste e o banco de frequências da wavelet que varia no tempo."""
    found = wavelets()
    statistical = found["estatística do Marlim (fase zero, 43 Hz)"]
    representative = found["MLP do Marlim (fase zero, 34 Hz)"]
    names = list(scenarios())
    assert names == ["estatística 43 Hz", "MLP representativa 34 Hz", "não estacionária 48 a 32 Hz", "não estacionária 43 a 26 Hz (MLP colorida)"]
    np.savez(ROOT / "dados/wavelets_cenarios.npz", estatistica=statistical, mlp=representative, banco=frequency_bank(statistical), frequencias=FREQUENCIES)


def export_wells():
    """Tudo o que a avaliação nos poços usa, sem os perfis e sem o SEG-Y."""
    trace_tree = load_trace_tree()
    wells = load_wells(trace_tree)
    cubes = well_cubes(wells, trace_tree)
    data = np.load(RESULTS / "campo.npz")
    window = wt.ms_slice(TIME_WINDOW_MS, DT_MS)
    nova = metricas.wavelets()["nova"]
    out = {"pocos": np.array(list(wells)), "janela": np.array([window.start, window.stop])}
    for name, well in wells.items():
        cube, rows, columns = cubes[name]
        traces = data[f"{name}|tracos"]
        seismic = cube[:, rows, columns].T
        assert np.allclose(seismic, data[f"{name}|sismica"])
        curve = {"rc": well["rc"], "seismic": metricas.along_well(well["per_sample"], traces, seismic), "log": wt.ms_slice(well["log_ms"], DT_MS)}
        out[f"{name}|sismica"] = seismic
        out[f"{name}|traco_da_amostra"] = np.searchsorted(traces, well["per_sample"]).clip(max=len(traces) - 1)
        out[f"{name}|rc"] = well["rc"]
        out[f"{name}|perfil"] = np.array([curve["log"].start, curve["log"].stop])
        out[f"{name}|deslocamento"] = np.array(metricas.tie_shift(curve, nova))
    np.savez(ROOT / "dados/pocos.npz", **out)


def export_models():
    scales = []
    for seed in SEEDS:
        yang, scale = load_pasdnet_model(PASDNET_STAT, seed)
        scales.append(scale)
        torch.save(yang.state_dict(), ROOT / f"modelos/yang_seed{seed}.pt")
        misto = torch.load(OUTPUT / f"misto_seed{seed}.pt", weights_only=False, map_location="cpu")
        torch.save(misto.state_dict(), ROOT / f"modelos/misto_seed{seed}.pt")
    np.save(ROOT / "modelos/escala_campo.npy", np.array(scales))
    mlp = torch.load(OUTPUT / "mlp_colorida.pt", weights_only=False, map_location="cpu")
    torch.save(mlp.state_dict(), ROOT / "modelos/mlp_colorida.pt")


def export_banks():
    for name in ["banco_mlp_colorida.npy", "wavelet_mlp_colorida.npy", "frequencias_colorida.npy"]:
        shutil.copy(OUTPUT / name, ROOT / "bancos" / name)


if __name__ == "__main__":
    export_marmousi()
    export_scenarios()
    export_models()
    export_banks()
    export_wells()
    export_marlim()
    print("exportado para", ROOT)
