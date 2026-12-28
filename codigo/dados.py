"""Dados de treino das duas redes comparadas no paper.

yang    a receita do artigo: refletividade do Marmousi II (branca) * banco do Yang (wavelet estatística e 16 dilatações)
misto   a nossa: metade dos traços na receita do Yang e metade com a refletividade azul (f^β, 4 cópias por traço) * nosso
        banco (wavelet média da MLP colorida, 16 dilatações dela e as 64 wavelets locais); mesmo número de traços e de épocas
"""

from pathlib import Path

import numpy as np

from wavelets import DT_MS, WAVELET_LENGTH, wavelet_set

ROOT = Path(__file__).resolve().parents[1]
MARMOUSI = ROOT / "dados/marmousi_refletividade.npy"
STATISTICAL_WAVELET = ROOT / "dados/wavelet_estatistica.npy"
LOCAL_BANK = ROOT / "bancos/banco_mlp_colorida.npy"
MLP_WAVELET = ROOT / "bancos/wavelet_mlp_colorida.npy"
WINDOW = 512
TRAIN_SHARE = 0.9
N_TRAIN = 30000
N_VALIDATION = 1000
BETA_RANGE = (0.25, 1.0)
LOW_HZ = 4.0
COPIES = 4
RECIPES = ["yang", "misto"]


def marmousi_reflectivity():
    """(1024 traços, 512 amostras de 4 ms, de 560 a 2.604 ms)."""
    return np.load(MARMOUSI)


def split(reflectivity):
    """Os primeiros 90% dos traços para o treino; os últimos 10% (103) ficam para validação e teste."""
    n = int(TRAIN_SHARE * len(reflectivity))
    return reflectivity[:n], reflectivity[n:]


def yang_bank():
    return wavelet_set(np.load(STATISTICAL_WAVELET))


def our_bank():
    """81 wavelets: a média da MLP colorida e as 16 dilatações dela, mais as 64 locais (32 regiões × topo e base)."""
    return np.concatenate([wavelet_set(np.load(MLP_WAVELET)), np.load(LOCAL_BANK)])


def make_synthetic(reflectivity, wavelets, n_traces, augment, rng):
    """Pares (traço, wavelet) sorteados, com ruído de banda limitada de 0 a 20 dB. augment: acrescenta −s e s invertido
    no tempo, o que triplica os exemplos. Tudo é dividido pelo máximo do conjunto."""
    r = reflectivity[rng.integers(len(reflectivity), size=n_traces)]
    w = wavelets[rng.integers(len(wavelets), size=n_traces)]
    n_fft = 1024
    shift = WAVELET_LENGTH // 2
    w_spectrum = np.fft.rfft(w, n_fft)
    convolve = lambda x: np.fft.irfft(np.fft.rfft(x, n_fft) * w_spectrum, n_fft)[:, shift : shift + WINDOW]
    clean = convolve(r)
    noise = convolve(rng.normal(size=r.shape))
    snr_db = rng.uniform(0, 20, size=(n_traces, 1))
    gain = np.linalg.norm(clean, axis=1, keepdims=True) / np.linalg.norm(noise, axis=1, keepdims=True)
    seismic = clean + noise * gain * 10 ** (-snr_db / 20)
    if augment:
        seismic = np.concatenate([seismic, -seismic, seismic[:, ::-1]])
        r = np.concatenate([r, -r, r[:, ::-1]])
        w = np.concatenate([w, w, w[:, ::-1]])
    scale = np.abs(seismic).max()
    return {"seismic": seismic / scale, "reflectivity": r / scale, "wavelet": w}


def colour(rc, beta):
    """Filtro de fase zero max(f, LOW_HZ)^β em cada linha, mantendo a energia: refletividade azul."""
    n_fft = 2 * rc.shape[1]
    f = np.fft.rfftfreq(n_fft, DT_MS / 1000)
    gain = np.maximum(f, LOW_HZ)[None] ** beta[:, None]
    coloured = np.fft.irfft(np.fft.rfft(rc, n_fft, axis=1) * gain, n_fft, axis=1)[:, : rc.shape[1]]
    return coloured * np.linalg.norm(rc, axis=1, keepdims=True) / (np.linalg.norm(coloured, axis=1, keepdims=True) + 1e-12)


def coloured_pool(reflectivity, rng):
    """COPIES cópias de cada traço, cada uma com β sorteado em BETA_RANGE."""
    pool = np.repeat(reflectivity, COPIES, axis=0)
    return colour(pool, rng.uniform(*BETA_RANGE, size=len(pool)))


def training_data(recipe, rng):
    """(treino, validação) da receita. A validação usa os 10% de traços que o treino não vê."""
    train_pool, validation_pool = split(marmousi_reflectivity())
    if recipe == "yang":
        bank = yang_bank()
        return make_synthetic(train_pool, bank, N_TRAIN, True, rng), make_synthetic(validation_pool, bank, N_VALIDATION, False, rng)
    yang, ours = yang_bank(), our_bank()
    train = [make_synthetic(train_pool, yang, N_TRAIN // 2, True, rng), make_synthetic(coloured_pool(train_pool, rng), ours, N_TRAIN // 2, True, rng)]
    validation = [make_synthetic(validation_pool, yang, N_VALIDATION // 2, False, rng), make_synthetic(coloured_pool(validation_pool, rng), ours, N_VALIDATION // 2, False, rng)]
    join = lambda halves: {key: np.concatenate([half[key] for half in halves]) for key in halves[0]}
    return join(train), join(validation)
