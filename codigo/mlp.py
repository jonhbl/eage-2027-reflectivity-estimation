"""MLP colorida: a MLP de estimativa de wavelet de Santos et al. (2024) retreinada com refletividade azul.

Mesma rede (512-300-300-200-512, tanh, dropout 0,1), mesma perda (LogCosh) e mesma saída da MLP original; mudam os dados:
    refletividade   metade séries esparsas do artigo original, metade traços do Marmousi II (treino) e do Overthrust
    cor             filtro f^β com β uniforme de 0,25 a 1 (azul, como nos poços); a MLP original supõe β = 0 (branca)
    ruído           de banda limitada ou branco, de 0 a 25 dB
    janela          de 200 a 512 amostras, com taper de Hann e centrada em 512 zeros, como na aplicação a trechos do traço
    wavelets        dois terços analíticas (as do artigo original), um terço dilatações da wavelet estatística (15 a 60 Hz)
Uso: python codigo/mlp.py  (grava modelos/mlp_colorida.pt; o arquivo congelado é o usado no paper)
"""

import numpy as np
import scipy.signal
import torch
from bruges import filters
from torch import nn

if not hasattr(scipy.signal, "gaussian"):
    scipy.signal.gaussian = scipy.signal.windows.gaussian

from dados import BETA_RANGE, ROOT, STATISTICAL_WAVELET, colour, marmousi_reflectivity, split
from pasdnet import DEVICE
from wavelets import DT_MS, WAVELET_LENGTH, central, dilated_to

N_TIME = 512
START = (N_TIME - WAVELET_LENGTH) // 2
N_MODELS = 126_000
N_VALIDATION = 6_000
NOISE_DB = (0, 25)
MIN_WINDOW = 200
DILATION_HZ = np.arange(15, 60.5, 0.5)
EPOCHS = 40
BATCH = 256
LR = 1e-3
OVERTHRUST = ROOT / "dados/overthrust_tracos.npy"
MODEL = ROOT / "modelos/mlp_colorida.pt"


class WaveletMLP(nn.Module):
    """A rede da MLP original: traço de 512 amostras -> wavelet centrada em 512 amostras."""

    def __init__(self, layers=(512, 300, 300, 200, 512), dropout=0.1):
        super().__init__()
        sequence = []
        for k, (n_in, n_out) in enumerate(zip(layers[:-1], layers[1:])):
            sequence.append(nn.Linear(n_in, n_out))
            if k < len(layers) - 2:
                sequence += [nn.BatchNorm1d(n_out), nn.Tanh(), nn.Dropout(dropout)]
        self.sequence = nn.Sequential(*sequence)

    def forward(self, x):
        return self.sequence(x.flatten(1)).unsqueeze(1)


def load_mlp(path=MODEL):
    model = WaveletMLP().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.eval()


def padded(traces):
    """Cada trecho de traço com taper de Hann e centrado em 512 zeros, como a MLP é aplicada."""
    out = np.zeros((len(traces), N_TIME))
    start = (N_TIME - traces.shape[1]) // 2
    out[:, start : start + traces.shape[1]] = traces * np.hanning(traces.shape[1])
    return out


def predict_wavelets(model, traces):
    """traces: (n, 512). Wavelet de cada traço: as 129 amostras centrais da saída, com pico 1."""
    x = traces / (traces.std(axis=-1, keepdims=True) + 1e-10)
    flat = torch.tensor(x, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        output = torch.cat([model(part) for part in flat.split(4096)])
    wavelets = output[:, 0].cpu().numpy()[:, START : START + WAVELET_LENGTH]
    return wavelets / np.abs(wavelets).max(-1, keepdims=True)


def analytic_wavelets(n_each, duration=0.512):
    """As wavelets analíticas do artigo original (bruges), n_each de cada tipo, com frequências sorteadas."""
    single = lambda: np.random.randint(5, 60)

    def double():
        f_low = np.random.randint(5, 80 - 20)
        return [f_low, f_low + np.random.randint(20, 80 - f_low)]

    def quad():
        f1 = np.random.randint(5, 15)
        f2 = f1 + 5 + np.random.randint(2, 10)
        f3 = f2 + 10 + np.random.randint(10, 30)
        return [f1, f2, f3, f3 + 5 + np.random.randint(5, 15)]

    kinds = [([filters.ricker, filters.gabor, filters.sinc, filters.cosine], single), ([filters.sweep, filters.klauder], double), ([filters.ormsby], quad)]
    out = []
    for functions, frequency in kinds:
        for function in functions:
            out += [function(duration=duration, dt=DT_MS / 1000, f=frequency())[0] for _ in range(n_each)]
    return np.array(out)


def sparse_reflectivity(n, rng):
    """Séries esparsas do artigo original: 60 picos, 10% grandes, 15% médios e o resto pequenos."""
    amplitude = np.concatenate([rng.uniform(0.5, 0.8, (n, 6)), rng.uniform(0.2, 0.4, (n, 9)), rng.uniform(0.001, 0.15, (n, 45))], axis=1)
    amplitude *= rng.choice([-1, 1], size=amplitude.shape)
    rc = np.zeros((n, N_TIME))
    rows = np.repeat(np.arange(n), amplitude.shape[1])
    rc[rows, rng.integers(10, N_TIME - 10, size=amplitude.shape).ravel()] = amplitude.ravel()
    return rc


def layered_reflectivity(n, rng):
    """Traços do Marmousi II (parte de treino) e do Overthrust, com sinal e sentido do tempo sorteados."""
    pool = np.concatenate([split(marmousi_reflectivity())[0][:, :N_TIME], np.load(OVERTHRUST)[:, :N_TIME]])
    rc = pool[rng.integers(len(pool), size=n)] * rng.choice([-1, 1], size=(n, 1))
    flip = rng.random(n) < 0.5
    rc[flip] = rc[flip, ::-1]
    return rc


def wavelet_bank(n, rng):
    """n wavelets de fase zero, 129 amostras, pico 1: dois terços analíticas, um terço dilatações da estatística."""
    n_analytic = 2 * n // 3
    analytic = analytic_wavelets(n_analytic // 7 + 1)
    analytic = analytic[rng.permutation(len(analytic))[:n_analytic]]
    dilated = dilated_to(central(np.load(STATISTICAL_WAVELET)), DILATION_HZ)
    wavelets = np.concatenate([analytic, dilated[rng.integers(len(dilated), size=n - n_analytic)]])
    wavelets = wavelets[rng.permutation(n)]
    return wavelets / np.abs(wavelets).max(axis=1, keepdims=True)


def convolve(x, wavelets):
    """Convolução linha a linha, centrada na wavelet."""
    spectrum = np.fft.rfft(x, 2 * N_TIME, axis=1) * np.fft.rfft(wavelets, 2 * N_TIME, axis=1)
    return np.fft.irfft(spectrum, 2 * N_TIME, axis=1)[:, WAVELET_LENGTH // 2 : WAVELET_LENGTH // 2 + N_TIME]


def windowed(traces, rng):
    """Um trecho de MIN_WINDOW a 512 amostras de cada traço, com taper e centrado em 512 zeros."""
    out = np.zeros_like(traces)
    for k, trace in enumerate(traces):
        length = rng.integers(MIN_WINDOW, N_TIME + 1)
        start = rng.integers(N_TIME - length + 1)
        position = (N_TIME - length) // 2
        out[k, position : position + length] = trace[start : start + length] * np.hanning(length)
    return out


def make_models(n, rng):
    """Entradas (traço padronizado, 512) e alvos (wavelet centrada em 512 zeros)."""
    half = n // 2
    rc = np.concatenate([sparse_reflectivity(half, rng), layered_reflectivity(n - half, rng)])
    rc = colour(rc, rng.uniform(*BETA_RANGE, size=n))
    wavelets = wavelet_bank(n, rng)
    clean = convolve(rc, wavelets)
    band_limited = rng.random(n) < 0.5
    noise = rng.normal(size=rc.shape)
    noise[band_limited] = convolve(noise[band_limited], wavelets[band_limited])
    snr_db = rng.uniform(*NOISE_DB, size=(n, 1))
    gain = np.linalg.norm(clean, axis=1, keepdims=True) / np.linalg.norm(noise, axis=1, keepdims=True)
    traces = windowed(clean + noise * gain * 10 ** (-snr_db / 20), rng)
    traces /= traces.std(axis=1, keepdims=True) + 1e-10
    targets = np.zeros((n, N_TIME))
    targets[:, START : START + WAVELET_LENGTH] = wavelets
    return traces.astype(np.float32), targets.astype(np.float32)


def log_cosh(prediction, target):
    error = prediction - target
    return torch.log((torch.exp(error) + torch.exp(-error)) / 2).mean()


def train(path, seed=0):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x, y = make_models(N_MODELS + N_VALIDATION, rng)
    x, y = torch.tensor(x, device=DEVICE), torch.tensor(y, device=DEVICE)
    x_train, y_train, x_val, y_val = x[:N_MODELS], y[:N_MODELS], x[N_MODELS:], y[N_MODELS:]
    model = WaveletMLP().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    for epoch in range(EPOCHS):
        model.train()
        for batch in torch.randperm(N_MODELS, device=DEVICE).split(BATCH):
            optimizer.zero_grad()
            loss = log_cosh(model(x_train[batch])[:, 0], y_train[batch])
            loss.backward()
            optimizer.step()
        scheduler.step()
        model.eval()
        with torch.no_grad():
            p = model(x_val)[:, 0, START : START + WAVELET_LENGTH]
        cosine = torch.nn.functional.cosine_similarity(p, y_val[:, START : START + WAVELET_LENGTH], dim=1).mean().item()
        print(f"época {epoch + 1}: cosseno na validação {cosine:.3f}", flush=True)
    torch.save(model.state_dict(), path)


if __name__ == "__main__":
    train(ROOT / "modelos/mlp_colorida_retreino.pt")
