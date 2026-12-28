"""Wavelets: dilatação do Apêndice A do PASDNet, frequência média, banco do Yang, wavelet estatística e convolução com
wavelet que varia no tempo (só nos cenários de teste)."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

DT_MS = 4.0
WAVELET_LENGTH = 129
YANG_FREQUENCIES = np.arange(20, 51, 2)


def central(wavelet, length=WAVELET_LENGTH):
    """As amostras centrais de uma wavelet guardada com mais amostras."""
    start = (len(wavelet) - length) // 2
    return wavelet[start : start + length]


def dilate_wavelet(wavelet, factor):
    """Apêndice A do PASDNet: a frequência cai quando factor > 1."""
    n = np.arange(len(wavelet)) - len(wavelet) // 2
    omega = 2 * np.pi * np.fft.rfftfreq(1024)
    warped = 2 * np.arctan(factor * np.tan(omega[:-1] / 2))
    spectrum = np.append(np.exp(-1j * np.outer(warped, n)) @ wavelet, 0)
    dilated = np.roll(np.fft.irfft(spectrum, 1024), len(wavelet) // 2)[: len(wavelet)]
    return dilated / np.abs(dilated).max()


def mean_frequency(wavelet):
    """Média do espectro de amplitude (Hz), para uma wavelet (amostras) ou várias (..., amostras)."""
    spectrum = np.abs(np.fft.rfft(wavelet, 1024, axis=-1))
    return np.sum(np.fft.rfftfreq(1024, DT_MS / 1000) * spectrum, axis=-1) / np.sum(spectrum, axis=-1)


def dilated_to(base, frequencies):
    """A wavelet base dilatada para cada frequência média pedida (Hz)."""
    center = np.tan(np.pi * mean_frequency(base) * DT_MS / 1000)
    return np.array([dilate_wavelet(base, center / np.tan(np.pi * f * DT_MS / 1000)) for f in frequencies])


def wavelet_set(full):
    """Banco do Yang: a wavelet (amostras centrais) e as 16 dilatações dela, com frequências nominais de 20 a 50 Hz."""
    wavelet = central(full)
    return np.array([wavelet, *dilated_to(wavelet, YANG_FREQUENCIES)])


def statistical_wavelet(traces, length=WAVELET_LENGTH):
    """Fase zero, com o espectro de amplitude médio dos traços: a wavelet estatística do PASDNet."""
    tapered = traces * np.hanning(traces.shape[-1])
    spectrum = np.abs(np.fft.rfft(tapered, 1024, axis=-1)).reshape(-1, 513).mean(axis=0)
    spectrum = uniform_filter1d(spectrum, 5)
    wavelet = np.fft.fftshift(np.fft.irfft(spectrum, 1024))
    wavelet = wavelet[512 - length // 2 : 512 + length // 2 + 1] * np.hanning(length)
    return wavelet / np.abs(wavelet).max()


def window_weights(n_windows, n_time):
    """Partição da unidade em triângulos: o peso de cada janela em cada amostra."""
    centers = (np.arange(n_windows) + 0.5) * n_time / n_windows
    t = np.arange(n_time)
    tents = np.maximum(0, 1 - np.abs(t[None] - centers[:, None]) / (n_time / n_windows))
    tents[0, t < centers[0]] = 1
    tents[-1, t > centers[-1]] = 1
    return tents / tents.sum(0)


def nonstationary(signal, bank, bank_frequencies, profile, n_blend=16):
    """signal: (traço, tempo). Em cada amostra, a saída usa a wavelet do banco com a frequência do perfil naquele tempo,
    misturando n_blend wavelets."""
    weights = window_weights(n_blend, signal.shape[-1])
    centers = (np.arange(n_blend) + 0.5) * signal.shape[-1] / n_blend
    frequency = np.interp(centers, np.arange(len(profile)), profile)
    index = np.abs(bank_frequencies[None] - frequency[:, None]).argmin(-1)
    return sum(weights[k] * np.array([fftconvolve(s, bank[index[k]], mode="same") for s in signal]) for k in range(n_blend))
