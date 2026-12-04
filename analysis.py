# -*- coding: utf-8 -*-
"""
Спектральный анализ сигналов: БПФ с оконной обработкой, детекция частоты
основного тона двумя методами (пик БПФ и автокорреляция), характеристики тембра.
"""

import numpy as np

from synthesis import freq_to_note_name


def fft_spectrum(x, fs, window="hann", nfft=None):
    """
    Односторонний амплитудный спектр сигнала с оконной обработкой.

    Возвращает (частоты, амплитуды). Амплитуды нормированы так, что
    синус с амплитудой A даёт пик высотой примерно A.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    nfft = nfft or n
    if window == "hann":
        w = np.hanning(n)
    elif window == "hamming":
        w = np.hamming(n)
    elif window == "none":
        w = np.ones(n)
    else:
        raise ValueError("неизвестное окно: %s" % window)
    xw = (x - x.mean()) * w
    spec = np.abs(np.fft.rfft(xw, n=nfft)) * 2.0 / w.sum()
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)
    return freqs, spec


def _parabolic_interp(mag, i):
    """
    Параболическая интерполяция пика по трём соседним отсчётам (по логарифму
    амплитуды). Возвращает сдвиг d в диапазоне [-0.5; 0.5] относительно бина i.
    """
    if i <= 0 or i >= len(mag) - 1:
        return 0.0
    a, b, c = np.log(mag[i - 1] + 1e-12), np.log(mag[i] + 1e-12), np.log(mag[i + 1] + 1e-12)
    denom = a - 2.0 * b + c
    if abs(denom) < 1e-12:
        return 0.0
    d = 0.5 * (a - c) / denom
    return float(np.clip(d, -0.5, 0.5))


def detect_f0_fft(x, fs, fmin=60.0, fmax=4000.0, skip=0.10, seg=0.50):
    """
    Детекция частоты ноты по максимуму БПФ с параболической интерполяцией.

    skip  - доля сигнала в начале, пропускаемая (атака, переходные процессы);
    seg   - длина анализируемого сегмента, с.
    """
    n = len(x)
    i0 = int(skip * n)
    i1 = min(i0 + int(seg * fs), n)
    if i1 - i0 < 1024:
        i0, i1 = 0, n
    freqs, mag = fft_spectrum(x[i0:i1], fs, "hann", nfft=4 * (i1 - i0))
    band = (freqs >= fmin) & (freqs <= fmax)
    j = int(np.argmax(mag * band))
    d = _parabolic_interp(mag, j)
    df = freqs[1] - freqs[0]
    return float(freqs[j] + d * df)


def detect_f0_autocorr(x, fs, fmin=60.0, fmax=1000.0, skip=0.10, seg=0.50,
                       f_ref=None):
    """
    Детекция основного тона по нормированной автокорреляционной функции:
    период T соответствует первому сильному максимуму АКФ в допустимом
    диапазоне задержек [fs/fmax; fs/fmin].

    f_ref - опорная частота от БПФ (гибридный режим). На полифонических
    сигналах (аккордах) чистая АКФ октавно-неоднозначна: равномерно
    темперированные ноты не имеют общего периода, и максимум АКФ смещается
    на квазипериод (для Am - на 110 Гц вместо 220 Гц). В гибридном режиме
    АКФ вычисляется в окрестности периода, подсказанного БПФ, и уточняется
    параболической интерполяцией: октаву выбирает спектр, точность ниже
    бина БПФ дает автокорреляция.
    """
    n = len(x)
    i0 = int(skip * n)
    i1 = min(i0 + int(seg * fs), n)
    s = x[i0:i1] - np.mean(x[i0:i1])
    lag_min, lag_max = int(fs / fmax), int(fs / fmin)
    nfft = 2 ** int(np.ceil(np.log2(2 * len(s))))
    X = np.fft.rfft(s, n=nfft)
    acf = np.fft.irfft(X * np.conj(X), n=nfft)[:lag_max + 1]
    acf /= (acf[0] + 1e-12)

    def _refine(lag):
        """Параболическая интерполяция максимума АКФ по соседним отсчетам."""
        if 0 < lag < lag_max:
            y0, y1, y2 = acf[lag - 1], acf[lag], acf[lag + 1]
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-12:
                lag = lag + np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
        return float(fs / lag)

    if f_ref is not None and f_ref > 0:
        lag0 = int(round(fs / f_ref))
        if 0 < lag0 < lag_max:
            return _refine(lag0)

    seg_acf = acf[lag_min:lag_max + 1]
    # локальные максимумы АКФ в допустимом диапазоне задержек
    peaks = np.where((seg_acf[1:-1] >= seg_acf[:-2]) & (seg_acf[1:-1] > seg_acf[2:]))[0] + 1
    if len(peaks) == 0:
        lag = int(lag_min + np.argmax(seg_acf))
    else:
        best = np.max(seg_acf[peaks])
        good = peaks[seg_acf[peaks] >= 0.9 * best]
        lag = int(good[0]) + lag_min  # первый сильный максимум (короткий период)
    return _refine(lag)


def spectral_centroid(x, fs):
    """Спектральный центроид (средняя частота, взвешенная амплитудой спектра), Гц."""
    freqs, mag = fft_spectrum(x, fs)
    total = mag.sum() + 1e-12
    return float(np.sum(freqs * mag) / total)


def top_spectral_peaks(x, fs, n_peaks=4, fmin=60.0, fmax=5000.0, min_sep_hz=25.0):
    """
    Поиск n_peaks сильнейших локальных максимумов спектра с минимальным
    разносом min_sep_hz. Возвращает список кортежей (частота, нота, дБ).
    """
    freqs, mag = fft_spectrum(x, fs)
    band = (freqs >= fmin) & (freqs <= fmax)
    f, m = freqs[band], mag[band]
    loc = np.where((m[1:-1] > m[:-2]) & (m[1:-1] >= m[2:]))[0] + 1
    order = loc[np.argsort(m[loc])[::-1]]
    chosen = []
    for j in order:
        if all(abs(f[j] - f[c]) >= min_sep_hz for c in chosen):
            chosen.append(int(j))
        if len(chosen) == n_peaks:
            break
    out = []
    df = f[1] - f[0]
    for j in chosen:
        d = _parabolic_interp(m, j)
        fr = float(f[j] + d * df)
        name, _ = freq_to_note_name(fr)
        out.append((fr, name, float(20.0 * np.log10(m[j] + 1e-12))))
    return out


def band_power_db(x, fs, f_lo, f_hi):
    """Мощность сигнала в полосе [f_lo; f_hi], дБ (относительно 1.0)."""
    freqs, mag = fft_spectrum(x, fs)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    p = float(np.sum(mag[band] ** 2))
    return 10.0 * np.log10(p + 1e-20)


def component_attenuation_db(x_before, x_after, fs, f0, bw=3.0):
    """Ослабление узкополосной компоненты с центральной частотой f0 (дБ)."""
    before = band_power_db(x_before, fs, f0 - bw, f0 + bw)
    after = band_power_db(x_after, fs, f0 - bw, f0 + bw)
    return before - after
