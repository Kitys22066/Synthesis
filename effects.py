# -*- coding: utf-8 -*-
"""
Аудиоэффекты на основе свертки: дилей (эхо) и реверберация.

Эффекты строятся как свертка сигнала с импульсной характеристикой (ИХ),
которая генерируется серией экспоненциально затухающих дельта-функций.
Для режима реального времени дополнительно реализована реверберация
Шредера (гребенчатые фильтры + всепропускающие фильтры).
"""

import numpy as np
from scipy.signal import fftconvolve, lfilter


def make_echo_ir(fs, delay_ms=350.0, feedback=0.45, n_taps=6):
    """
    ИХ дилея: серия из n_taps дельта-функций с шагом delay_ms и весами g^i
    (экспоненциальное затухание повторов).
    """
    d = int(delay_ms / 1000.0 * fs)
    n = d * (n_taps - 1) + 1
    ir = np.zeros(n)
    for i in range(n_taps):
        ir[i * d] += feedback ** i
    return ir


def make_reverb_ir(fs, dur=1.8, tau=0.45, seed=7,
                   early_ms=(11, 23, 37, 53, 71, 89),
                   early_gains=(0.41, 0.32, 0.27, 0.21, 0.17, 0.13),
                   n_late=2600):
    """
    ИХ реверберации помещения:
    - прямой сигнал (дельта в t = 0);
    - ранние отражения (несколько дельт на 11...89 мс с убывающими весами);
    - поздний реверберационный хвост: серия из n_late дельта-функций со
      случайными моментами и весами exp(-t/tau) случайного знака.
    """
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    ir = np.zeros(n)
    ir[0] = 1.0
    for ms, g in zip(early_ms, early_gains):
        ir[int(ms / 1000.0 * fs)] += g
    idx = rng.integers(int(0.08 * fs), n, size=n_late)
    t = idx / fs
    amp = np.exp(-t / tau) * rng.choice([-1.0, 1.0], size=n_late)
    np.add.at(ir, idx, amp)
    return ir


def convolve_effect(x, ir, wet=0.35):
    """
    Наложение эффекта сверткой с ИХ (быстрая свертка через БПФ).
    Мокрый сигнал нормируется, затем смешивается с сухим (dry/wet).
    """
    x = np.asarray(x, dtype=float)
    wet_sig = fftconvolve(x, ir)[: len(x)]
    m = np.max(np.abs(wet_sig))
    if m > 0:
        wet_sig = wet_sig / m
    return (1.0 - wet) * x + wet * wet_sig


def echo_effect(x, fs, delay_ms=350.0, feedback=0.45, n_taps=6, wet=0.5):
    """Дилей (эхо): свертка с гребенчатой ИХ из затухающих дельта-функций."""
    ir = make_echo_ir(fs, delay_ms, feedback, n_taps)
    return convolve_effect(x, ir, wet=wet)


def reverb_effect(x, fs, wet=0.35, **ir_params):
    """Реверберация: свертка с модельной ИХ помещения."""
    ir = make_reverb_ir(fs, **ir_params)
    return convolve_effect(x, ir, wet=wet)


def schroeder_reverb(x, fs, wet=0.30,
                     comb_ms=(29.7, 37.1, 41.1, 43.7), comb_g=0.78,
                     ap_ms=(5.0, 1.7), ap_g=0.7):
    """
    Ревербератор Шредера: 4 параллельных гребенчатых фильтра с обратной
    связью y[n] = x[n] + g*y[n-D] и 2 последовательно включённых
    всепропускающих фильтра. Используется в режиме реального времени,
    т.к. не требует длинной свертки.
    """
    x = np.asarray(x, dtype=float)
    y = np.zeros_like(x)
    for ms in comb_ms:
        D = int(ms / 1000.0 * fs)
        a = np.zeros(D + 1)
        a[0], a[D] = 1.0, -comb_g
        y += lfilter([1.0], a, x)
    y /= len(comb_ms)
    for ms in ap_ms:
        D = int(ms / 1000.0 * fs)
        b = np.zeros(D + 1)
        b[0], b[D] = -ap_g, 1.0
        a = np.zeros(D + 1)
        a[0], a[D] = 1.0, -ap_g
        y = lfilter(b, a, y)
    return (1.0 - wet) * x + wet * y
