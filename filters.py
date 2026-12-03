# -*- coding: utf-8 -*-
"""
Проектирование и применение цифровых фильтров (БИХ и КИХ).

- Режекторный (notch) биквад-фильтр для подавления сетевого фона 50 Гц
  и его гармоник;
- ФНЧ Баттерворта (БИХ) для имитации приглушённого звука ("закрытая крышка рояля");
- КИХ-ФНЧ с окном Кайзера (линейная ФЧХ) для сравнения двух классов фильтров.
"""

import numpy as np
from scipy.signal import (iirnotch, butter, firwin, freqz, sosfreqz,
                          lfilter, sosfilt)


def design_notch(fs, f0=50.0, Q=30.0):
    """Режекторный биквад-фильтр (БИХ) с центром f0 и добротностью Q. Возвращает (b, a)."""
    w0 = f0 / (fs / 2.0)
    return iirnotch(w0, Q)


def design_notch_bank(fs, freqs=(50.0, 100.0, 150.0), Q=30.0):
    """Каскад режекторных фильтров в форме секций второго порядка (SOS)."""
    sections = []
    for f0 in freqs:
        b, a = design_notch(fs, f0, Q)
        sections.append(np.hstack([b, a]))
    return np.array(sections)


def design_butter_lpf(fs, cutoff=2000.0, order=4):
    """ФНЧ Баттерворта порядка `order` (БИХ). Возвращает (b, a)."""
    return butter(order, cutoff / (fs / 2.0), btype="low")


def design_fir_lpf(fs, cutoff=2000.0, numtaps=511, beta=6.0):
    """КИХ-ФНЧ с окном Кайзера (линейная ФЧХ). Возвращает коэффициенты h."""
    return firwin(numtaps, cutoff / (fs / 2.0), window=("kaiser", beta))


def apply_iir(x, b, a):
    """Применение БИХ-фильтра (каузальная фильтрация, как в реальном времени)."""
    return lfilter(b, a, np.asarray(x, dtype=float))


def apply_sos(x, sos):
    """Применение каскада биквад-секций."""
    return sosfilt(sos, np.asarray(x, dtype=float))


def apply_fir(x, h):
    """Применение КИХ-фильтра (свертка с импульсной характеристикой)."""
    return lfilter(h, [1.0], np.asarray(x, dtype=float))


def freq_response_db(b, a, fs, worN=8192):
    """АЧХ БИХ-фильтра: возвращает (частоты, коэффициент передачи в дБ)."""
    w, h = freqz(b, a, worN=worN, fs=fs)
    return w, 20.0 * np.log10(np.abs(h) + 1e-15)


def sos_response_db(sos, fs, worN=8192):
    """АЧХ каскада биквад-секций, дБ."""
    w, h = sosfreqz(sos, worN=worN, fs=fs)
    return w, 20.0 * np.log10(np.abs(h) + 1e-15)


def fir_response_db(h, fs, worN=8192):
    """АЧХ КИХ-фильтра, дБ."""
    w, h_f = freqz(h, worN=worN, fs=fs)
    return w, 20.0 * np.log10(np.abs(h_f) + 1e-15)
