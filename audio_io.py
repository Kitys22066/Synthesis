# -*- coding: utf-8 -*-
"""Чтение и запись WAV-файлов с приведением к формату float (-1.0 ... 1.0)."""

import numpy as np
from scipy.io import wavfile


def write_wav(path, x, fs=44100):
    """Сохраняет сигнал x (float) в WAV-файл с разрядностью 16 бит."""
    x = np.asarray(x, dtype=np.float64)
    peak = np.max(np.abs(x))
    if peak > 0:
        x = x / peak
    data = np.clip(x * 32767.0, -32767, 32767).astype(np.int16)
    wavfile.write(path, int(fs), data)


def read_wav(path):
    """Читает WAV-файл, возвращает (fs, сигнал во float)."""
    fs, data = wavfile.read(path)
    if data.dtype == np.int16:
        x = data.astype(np.float64) / 32768.0
    elif data.dtype == np.int32:
        x = data.astype(np.float64) / 2147483648.0
    else:
        x = data.astype(np.float64)
    if x.ndim > 1:  # стерео -> моно
        x = x.mean(axis=1)
    return fs, x
