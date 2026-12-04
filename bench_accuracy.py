#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Измерение точности детекции ноты и подавления сетевого фона.

Строит три таблицы и записывает их в results_report.txt (разделы 1-3),
одновременно печатая в консоль:
  1) точность детекции на чистых одиночных нотах C2...A5 (БПФ и АКФ);
  2) помехоустойчивость: нота A3 + белый шум при ОСШ 20/10/5 дБ;
  3) подавление сетевого фона 50/100/150 Гц на аккорде Am (Баттерворт и КИХ).

Запуск:  python bench_accuracy.py
"""

import datetime
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import PipelineParams, clean_signal, detect_note, snr_db
from synthesis import FS, note_to_freq, synth_chord, synth_note

REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_report.txt")
NOTES = ("C2", "F2", "A2", "D3", "G3", "A3", "C4", "E4", "G4", "A4", "C5", "G5", "A5")


def cents(measured, reference):
    """Отклонение частоты от эталона в центах."""
    return 1200.0 * np.log2(measured / reference)


def open_report():
    """Создает файл отчета с шапкой (или дописывает, если он уже есть)."""
    exists = os.path.exists(REPORT)
    f = open(REPORT, "a" if exists else "w", encoding="utf-8")
    if not exists:
        f.write("ОТЧЕТ ПО ПРОГРАММНОМУ КОМПЛЕКСУ \"ЦОС СИНТЕЗАТОРА\"\n")
        f.write("=" * 72 + "\n")
        f.write("Дата генерации: %s\n" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        f.write("Разделы 1-3: bench_accuracy.py, раздел 4: bench_rt.py\n")
        f.write("Частота дискретизации: %d Гц\n\n" % FS)
    return f


def main():
    f = open_report()
    rng = np.random.default_rng(7)

    # ---------- 1. чистые одиночные ноты ----------
    f.write("1. ТОЧНОСТЬ ДЕТЕКЦИИ НА ЧИСТЫХ ОДИНОЧНЫХ НОТАХ (C2...A5)\n")
    f.write("-" * 72 + "\n")
    f.write("%-5s %10s %12s %14s %16s %14s\n"
            % ("Нота", "f0, Гц", "БПФ, Гц", "ошибка, цент", "АКФ, Гц", "ошибка, цент"))
    worst_fft = worst_acf = 0.0
    for nm in NOTES:
        f0 = note_to_freq(nm)
        inf = detect_note(synth_note(f0, 1.2), FS)
        e_fft = cents(inf["f_fft_hz"], f0)
        e_acf = cents(inf["f_acf_hz"], f0)
        worst_fft = max(worst_fft, abs(e_fft))
        worst_acf = max(worst_acf, abs(e_acf))
        f.write("%-5s %10.2f %12.3f %14.3f %16.3f %14.3f\n"
                % (nm, f0, inf["f_fft_hz"], e_fft, inf["f_acf_hz"], e_acf))
    f.write("Худшая ошибка: БПФ %.3f цент., АКФ %.3f цент.\n\n"
            % (worst_fft, worst_acf))
    print("1) Чистые ноты: худшая ошибка БПФ %.3f цент., АКФ %.3f цент. -> %s"
          % (worst_fft, worst_acf, REPORT))

    # ---------- 2. помехоустойчивость ----------
    f.write("2. ПОМЕХОУСТОЙЧИВОСТЬ: НОТА A3 (220 Гц) + БЕЛЫЙ ШУМ\n")
    f.write("-" * 72 + "\n")
    f.write("%10s %12s %14s %16s %14s\n"
            % ("ОСШ, дБ", "БПФ, Гц", "ошибка, цент", "АКФ, Гц", "ошибка, цент"))
    note = synth_note(note_to_freq("A3"), 1.2)
    white = rng.normal(0.0, 1.0, len(note))
    p_sig = float(np.mean(note ** 2))
    for snr_target in (20.0, 10.0, 5.0):
        noise = white * np.sqrt(p_sig / 10.0 ** (snr_target / 10.0)
                                / float(np.mean(white ** 2)))
        inf = detect_note(note + noise, FS)
        e_fft = cents(inf["f_fft_hz"], 220.0)
        e_acf = cents(inf["f_acf_hz"], 220.0)
        f.write("%10.1f %12.3f %14.3f %16.3f %14.3f\n"
                % (snr_target, inf["f_fft_hz"], e_fft, inf["f_acf_hz"], e_acf))
        assert inf["name_fft"] == "A3" and inf["name_acf"] == "A3", \
            "при ОСШ %s дБ нота определена неверно" % snr_target
    f.write("\n")

    # ---------- 3. подавление сетевого фона ----------
    f.write("3. ПОДАВЛЕНИЕ СЕТЕВОГО ФОНА 50/100/150 Гц (АККОРД Am, ОФЛАЙН)\n")
    f.write("-" * 72 + "\n")
    ref = synth_chord([("A3", 1.0), ("C4", 0.8), ("E4", 0.8)], 2.0)
    t = np.arange(len(ref)) / FS
    hum = (0.12 * np.sin(2 * np.pi * 50.0 * t)
           + 0.07 * np.sin(2 * np.pi * 100.0 * t + 1.0)
           + 0.05 * np.sin(2 * np.pi * 150.0 * t + 2.0))
    noisy = ref + hum + 0.006 * rng.normal(0.0, 1.0, len(ref))
    snr_before = snr_db(ref, noisy)
    f.write("ОСШ до очистки: %.1f дБ\n" % snr_before)
    for label, prm in (("БИХ Баттерворт (4-й порядок, нулевая фаза)", PipelineParams()),
                       ("КИХ Кайзера (511 отводов, нулевая фаза)", PipelineParams(lpf_type="fir"))):
        cleaned, m = clean_signal(noisy, FS, prm)
        snr_after = snr_db(ref, cleaned)
        f.write("%s:\n" % label)
        f.write("  ОСШ после очистки: %.1f дБ (улучшение %.1f дБ)\n"
                % (snr_after, snr_after - snr_before))
        f.write("  Ослабление компонент 50/100/150 Гц: %.1f / %.1f / %.1f дБ\n"
                % (m["att_50_hz_db"], m["att_100_hz_db"], m["att_150_hz_db"]))
        f.write("  Подавление ВЧ-полосы 4-10 кГц: %.1f дБ\n"
                % m["hf_suppression_db"])
    f.write("\n")
    f.close()
    snr_a, _ = clean_signal(noisy, FS, PipelineParams())
    print("3) Фон 50/100/150 Гц: ОСШ %.1f -> %.1f дБ (см. отчет)"
          % (snr_before, snr_db(ref, snr_a)))
    print("Отчет дополнен: %s" % REPORT)


if __name__ == "__main__":
    main()
