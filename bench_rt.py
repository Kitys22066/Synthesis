#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Бенчмарк реального времени: замер нагрузки поточного конвейера.

Обрабатывает 10 секунд synthesized аккорда Am блоками по ~15 мс (как в GUI)
через RealtimeChain и измеряет долю процессорного времени от длительности
звука. Дописывает раздел 4 в results_report.txt и печатает в консоль.

Замеряются три конфигурации:
  а) только очистка (режекторный каскад + ФНЧ Баттерворта);
  б) полный конвейер (очистка + дилей 350 мс + реверберация), ФНЧ Баттерворта;
  в) полный конвейер с ФНЧ КИХ Кайзера (511 отводов).

Запуск:  python bench_rt.py
"""

import datetime
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pipeline import PipelineParams, RealtimeChain
from synthesis import FS, normalize, synth_chord

REPORT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_report.txt")
DUR_S = 10.0
REPEATS = 3


def block_for_fs(fs):
    """Размер аудиоблока GUI: ~15 мс, не более 1024 отсчетов (см. gui.block_for_fs)."""
    return int(max(16, min(1024, round(0.015 * fs))))


def render_load(signal, params):
    """Медианная нагрузка (%) за REPEATS прогонов всего сигнала блоками."""
    block = block_for_fs(FS)
    n_blocks = int(np.ceil(len(signal) / block))
    chunks = [signal[i * block: (i + 1) * block] for i in range(n_blocks)]
    timings = []
    for _ in range(REPEATS):
        chain = RealtimeChain(FS, params)
        t0 = time.perf_counter()
        for ch in chunks:
            chain.process_block(ch)
        timings.append(time.perf_counter() - t0)
    return float(np.median(timings)) / DUR_S * 100.0


def main():
    signal = normalize(synth_chord([("A3", 1.0), ("C4", 0.8), ("E4", 0.8)],
                                   DUR_S), 0.85)
    clean_only = PipelineParams(echo_delay_ms=0.0, reverb_wet=0.0)
    full_butter = PipelineParams(echo_delay_ms=350.0, echo_feedback=0.45,
                                 echo_wet=0.50, reverb_wet=0.35)
    full_fir = PipelineParams(lpf_type="fir", echo_delay_ms=350.0,
                              echo_feedback=0.45, echo_wet=0.50,
                              reverb_wet=0.35)
    cases = (("очистка: режекторный каскад + ФНЧ Баттерворта", clean_only),
             ("полный конвейер (очистка + дилей + реверберация), Баттерворт", full_butter),
             ("полный конвейер с ФНЧ КИХ Кайзера (511 отводов)", full_fir))

    exists = os.path.exists(REPORT)
    f = open(REPORT, "a" if exists else "w", encoding="utf-8")
    if not exists:
        f.write("ОТЧЕТ ПО ПРОГРАММНОМУ КОМПЛЕКСУ \"ЦОС СИНТЕЗАТОРА\"\n")
        f.write("=" * 72 + "\n")
        f.write("Дата генерации: %s\n"
                % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
        f.write("Частота дискретизации: %d Гц\n\n" % FS)
    f.write("4. НАГРУЗКА РЕАЛЬНОГО ВРЕМЕНИ (10 с звука, блоки по ~15 мс,\n")
    f.write("   медиана %d прогонов; 100%% = обработка со скоростью звучания)\n"
            % REPEATS)
    f.write("-" * 72 + "\n")
    for label, prm in cases:
        load = render_load(signal, prm)
        f.write("%-58s %6.2f %%\n" % (label, load))
        print("%s: %.2f%% от реального времени" % (label, load))
    f.write("\n")
    f.close()
    print("Отчет дополнен: %s" % REPORT)


if __name__ == "__main__":
    main()
