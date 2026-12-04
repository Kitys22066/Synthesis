# -*- coding: utf-8 -*-
"""
Конвейер обработки аудиосигнала синтезатора:
очистка от сетевого фона и шума -> анализ частоты ноты -> пространственные эффекты.

Реализован в двух вариантах:
- офлайн-обработка целого сигнала (process_chain);
- поточная обработка блоками для реального времени (RealtimeChain).
"""

import numpy as np
from dataclasses import dataclass
from scipy.signal import lfilter, sosfilt, sosfilt_zi, lfilter_zi, sosfiltfilt, filtfilt

import analysis
import effects
import filters
from synthesis import freq_to_note_name


@dataclass
class PipelineParams:
    """Параметры конвейера обработки."""
    notch_freqs: tuple = (50.0, 100.0, 150.0)  # центры режекторных фильтров, Гц
    notch_q: float = 30.0                      # добротность режекторных фильтров
    use_lpf: bool = True                       # применять ли ФНЧ
    lpf_type: str = "butter"                   # тип ФНЧ: "butter" (БИХ) | "fir" (КИХ Кайзера)
    lpf_cutoff: float = 2000.0                 # частота среза ФНЧ, Гц
    lpf_order: int = 4                         # порядок фильтра Баттерворта
    echo_delay_ms: float = 0.0                 # задержка дилея, мс (0 - выключен)
    echo_feedback: float = 0.45                # коэффициент обратной связи дилея
    echo_wet: float = 0.50                     # доля мокрого сигнала дилея
    reverb_wet: float = 0.0                    # доля мокрого сигнала реверберации


def snr_db(ref, test):
    """
    Отношение сигнал/шум сигнала test относительно эталона ref, дБ:
    SNR = 10*lg( P_ref / P_(test - ref) ).
    """
    ref = np.asarray(ref, dtype=float)
    test = np.asarray(test, dtype=float)[: len(ref)]
    err = test - ref
    p_sig = float(np.sum(ref ** 2))
    p_err = float(np.sum(err ** 2))
    return 10.0 * np.log10(p_sig / (p_err + 1e-20))


def detect_note(x, fs):
    """
    Анализ частоты сыгранной ноты: БПФ (независимая оценка) и АКФ в гибридном
    режиме (октаву подсказывает БПФ, точность дает автокорреляция - на
    аккордах чистая АКФ октавно-неоднозначна).
    Возвращает словарь с частотами по БПФ и АКФ, ближайшими нотами
    и отклонениями в центах.
    """
    f_fft = analysis.detect_f0_fft(x, fs)
    # диапазон АКФ расширяем так, чтобы гарантированно накрывать оценку БПФ
    f_acf = analysis.detect_f0_autocorr(x, fs, fmax=max(1000.0, f_fft * 1.5),
                                        f_ref=f_fft)
    name_fft, cents_fft = freq_to_note_name(f_fft)
    name_acf, cents_acf = freq_to_note_name(f_acf)
    return {
        "f_fft_hz": f_fft, "name_fft": name_fft, "cents_fft": cents_fft,
        "f_acf_hz": f_acf, "name_acf": name_acf, "cents_acf": cents_acf,
    }


def clean_signal(x, fs, params, zero_phase=True):
    """
    Очистка сигнала: каскад режекторных фильтров (сетевой фон) + ФНЧ.

    ФНЧ двух классов (params.lpf_type):
      "butter" - БИХ Баттерворта порядка params.lpf_order;
      "fir"    - КИХ с окном Кайзера (511 отводов, линейная ФЧХ).

    zero_phase=True  - фильтрация нулевой фазы (офлайн): исключает фазовые
                       искажения сигнала, ослабление в полосе режекции
                       удваивается; для КИХ корректна, т.к. он имеет линейную
                       ФЧХ (у КИХ недостаточная длина сигнала -> каузальный
                       вариант);
    zero_phase=False - каузальная фильтрация, как в реальном времени.
    Возвращает (очищенный сигнал, словарь метрик).
    """
    x = np.asarray(x, dtype=float)
    sos = filters.design_notch_bank(fs, params.notch_freqs, params.notch_q)
    if zero_phase:
        y = sosfiltfilt(sos, x)
    else:
        y = sosfilt(sos, x)
    metrics = {}
    for f0 in params.notch_freqs:
        metrics["att_%d_hz_db" % int(f0)] = analysis.component_attenuation_db(x, y, fs, f0)
    if params.use_lpf:
        if params.lpf_type == "fir":
            h = filters.design_fir_lpf(fs, params.lpf_cutoff)
            if zero_phase and len(y) > 3 * len(h):
                y = filtfilt(h, [1.0], y)
            else:
                y = lfilter(h, [1.0], y)
        else:
            b, a = filters.design_butter_lpf(fs, params.lpf_cutoff, params.lpf_order)
            y = filtfilt(b, a, y) if zero_phase else lfilter(b, a, y)
        metrics["hf_suppression_db"] = analysis.band_power_db(x, fs, 4000, 10000) - \
            analysis.band_power_db(y, fs, 4000, 10000)
    return y, metrics


def process_chain(x, fs, params):
    """Полный офлайн-конвейер: очистка + дилей + реверберация (свертка с ИХ)."""
    y, metrics = clean_signal(x, fs, params)
    if params.echo_delay_ms > 0:
        y = effects.echo_effect(y, fs, params.echo_delay_ms, params.echo_feedback,
                                wet=params.echo_wet)
    if params.reverb_wet > 0:
        y = effects.reverb_effect(y, fs, wet=params.reverb_wet)
    return y, metrics


class RealtimeChain:
    """
    Поточный процессор для режима реального времени.

    Все регулируемые параметры (громкость, режимы фильтров, настройки
    эффектов) хранятся как обычные атрибуты и читаются заново в каждом
    аудиоблоке, поэтому изменения из интерфейса применяются к звучащему
    сигналу немедленно. Фильтры хранят внутреннее состояние (zi) между
    блоками, поэтому каскад секций эквивалентен обработке всего сигнала
    целиком.

    Дилей и гребенчатые фильтры реверберации реализованы кольцевыми
    буферами с векторным чтением/записью целого блока (без цикла по
    отсчетам): это на порядки быстрее БИХ-фильтра с длинной задержкой и
    позволяет менять задержку на лету. Условие корректности - длина блока
    не больше минимальной задержки (гарантируется выбором blocksize в
    gui.block_for_fs). Реверберация - модель Шредера: 4 параллельных
    гребенчатых фильтра y[n] = x[n] + g*y[n-D] и 2 последовательных
    всепропускающих фильтра.
    """

    ECHO_MAX_MS = 800.0                    # глубина кольцевого буфера дилея
    COMB_MS = (29.7, 37.1, 41.1, 43.7)     # задержки гребенчатых фильтров
    COMB_G = 0.78                          # обратная связь гребенок
    AP_MS = (5.0, 1.7)                     # задержки всепропускающих фильтров
    AP_G = 0.7                             # коэффициент всепропускающих

    def __init__(self, fs, params=None, volume=0.9):
        params = params if params is not None else PipelineParams()
        self.fs = fs
        self.volume = float(volume)        # громкость, меняется на лету
        # --- каскад режекторных фильтров (включается флагом notch_enabled) ---
        freqs = params.notch_freqs if params.notch_freqs else (50.0, 100.0, 150.0)
        self.notch_enabled = bool(params.notch_freqs)
        self.sos = filters.design_notch_bank(fs, freqs, params.notch_q)
        self.zi_sos = sosfilt_zi(self.sos)
        # --- ФНЧ (тип и срез меняются методами set_lpf_type/set_lpf_cutoff) ---
        self.lpf_enabled = bool(params.use_lpf)
        self.lpf_type = str(getattr(params, "lpf_type", "butter"))
        self.lpf_order = int(params.lpf_order)
        self.lpf_cutoff = float(params.lpf_cutoff)
        self.ba_lpf = self._design_lpf(self.lpf_cutoff)
        self.zi_lpf = np.zeros(max(len(self.ba_lpf[0]), len(self.ba_lpf[1])) - 1)
        # --- дилей: кольцевой буфер эхо-сигнала (обратная связь на выходе) ---
        self.echo_wet = float(params.echo_wet)
        self.echo_fb = float(params.echo_feedback)
        self.echo_buf = np.zeros(max(int(self.ECHO_MAX_MS / 1000.0 * fs), 2))
        self.echo_pos = 0
        self.echo_D = self._ms_to_samples(params.echo_delay_ms)
        # --- реверберация Шредера ---
        self.reverb_wet = float(params.reverb_wet)
        self.comb_D = [self._ms_to_samples(ms) for ms in self.COMB_MS]
        self.comb_buf = [np.zeros(D) for D in self.comb_D]
        self.comb_pos = [0 for _ in self.comb_D]
        self.ap = []
        for ms in self.AP_MS:
            D = self._ms_to_samples(ms)
            b = np.zeros(D + 1)
            b[0], b[D] = -self.AP_G, 1.0
            a = np.zeros(D + 1)
            a[0], a[D] = 1.0, -self.AP_G
            self.ap.append([b, a, np.zeros(D)])

    def _ms_to_samples(self, ms):
        return max(int(round(float(ms) / 1000.0 * self.fs)), 1)

    # ---------- live-параметры (вызываются из интерфейса) ----------
    def _design_lpf(self, cutoff_hz):
        """Проектирование ФНЧ выбранного класса: 'butter' - БИХ Баттерворта,
        'fir' - КИХ с окном Кайзера (возвращает (b, a) в обоих случаях)."""
        if self.lpf_type == "fir":
            return (filters.design_fir_lpf(self.fs, cutoff_hz), [1.0])
        return filters.design_butter_lpf(self.fs, cutoff_hz, self.lpf_order)

    def set_lpf_cutoff(self, cutoff_hz):
        """Пересчет коэффициентов ФНЧ под новый срез (состояние zi сохраняется)."""
        self.lpf_cutoff = float(cutoff_hz)
        self.ba_lpf = self._design_lpf(self.lpf_cutoff)
        n_zi = max(len(self.ba_lpf[0]), len(self.ba_lpf[1])) - 1
        if len(self.zi_lpf) != n_zi:
            self.zi_lpf = np.zeros(n_zi)

    def set_lpf_type(self, lpf_type):
        """Смена класса ФНЧ ('butter'/'fir'); память фильтра сбрасывается -
        у БИХ и КИХ разная длина состояния."""
        if str(lpf_type) == self.lpf_type:
            return
        self.lpf_type = str(lpf_type)
        self.ba_lpf = self._design_lpf(self.lpf_cutoff)
        self.zi_lpf = np.zeros(max(len(self.ba_lpf[0]), len(self.ba_lpf[1])) - 1)

    def set_echo(self, delay_ms, feedback):
        """Новая задержка и обратная связь дилея; при смене задержки буфер
        очищается, чтобы не читать устаревшие отсчеты (щелчки исключены)."""
        D = self._ms_to_samples(delay_ms)
        if D != self.echo_D:
            self.echo_buf[:] = 0.0
        self.echo_D = D
        self.echo_fb = float(min(max(feedback, 0.0), 0.95))

    # ---------- обработка ----------
    @staticmethod
    def _ring_write(buf, pos, e):
        """Запись блока e в кольцевой буфер с позиции pos (с переносом)."""
        L = len(buf)
        iend = pos + len(e)
        if iend <= L:
            buf[pos:iend] = e
        else:
            k = L - pos
            buf[pos:] = e[:k]
            buf[:iend - L] = e[k:]

    def _echo_block(self, x):
        """Дилей: e[n] = x[n] + fb*e[n-D], выход (1-wet)*x + wet*e."""
        n = len(x)
        L = len(self.echo_buf)
        D = min(self.echo_D, L)
        idx = (self.echo_pos - D + np.arange(n)) % L
        e = x + self.echo_fb * self.echo_buf[idx]
        self._ring_write(self.echo_buf, self.echo_pos, e)
        self.echo_pos = (self.echo_pos + n) % L
        return (1.0 - self.echo_wet) * x + self.echo_wet * e

    def _reverb_block(self, x):
        """Реверберация Шредера: 4 гребенки (кольцевые буферы) + 2 всеpass."""
        n = len(x)
        acc = np.zeros(n)
        for i, D in enumerate(self.comb_D):
            buf, pos = self.comb_buf[i], self.comb_pos[i]
            idx = (pos - D + np.arange(n)) % D
            e = x + self.COMB_G * buf[idx]
            self._ring_write(buf, pos, e)
            self.comb_pos[i] = (pos + n) % D
            acc += e
        acc /= len(self.comb_D)
        for ap in self.ap:
            b, a, zi = ap
            acc, zi_new = lfilter(b, a, acc, zi=zi)
            ap[2] = zi_new
        return (1.0 - self.reverb_wet) * x + self.reverb_wet * acc

    def process_block(self, x):
        """Обработка одного блока; длина выхода равна длине входа. Все
        параметры читаются из атрибутов при каждом вызове - их можно менять
        во время воспроизведения."""
        x = np.asarray(x, dtype=float)
        y = x
        if self.notch_enabled:
            y, self.zi_sos = sosfilt(self.sos, y, zi=self.zi_sos)
        if self.lpf_enabled:
            b, a = self.ba_lpf
            y, self.zi_lpf = lfilter(b, a, y, zi=self.zi_lpf)
        if self.echo_wet > 0.0 and self.echo_D > 1:
            y = self._echo_block(y)
        if self.reverb_wet > 0.0:
            y = self._reverb_block(y)
        return self.volume * y
