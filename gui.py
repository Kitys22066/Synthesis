# -*- coding: utf-8 -*-
"""
Интерактивное приложение курса ЦОС: синтез аккордов и обработка звука
в реальном времени.

Возможности:
- синтез любой ноты или аккорда: 12 тонов x 21 тип аккорда = 252 аккорда,
  плюс одинарные ноты; тембры "синтезатор" и "пианино", легкое арпеджио
  (strum) при взятии аккорда;
- загрузка WAV-файла;
- очистка от сетевого фона (режекторный каскад 50/100/150 Гц) и приглушение
  (ФНЧ на выбор: БИХ Баттерворта или КИХ Кайзера, 511 отводов);
- пространственные эффекты: дилей (эхо) и реверберация;
- анализ частоты сыгранной ноты (гибрид БПФ + автокорреляция) с именем ноты;
- воспроизведение в реальном времени через sounddevice: ВСЕ ползунки
  (громкость, фильтры, эффекты) применяются к звучащему сигналу сразу,
  прямо во время воспроизведения - движок читает параметры в каждом
  аудиоблоке (~15 мс);
- офлайн-обработка с сохранением в WAV (работает и без звукового устройства).

Запуск:  python gui.py
Проверка без дисплея и аудио:  python gui.py --selftest
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import analysis
from audio_io import read_wav, write_wav
from pipeline import (PipelineParams, RealtimeChain, detect_note, process_chain,
                      clean_signal, snr_db)
from synthesis import (FS, NOTE_NAMES, CHORD_MENU, build_chord_notes,
                       chord_display_name, normalize, synth_chord, synth_note,
                       piano_note, note_to_freq)

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except Exception:
    HAS_SOUNDDEVICE = False


def block_for_fs(fs):
    """Размер аудиоблока для частоты fs: ~15 мс, но не более 1024 отсчетов.

    Блок вдвое короче минимальной задержки дилея (30 мс) - это гарантирует
    корректность кольцевых буферов движка на любой частоте дискретизации.
    """
    return int(max(16, min(1024, round(0.015 * fs))))


class App(tk.Tk):
    """Главное окно приложения."""

    def __init__(self):
        super().__init__()
        self.title("ЦОС синтезатора: 252 аккорда, очистка, анализ ноты и эффекты")
        self.geometry("840x680")
        self.minsize(780, 640)

        self.signal = None      # текущий сигнал (float, -1..1)
        self.fs = FS
        self.block = block_for_fs(FS)
        self.chain = None       # RealtimeChain активного воспроизведения
        self.stream = None      # активный OutputStream
        self.pos = 0            # позиция воспроизведения, отсчеты
        self.var_root = tk.StringVar(value="A")

        self._build_ui()
        self._update_chord_label()
        if not HAS_SOUNDDEVICE:
            self._status("Библиотека sounddevice недоступна: воспроизведение "
                         "отключено, синтез и офлайн-обработка доступны.")

    # ---------------- интерфейс ----------------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 4}

        chords = ttk.LabelFrame(self, text="Аккорды и ноты: 12 тонов x 21 тип "
                                           "(нажмите тон - аккорд прозвучит)")
        chords.pack(fill="x", **pad)
        roots = ttk.Frame(chords)
        roots.pack(fill="x", **pad)
        for c, name in enumerate(NOTE_NAMES):
            ttk.Button(roots, text=name, width=4,
                       command=lambda nm=name: self.play_chord(nm)).grid(
                row=0, column=c, padx=2)
        sel = ttk.Frame(chords)
        sel.pack(fill="x", **pad)
        ttk.Label(sel, text="Тип:").pack(side="left")
        self.cmb_type = ttk.Combobox(sel, values=[lbl for _, lbl in CHORD_MENU],
                                     state="readonly", width=24)
        self.cmb_type.current(2)  # Минор (m): по умолчанию Am
        self.cmb_type.pack(side="left", padx=4)
        self.cmb_type.bind("<<ComboboxSelected>>", self._update_chord_label)
        ttk.Label(sel, text="Октава:").pack(side="left")
        self.var_octave = tk.IntVar(value=3)
        ttk.Spinbox(sel, from_=2, to=6, width=4, textvariable=self.var_octave,
                    command=self._update_chord_label).pack(side="left", padx=4)
        ttk.Label(sel, text="Длит., с:").pack(side="left")
        self.var_dur = tk.DoubleVar(value=2.2)
        ttk.Spinbox(sel, from_=1.0, to=6.0, increment=0.2, width=4,
                    textvariable=self.var_dur).pack(side="left", padx=4)
        ttk.Label(sel, text="Тембр:").pack(side="left")
        self.cmb_timbre = ttk.Combobox(sel, values=("Синтезатор", "Пианино"),
                                       state="readonly", width=11)
        self.cmb_timbre.current(0)
        self.cmb_timbre.pack(side="left", padx=4)
        ttk.Button(sel, text="♪ Сыграть", command=self.play_selected).pack(
            side="left", padx=8)
        self.lbl_chord = ttk.Label(chords, text="Аккорд: -", foreground="#555")
        self.lbl_chord.pack(anchor="w", **pad)

        top = ttk.LabelFrame(self, text="Источник сигнала")
        top.pack(fill="x", **pad)
        ttk.Button(top, text="Открыть WAV...", command=self.load_wav).pack(
            side="left", **pad)
        ttk.Button(top, text="Анализ ноты", command=self.analyze_note).pack(
            side="left", **pad)

        clean = ttk.LabelFrame(self, text="Очистка сигнала (применяется на лету)")
        clean.pack(fill="x", **pad)
        self.var_notch = tk.BooleanVar(value=True)
        self.var_lpf = tk.BooleanVar(value=True)
        ttk.Checkbutton(clean, text="Режекторный каскад 50 / 100 / 150 Гц",
                        variable=self.var_notch).pack(anchor="w", **pad)
        row = ttk.Frame(clean)
        row.pack(fill="x", **pad)
        ttk.Checkbutton(row, text="ФНЧ (приглушение), срез",
                        variable=self.var_lpf).pack(side="left")
        self.var_cutoff = tk.IntVar(value=2000)
        ttk.Scale(row, from_=500, to=8000, variable=self.var_cutoff,
                  command=self._cutoff_label).pack(side="left", fill="x",
                                                   expand=True, padx=8)
        self.lbl_cutoff = ttk.Label(row, text="2000 Гц", width=10)
        self.lbl_cutoff.pack(side="left")
        row2 = ttk.Frame(clean)
        row2.pack(fill="x", **pad)
        ttk.Label(row2, text="Тип ФНЧ:").pack(side="left")
        self.var_lpf_type = tk.StringVar(value="БИХ Баттерворт (4-й порядок)")
        self.cmb_lpf = ttk.Combobox(row2, textvariable=self.var_lpf_type,
                                    values=("БИХ Баттерворт (4-й порядок)",
                                            "КИХ Кайзера (511 отводов)"),
                                    state="readonly", width=28)
        self.cmb_lpf.pack(side="left", padx=4)

        fx = ttk.LabelFrame(self, text="Пространственные эффекты (применяются на лету)")
        fx.pack(fill="x", **pad)
        self.var_echo = tk.IntVar(value=350)
        self.var_feedback = tk.DoubleVar(value=0.45)
        self.var_echo_wet = tk.DoubleVar(value=0.50)
        self.var_reverb = tk.DoubleVar(value=0.35)
        self._add_scale(fx, "Дилей (эхо), мс", self.var_echo, 30, 800, "%d мс")
        self._add_scale(fx, "Обратная связь дилея", self.var_feedback, 0.0, 0.8, "%.2f")
        self._add_scale(fx, "Уровень эха (мокрый сигнал)", self.var_echo_wet, 0.0, 0.8, "%.2f")
        self._add_scale(fx, "Реверберация (мокрый сигнал)", self.var_reverb, 0.0, 0.8, "%.2f")

        out = ttk.LabelFrame(self, text="Воспроизведение и сохранение")
        out.pack(fill="x", **pad)
        self.var_volume = tk.DoubleVar(value=0.9)
        self._add_scale(out, "Громкость", self.var_volume, 0.0, 1.0, "%.2f")
        brow = ttk.Frame(out)
        brow.pack(fill="x", **pad)
        self.btn_play = ttk.Button(brow, text="▶ Воспроизвести (реальное время)",
                                   command=self.play)
        self.btn_play.pack(side="left", **pad)
        self.btn_stop = ttk.Button(brow, text="■ Стоп", command=self.stop,
                                   state="disabled")
        self.btn_stop.pack(side="left", **pad)
        ttk.Button(brow, text="Сохранить обработанный WAV...",
                   command=self.save_processed).pack(side="left", **pad)

        self.lbl_note = ttk.Label(self, text="Анализ ноты: сигнал не загружен",
                                  font=("TkDefaultFont", 11, "bold"))
        self.lbl_note.pack(anchor="w", **pad)

        self.status_var = tk.StringVar(value="Готово")
        ttk.Label(self, textvariable=self.status_var, relief="sunken",
                  anchor="w").pack(fill="x", side="bottom")

        # живая привязка: любое изменение ползунков/флажков -> движок
        for var in (self.var_notch, self.var_lpf, self.var_cutoff, self.var_echo,
                    self.var_feedback, self.var_echo_wet, self.var_reverb,
                    self.var_volume, self.var_lpf_type):
            var.trace_add("write", self._push_live)

    def _add_scale(self, parent, title, var, lo, hi, fmt):
        """Ползунок с подписью значения; значение обновляется при движении."""
        frame = ttk.Frame(parent)
        frame.pack(fill="x", padx=8, pady=2)
        ttk.Label(frame, text=title, width=34).pack(side="left")
        scale = ttk.Scale(frame, from_=lo, to=hi, variable=var)
        scale.pack(side="left", fill="x", expand=True, padx=6)
        label = ttk.Label(frame, width=8, text=fmt % var.get())
        label.pack(side="left")
        var.trace_add("write", lambda *_: label.config(text=fmt % var.get()))
        return scale

    def _cutoff_label(self, *_):
        self.lbl_cutoff.config(text="%d Гц" % self.var_cutoff.get())

    def _lpf_is_fir(self):
        return self.var_lpf_type.get().startswith("КИХ")

    def _status(self, text):
        self.status_var.set(text)

    # ---------------- аккорды ----------------
    def _current_ctype(self):
        return CHORD_MENU[self.cmb_type.current()][0]

    def _chord_name(self):
        return chord_display_name(self.var_root.get(), self._current_ctype(),
                                  int(self.var_octave.get()))

    def _update_chord_label(self, *_):
        try:
            names = build_chord_notes(self.var_root.get(), self._current_ctype(),
                                      int(self.var_octave.get()))
            self.lbl_chord.config(text="Аккорд: %s  (%s)"
                                  % (self._chord_name(), ", ".join(names)))
        except Exception:
            pass

    def play_selected(self):
        self.play_chord(self.var_root.get())

    def play_chord(self, root):
        """Синтез выбранного аккорда (или ноты) и немедленное воспроизведение."""
        self.var_root.set(root)
        ctype = self._current_ctype()
        octave = int(self.var_octave.get())
        dur = float(self.var_dur.get())
        timbre = "piano" if self.cmb_timbre.get() == "Пианино" else "synth"
        names = build_chord_notes(root, ctype, octave)
        weights = [1.25] + [1.0] * (len(names) - 1)  # бас чуть плотнее
        self.fs = FS
        self.signal = normalize(
            synth_chord(list(zip(names, weights)), dur, fs=self.fs,
                        timbre=timbre, strum_ms=18.0), 0.85)
        self._update_chord_label()
        title = chord_display_name(root, ctype, octave)
        if HAS_SOUNDDEVICE:
            self.play()
            self._status("Синтезирован %s (%s): %d нот(ы), тембр \"%s\" - играет"
                         % (title, ", ".join(names), len(names),
                            "пианино" if timbre == "piano" else "синтезатор"))
        else:
            self._status("Синтезирован %s (%s); sounddevice недоступен - "
                         "используйте \"Сохранить обработанный WAV\"." % (title, ", ".join(names)))

    # ---------------- источник ----------------
    def load_wav(self):
        path = filedialog.askopenfilename(filetypes=[("WAV-файлы", "*.wav")])
        if not path:
            return
        try:
            self.fs, data = read_wav(path)
            self.signal = normalize(data, 0.9)
            self._status("Загружен: %s (%.2f с, fд = %d Гц)"
                         % (os.path.basename(path), len(data) / self.fs, self.fs))
        except Exception as exc:
            messagebox.showerror("Ошибка", "Не удалось открыть файл: %s" % exc)

    def _require_signal(self):
        if self.signal is None:
            messagebox.showinfo("Нет сигнала",
                                "Нажмите одну из кнопок тонов (C...B), "
                                "\"♪ Сыграть\" или загрузите WAV.")
            return False
        return True

    # ---------------- анализ ----------------
    def analyze_note(self):
        if not self._require_signal():
            return
        info = detect_note(self.signal, self.fs)
        self.lbl_note.config(text=(
            "Анализ ноты: БПФ %.2f Гц (~%s), АКФ %.2f Гц (~%s)"
            % (info["f_fft_hz"], info["name_fft"], info["f_acf_hz"], info["name_acf"])))
        self._status("Частота определена двумя методами")

    # ---------------- параметры конвейера ----------------
    def current_params(self):
        return PipelineParams(
            notch_freqs=(50.0, 100.0, 150.0) if self.var_notch.get() else (),
            use_lpf=self.var_lpf.get(),
            lpf_type="fir" if self._lpf_is_fir() else "butter",
            lpf_cutoff=float(self.var_cutoff.get()),
            echo_delay_ms=float(self.var_echo.get()),
            echo_feedback=float(self.var_feedback.get()),
            echo_wet=float(self.var_echo_wet.get()),
            reverb_wet=float(self.var_reverb.get()),
        )

    def _push_live(self, *_):
        """Применяет текущие значения ползунков к работающему движку на лету."""
        ch = self.chain
        if ch is None:
            return
        ch.notch_enabled = bool(self.var_notch.get())
        ch.lpf_enabled = bool(self.var_lpf.get())
        ch.set_lpf_type("fir" if self._lpf_is_fir() else "butter")
        ch.set_lpf_cutoff(float(self.var_cutoff.get()))
        ch.set_echo(float(self.var_echo.get()), float(self.var_feedback.get()))
        ch.echo_wet = float(self.var_echo_wet.get())
        ch.reverb_wet = float(self.var_reverb.get())
        ch.volume = float(self.var_volume.get())

    # ---------------- реальное время ----------------
    def play(self):
        if not self._require_signal():
            return
        if not HAS_SOUNDDEVICE:
            messagebox.showwarning("Нет звукового устройства",
                                   "sounddevice недоступен. Используйте "
                                   "\"Сохранить обработанный WAV\".")
            return
        self.stop()
        self.block = block_for_fs(self.fs)
        self.chain = RealtimeChain(self.fs, self.current_params(),
                                   volume=float(self.var_volume.get()))
        self.pos = 0
        self.stream = sd.OutputStream(
            samplerate=self.fs, channels=1, dtype="float32",
            blocksize=self.block, callback=self._audio_callback)
        self.stream.start()
        self.btn_play.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._status("Реальное время: блоки по %d отсч. (~%.0f мс) - ползунки "
                     "и громкость применяются во время звучания"
                     % (self.block, 1000.0 * self.block / self.fs))

    def _audio_callback(self, outdata, frames, time_info, status):
        block = self.signal[self.pos: self.pos + frames]
        if len(block) < frames:
            block = np.pad(block, (0, frames - len(block)))
        processed = self.chain.process_block(block)
        outdata[:] = np.clip(processed, -1.0, 1.0).astype(np.float32).reshape(-1, 1)
        self.pos += frames
        if self.pos >= len(self.signal):
            self.pos = 0  # циклическое воспроизведение

    def stop(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.chain = None
        self.btn_play.config(state="normal")
        self.btn_stop.config(state="disabled")

    # ---------------- офлайн ----------------
    def save_processed(self):
        if not self._require_signal():
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav",
                                            filetypes=[("WAV-файлы", "*.wav")])
        if not path:
            return
        processed, _ = process_chain(self.signal, self.fs, self.current_params())
        write_wav(path, processed, self.fs)
        self._status("Сохранен обработанный сигнал (нормируется по пику): %s"
                     % os.path.basename(path))

    def close(self):
        self.stop()
        super().destroy()


def selftest():
    """Автопроверка без дисплея и аудио: конвейер, живые ползунки, аккорды."""
    print("1) Офлайн-конвейер...")
    signal = normalize(synth_chord([("A3", 1.0), ("C4", 0.8), ("E4", 0.8)], 1.5), 0.85)
    params = PipelineParams(echo_delay_ms=350.0, reverb_wet=0.3)
    processed, _ = process_chain(signal, FS, params)
    assert len(processed) == len(signal)
    assert np.all(np.isfinite(processed))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "audio", "gui_selftest_processed.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    write_wav(out, processed, FS)
    print("   OK, файл %s" % out)

    print("2) Поточный движок: громкость и ползунки на лету...")
    block = block_for_fs(FS)
    params2 = PipelineParams(echo_delay_ms=350.0, echo_feedback=0.45,
                             echo_wet=0.5, reverb_wet=0.35)
    n_blocks = int(np.ceil(len(signal) / block))

    def render(chain):
        buf = np.zeros_like(signal)
        for i in range(n_blocks):
            lo = i * block
            hi = min(lo + block, len(signal))
            buf[lo:hi] = chain.process_block(signal[lo:hi])
        return buf

    chain = RealtimeChain(FS, params2, volume=0.9)
    out1 = render(chain)
    chain_vol = RealtimeChain(FS, params2, volume=0.45)
    out2 = render(chain_vol)
    assert np.allclose(out2, 0.5 * out1, atol=1e-9), "громкость не применяется"
    assert np.all(np.isfinite(out1))
    # смена параметров во время воспроизведения меняет звук
    chain.set_lpf_cutoff(500.0)
    chain.set_echo(500.0, 0.7)
    chain.echo_wet = 0.6
    chain.reverb_wet = 0.6
    out3 = render(chain)
    assert not np.allclose(out3, out1), "ползунки не влияют на сигнал"
    p1 = analysis.band_power_db(out1, FS, 4000, 10000)
    p3 = analysis.band_power_db(out3, FS, 4000, 10000)
    assert p3 < p1, "ФНЧ 500 Гц не ослабил высокие частоты"
    print("   OK: громкость масштабирует сигнал точно; ВЧ-полоса после смены "
          "среза: %.1f дБ -> %.1f дБ" % (p1, p3))

    print("3) Каталог аккордов: 12 тонов x 21 тип...")
    assert build_chord_notes("A", "m", 3) == ["A3", "C4", "E4"]
    assert chord_display_name("A", "m", 3) == "Am"
    assert chord_display_name("C", "maj", 3) == "C"
    assert chord_display_name("F#", "maj7", 3) == "F#maj7"
    assert chord_display_name("A", "note", 4) == "A4"
    count = 0
    for root in NOTE_NAMES:
        for key, _ in CHORD_MENU[1:]:
            sig = synth_chord(build_chord_notes(root, key, 3), 0.12, FS)
            assert np.all(np.isfinite(sig)) and np.max(np.abs(sig)) > 1e-6
            count += 1
    sig = synth_chord(["A3", "C4", "E4"], 0.4, FS, strum_ms=18.0)
    assert np.all(np.isfinite(sig)) and np.max(np.abs(sig)) > 1e-6
    print("   OK: синтезировано %d аккордов + нота с арпеджио (strum 18 мс)"
          % count)

    print("4) Детекция ноты (гибрид БПФ + АКФ) на демонстрационном аккорде Am...")
    info = detect_note(signal, FS)
    print("   БПФ: %.2f Гц (%s, %+.2f цент.); АКФ: %.2f Гц (%s, %+.2f цент.)"
          % (info["f_fft_hz"], info["name_fft"], info["cents_fft"],
             info["f_acf_hz"], info["name_acf"], info["cents_acf"]))
    assert info["name_fft"] == "A3" and abs(info["cents_fft"]) < 15.0, \
        "БПФ неверно определила аккорд: %s" % info["name_fft"]
    assert info["name_acf"] == "A3" and abs(info["cents_acf"]) < 15.0, \
        "АКФ дала октавную ошибку на аккорде: %s (%.2f Гц)" % (
            info["name_acf"], info["f_acf_hz"])

    print("5) Точность детекции одиночных нот C2...C5 (критерий < 2 центов)...")
    worst_fft = worst_acf = 0.0
    for nm in ("C2", "F2", "A2", "D3", "A3", "E4", "A4", "C5"):
        f0 = note_to_freq(nm)
        inf = detect_note(synth_note(f0, 1.2), FS)
        cents_fft = 1200.0 * np.log2(inf["f_fft_hz"] / f0)
        cents_acf = 1200.0 * np.log2(inf["f_acf_hz"] / f0)
        worst_fft = max(worst_fft, abs(cents_fft))
        worst_acf = max(worst_acf, abs(cents_acf))
        assert inf["name_fft"] == nm and abs(cents_fft) < 2.0, \
            "БПФ, %s: %s (%.2f Гц, %+.2f цент.)" % (nm, inf["name_fft"],
                                                    inf["f_fft_hz"], cents_fft)
        assert inf["name_acf"] == nm and abs(cents_acf) < 2.0, \
            "АКФ, %s: %s (%.2f Гц, %+.2f цент.)" % (nm, inf["name_acf"],
                                                    inf["f_acf_hz"], cents_acf)
    print("   OK: худшая ошибка БПФ %.3f цент., АКФ %.3f цент."
          % (worst_fft, worst_acf))

    print("6) Помехоустойчивость: нота A3 + белый шум, ОСШ 5 дБ...")
    rng = np.random.default_rng(7)
    f0 = note_to_freq("A3")
    note = synth_note(f0, 1.2)
    noise = rng.normal(0.0, 1.0, len(note))
    noise *= np.sqrt(float(np.mean(note ** 2)) / 10.0 ** 0.5
                     / float(np.mean(noise ** 2)))
    inf = detect_note(note + noise, FS)
    print("   БПФ: %.2f Гц (%s); АКФ: %.2f Гц (%s)"
          % (inf["f_fft_hz"], inf["name_fft"], inf["f_acf_hz"], inf["name_acf"]))
    assert inf["name_fft"] == "A3" and abs(inf["cents_fft"]) < 10.0, \
        "БПФ при ОСШ 5 дБ: %s (%.2f Гц)" % (inf["name_fft"], inf["f_fft_hz"])
    assert inf["name_acf"] == "A3" and abs(inf["cents_acf"]) < 10.0, \
        "АКФ при ОСШ 5 дБ: %s (%.2f Гц)" % (inf["name_acf"], inf["f_acf_hz"])

    print("7) Очистка от сетевого фона (Баттерворт и КИХ Кайзера)...")
    ref = synth_chord([("A3", 1.0), ("C4", 0.8), ("E4", 0.8)], 2.0)
    t = np.arange(len(ref)) / FS
    hum = (0.12 * np.sin(2 * np.pi * 50.0 * t)
           + 0.07 * np.sin(2 * np.pi * 100.0 * t + 1.0)
           + 0.05 * np.sin(2 * np.pi * 150.0 * t + 2.0))
    noisy = ref + hum + 0.006 * rng.normal(0.0, 1.0, len(ref))
    snr_before = snr_db(ref, noisy)
    cleaned, metrics = clean_signal(noisy, FS, PipelineParams())
    cleaned_fir, metrics_fir = clean_signal(noisy, FS, PipelineParams(lpf_type="fir"))
    snr_after = snr_db(ref, cleaned)
    snr_after_fir = snr_db(ref, cleaned_fir)
    print("   ОСШ: %.1f дБ -> %.1f дБ (Баттерворт) / %.1f дБ (КИХ Кайзера)"
          % (snr_before, snr_after, snr_after_fir))
    print("   Ослабление компонент фона 50/100/150 Гц: %.1f / %.1f / %.1f дБ"
          % (metrics["att_50_hz_db"], metrics["att_100_hz_db"],
             metrics["att_150_hz_db"]))
    print("   Подавление ВЧ-полосы 4-10 кГц: %.1f дБ (Баттерворт), %.1f дБ (КИХ)"
          % (metrics["hf_suppression_db"], metrics_fir["hf_suppression_db"]))
    assert snr_after - snr_before > 10.0 and snr_after_fir - snr_before > 10.0, \
        "очистка не улучшила ОСШ на 10 дБ"
    assert metrics["att_50_hz_db"] >= 18.0 and metrics["att_100_hz_db"] >= 25.0 \
        and metrics["att_150_hz_db"] >= 30.0, "фон 50/100/150 Гц подавлен слабее нормы"
    assert metrics_fir["hf_suppression_db"] > 25.0, "КИХ не ослабил ВЧ-полосу"

    print("8) Тембр \"пианино\" на коротких нотах (регрессия бага < 0.16 с)...")
    for d in (0.05, 0.08, 0.12, 0.15, 0.2, 0.5):
        s = piano_note(220.0, d)
        assert len(s) == int(d * FS) and np.all(np.isfinite(s)) \
            and np.max(np.abs(s)) > 0.1, "piano_note не работает при dur=%s" % d
    ch_short = synth_chord(["A3", "C4", "E4"], 0.09, FS, timbre="piano")
    assert np.all(np.isfinite(ch_short)) and np.max(np.abs(ch_short)) > 0.05
    print("   OK: ноты 0.05...0.5 с и аккорд 0.09 с синтезируются корректно")

    print("9) Построение интерфейса (если доступен дисплей)...")
    try:
        app = App()
        app.update()
        app.destroy()
        print("   OK: окно создается без ошибок")
    except tk.TclError as exc:
        print("   Дисплей недоступен (%s) - пропуск проверки UI" % exc)

    print("SELFTEST PASSED")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        app = App()
        app.protocol("WM_DELETE_WINDOW", app.close)
        app.mainloop()
