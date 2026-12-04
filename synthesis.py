# -*- coding: utf-8 -*-
"""
Аддитивный синтез звуков музыкального синтезатора.

Модуль реализует:
- перевод имени ноты в частоту и обратно (равномерно темперированный строй, A4 = 440 Гц);
- генератор огибающей ADSR (Attack - Decay - Sustain - Release);
- аддитивный синтез ноты по гармонической модели с настраиваемыми параметрами тембра;
- упрощённую модель звука акустического фортепиано (негармоничность обертонов,
  независимое затухание гармоник, шум ударного молоточка);
- построение аккордов и мелодических последовательностей.
"""

import numpy as np

FS = 44100            # частота дискретизации, Гц
A4_FREQ = 440.0       # эталонная частота ноты A4 (ля первой октавы), Гц
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_to_freq(note, a4=A4_FREQ):
    """Частота ноты по имени ('A4', 'C#3') в равномерно темперированном строе, Гц."""
    name = note.strip()
    octave = int(name[-1])
    pitch = NOTE_NAMES.index(name[:-1])
    midi = 12 * (octave + 1) + pitch
    return a4 * 2.0 ** ((midi - 69) / 12.0)


def freq_to_note_name(freq, a4=A4_FREQ):
    """Ближайшее имя ноты и отклонение от него в центах для заданной частоты."""
    midi_float = 69 + 12 * np.log2(freq / a4)
    midi = int(round(midi_float))
    nominal = a4 * 2.0 ** ((midi - 69) / 12.0)
    cents = 1200 * np.log2(freq / nominal)
    return "%s%d" % (NOTE_NAMES[midi % 12], midi // 12 - 1), float(cents)


def adsr_envelope(n_samples, fs, attack=0.02, decay=0.20, sustain=0.60, release=0.30):
    """
    Линейная огибающая ADSR длиной n_samples отсчётов.

    attack, decay, release - длительности этапов в секундах;
    sustain - уровень стационарной части (0..1).
    Если суммарная длительность этапов превышает длину ноты, все этапы
    пропорционально сжимаются, чтобы огибающая всегда завершалась
    плавным спадом до нуля (без щелчка на обрыве).
    """
    na0, nd0, nr0 = int(attack * fs), int(decay * fs), int(release * fs)
    if na0 + nd0 + nr0 > n_samples:  # короткая нота: сжимаем этапы
        scale = n_samples / float(na0 + nd0 + nr0)
        na0, nd0, nr0 = (int(na0 * scale), int(nd0 * scale), int(nr0 * scale))
    env = np.zeros(n_samples)
    na = min(na0, n_samples)
    nd = min(nd0, n_samples - na)
    nr = min(nr0, n_samples - na - nd)
    ns = max(n_samples - na - nd - nr, 0)
    idx = 0
    if na:
        env[idx:idx + na] = np.linspace(0.0, 1.0, na, endpoint=False)
        idx += na
    if nd:
        env[idx:idx + nd] = np.linspace(1.0, sustain, nd, endpoint=False)
        idx += nd
    if ns:
        env[idx:idx + ns] = sustain
        idx += ns
    if nr:
        start = env[idx - 1] if idx else sustain
        env[idx:idx + nr] = np.linspace(start, 0.0, nr)
    return env


def additive_note(freq, dur, fs=FS, n_partials=20, rolloff=1.5,
                  inharmonicity=0.0, partial_decay=None, adsr=None, seed=1):
    """
    Синтез ноты аддитивным методом (сумма синусоид-обертонов).

    freq            - основная частота f0, Гц;
    dur             - длительность, с;
    n_partials      - число обертонов K;
    rolloff         - показатель спада амплитуд (a_k = 1 / k^rolloff);
    inharmonicity   - коэффициент негармоничности B: f_k = k*f0*sqrt(1 + B*k^2);
    partial_decay   - массив постоянных времени затухания обертонов (с) или None;
    adsr            - кортеж (attack, decay, sustain, release) или None.
    """
    n = int(dur * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2.0 * np.pi, n_partials)
    amps = 1.0 / np.arange(1, n_partials + 1) ** rolloff
    sig = np.zeros(n)
    for k in range(1, n_partials + 1):
        fk = k * freq * np.sqrt(1.0 + inharmonicity * k * k)
        if fk >= 0.45 * fs:  # обертоны выше Найквиста не синтезируются
            break
        osc = np.sin(2.0 * np.pi * fk * t + phases[k - 1])
        if partial_decay is not None:
            osc = osc * np.exp(-t / partial_decay[k - 1])
        sig += amps[k - 1] * osc
    if adsr is not None:
        sig *= adsr_envelope(n, fs, *adsr)
    return sig


def synth_note(freq, dur, fs=FS, seed=1):
    """
    Нота "электронного синтезатора": точный гармонический ряд
    (a_k = 1/k^1.5, ровно k*f0) и огибающая ADSR.
    """
    adsr = (0.02, 0.20, 0.60, 0.30)
    return additive_note(freq, dur, fs=fs, n_partials=20, rolloff=1.5,
                         adsr=adsr, seed=seed)


def piano_note(freq, dur, fs=FS, B=2.5e-4, seed=2):
    """
    Упрощённая модель ноты акустического фортепиано:
    - негармоничность обертонов f_k = k*f0*sqrt(1 + B*k^2), B = 2.5e-4 (средний регистр);
    - быстрый спад амплитуд (a_k = 1/k^1.7) и ускоренное затухание верхних обертонов;
    - короткий шумовой всплеск при ударе молоточка;
    - мягкая атака 8 мс и плавное финальное затухание.
    """
    n = int(dur * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(seed)
    sig = np.zeros(n)
    n_partials, tau1 = 16, 1.4
    for k in range(1, n_partials + 1):
        fk = k * freq * np.sqrt(1.0 + B * k * k)
        if fk >= 0.45 * fs:
            break
        amp = 1.0 / k ** 1.7
        tau = tau1 / (1.0 + 0.4 * (k - 1))  # верхние обертоны затухают быстрее
        sig += amp * np.sin(2.0 * np.pi * fk * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    # шумовой всплеск молоточка: широкополосный шум ~15 мс, сглаженный ФНЧ
    hammer = rng.normal(0.0, 1.0, n)
    kernel = np.ones(16) / 16.0
    hammer = np.convolve(hammer, kernel, mode="same")
    nh = int(0.015 * fs)
    burst = np.zeros(n)
    burst[:nh] = hammer[:nh] * np.exp(-np.arange(nh) / (0.005 * fs))
    sig += 0.35 * burst
    # мягкая атака и финальное затухание (устранение щелчков на границах);
    # длины этапов ограничиваются длиной ноты: на коротких нотах (< 0.16 с)
    # атака и спад пропорционально ужимаются и не перекрываются
    na = min(int(0.008 * fs), n)
    nr = min(int(0.15 * fs), max(n - na, 0))
    if na:
        sig[:na] *= np.linspace(0.0, 1.0, na)
    if nr:
        sig[-nr:] *= np.linspace(1.0, 0.0, nr)
    return sig


def synth_chord(notes, dur, fs=FS, timbre="synth", seed=1, strum_ms=0.0):
    """
    Аккорд: сумма нот с весами. notes - список имён нот ('A3', 'C4', ...)
    или пар (имя, вес). timbre - 'synth' | 'piano'.
    strum_ms - задержка взятия каждой следующей ноты, мс (легкое арпеджио;
    0 - все ноты одновременно, как в демонстрационном прогоне).
    """
    weights = []
    if all(isinstance(n, tuple) for n in notes):
        names = [n[0] for n in notes]
        weights = [n[1] for n in notes]
    else:
        names = list(notes)
        weights = [1.0] * len(names)
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    total = np.zeros(int(dur * fs))
    for i, name in enumerate(names):
        f = note_to_freq(name)
        if timbre == "piano":
            note = piano_note(f, dur, fs=fs, seed=seed + i)
        else:
            note = synth_note(f, dur, fs=fs, seed=seed + i)
        off = int(round(strum_ms / 1000.0 * fs)) * i
        if off:
            if off >= len(total):
                continue
            note = note[: len(total) - off]
        total[off: off + len(note)] += weights[i] * note
    return total


def synth_melody(seq, note_dur=0.42, gap=0.03, fs=FS, seed=1):
    """
    Мелодическая последовательность: ноты из списка seq звучат подряд
    с короткой паузой gap. Каждая нота синтезируется с укороченной ADSR.
    """
    pieces = []
    for i, name in enumerate(seq):
        f = note_to_freq(name)
        note = additive_note(f, note_dur, fs=fs, n_partials=20, rolloff=1.5,
                             adsr=(0.01, 0.10, 0.70, 0.12), seed=seed + i)
        pieces.append(note)
        pieces.append(np.zeros(int(gap * fs)))
    return np.concatenate(pieces)


def normalize(x, peak=0.85):
    """Нормировка амплитуды сигнала к заданному пиковому значению."""
    m = np.max(np.abs(x))
    return x * (peak / m) if m > 0 else x


# ---------------- каталог аккордов ----------------
# Интервалы (в полутонах от основного тона) для 21 типа аккордов.
CHORD_INTERVALS = {
    "maj": (0, 4, 7),          # мажор
    "m": (0, 3, 7),            # минор
    "dim": (0, 3, 6),          # уменьшенный
    "aug": (0, 4, 8),          # увеличенный
    "sus2": (0, 2, 7),         # с задержанной секундой
    "sus4": (0, 5, 7),         # с задержанной квартой
    "add9": (0, 4, 7, 14),     # с добавленной ноной
    "6": (0, 4, 7, 9),         # секстаккорд
    "m6": (0, 3, 7, 9),        # минорный секстаккорд
    "7": (0, 4, 7, 10),        # доминантсептаккорд
    "maj7": (0, 4, 7, 11),     # мажорный септаккорд
    "m7": (0, 3, 7, 10),       # минорный септаккорд
    "mMaj7": (0, 3, 7, 11),    # минорно-мажорный септаккорд
    "m7b5": (0, 3, 6, 10),     # полууменьшенный
    "dim7": (0, 3, 6, 9),      # уменьшенный септаккорд
    "7sus4": (0, 5, 7, 10),    # септаккорд с задержанной квартой
    "9": (0, 4, 7, 10, 14),    # нонаккорд
    "maj9": (0, 4, 7, 11, 14), # мажорный нонаккорд
    "m9": (0, 3, 7, 10, 14),   # минорный нонаккорд
    "11": (0, 4, 7, 10, 14, 17),  # ундецимаккорд
    "13": (0, 4, 7, 10, 14, 21),  # терцдецимаккорд
}

# Русские названия типов аккордов для интерфейса.
CHORD_LABELS = {
    "maj": "Мажор (maj)",
    "m": "Минор (m)",
    "dim": "Уменьшенный (dim)",
    "aug": "Увеличенный (aug)",
    "sus2": "Sus2 (sus2)",
    "sus4": "Sus4 (sus4)",
    "add9": "С добавленной 9-й (add9)",
    "6": "Секстаккорд (6)",
    "m6": "Минорный секст (m6)",
    "7": "Доминантсепт (7)",
    "maj7": "Мажорный септ (maj7)",
    "m7": "Минорный септ (m7)",
    "mMaj7": "Мин-мажорный септ (mMaj7)",
    "m7b5": "Полууменьшенный (m7b5)",
    "dim7": "Уменьшенный септ (dim7)",
    "7sus4": "Септ-сус4 (7sus4)",
    "9": "Нонаккорд (9)",
    "maj9": "Мажорная нона (maj9)",
    "m9": "Минорная нона (m9)",
    "11": "Ундецима (11)",
    "13": "Терцдецима (13)",
}

# Меню выбора в интерфейсе: одинарная нота + 21 тип аккорда.
CHORD_MENU = (("note", "Одинарная нота"),) + tuple(
    (key, CHORD_LABELS[key]) for key in CHORD_INTERVALS)


def _strip_octave(root):
    """Отделяет номер октавы: 'A3' -> 'A'; проверяет имя ноты."""
    name = root.strip()
    if name and name[-1].isdigit():
        name = name[:-1]
    if name not in NOTE_NAMES:
        raise ValueError("Неизвестная нота: %r" % root)
    return name


def build_chord_notes(root, ctype="maj", octave=3):
    """
    Список имён нот аккорда: корень root ('A'...'B', допускается 'A3') в
    октаве octave + интервалы типа ctype ('note' - одинарная нота).
    Возвращает имена вида 'C4'.
    """
    pitch = NOTE_NAMES.index(_strip_octave(root))
    midi_root = 12 * (int(octave) + 1) + pitch
    intervals = (0,) if ctype == "note" else CHORD_INTERVALS[ctype]
    return ["%s%d" % (NOTE_NAMES[(midi_root + iv) % 12], (midi_root + iv) // 12 - 1)
            for iv in intervals]


def chord_display_name(root, ctype="maj", octave=3):
    """Краткое имя аккорда для интерфейса ('Am', 'F#maj7', 'A4')."""
    name = _strip_octave(root)
    if ctype == "note":
        return "%s%d" % (name, int(octave))
    return name + ("" if ctype == "maj" else ctype)
