"""Reading the pitch of a rendered note.

The loudest partial is not the pitch. Morphing this instrument deliberately
moves energy between harmonics, and the second harmonic regularly becomes the
strongest while the fundamental carries on beneath it. A loudest-bin readout
then reports an octave jump that nobody would hear -- and, worse, calls a note
that really has dropped an octave "in tune". Both happened here, and the reed
compensation was designed around the results.

So pitch is read as what it is, the period of the waveform, using the
normalised autocorrelation (McLeod and Wyvill's NSDF, a close relative of YIN)
with the peak refined between samples. Several overlapping windows have to
agree before a reading counts as steady, and silence, a waveform with no clear
period, and a pitch still on the move are each reported as such rather than as
a number.

Known limit: a *weak* subharmonic is a matter of judgement. When the partials
belonging only to the longer period are within roughly 14 dB of the rest, the
longer period is reported, though a listener may hear the upper note with
roughness in it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PitchEstimate", "cents", "dominant_frequency", "estimate_pitch",
           "track_pitch"]

#: The shortest period scoring this fraction of the best one is the pitch.
#: Every multiple of a period scores as well as the period itself, so the
#: first good one has to be taken, not the best.
PEAK_FRACTION = 0.93


def cents(frequency: float, reference: float) -> float:
    """Interval from ``reference`` up to ``frequency``."""
    return float(1200.0 * np.log2(frequency / reference))


@dataclass(frozen=True)
class PitchEstimate:
    """A pitch reading, and how far to trust it.

    ``status`` is ``"steady"``, ``"silent"``, ``"unclear"`` (no definite
    period) or ``"moving"`` (the windows disagree). ``frequency`` is NaN when
    silent; otherwise it is the median reading, for diagnosis, and only a
    steady one should be treated as the note's pitch.
    """

    frequency: float
    clarity: float
    level: float
    status: str

    @property
    def steady(self) -> bool:
        return self.status == "steady"


def _period(frame: np.ndarray, sample_rate: float, fmin: float,
            fmax: float) -> tuple[float, float]:
    """Frequency and clarity of one window; NaN and 0 if it has no period."""
    x = frame - np.mean(frame)
    n = len(x)
    lags = min(int(sample_rate / fmin) + 2, n - 1)
    spectrum = np.fft.rfft(x, 2 * n)
    correlation = np.fft.irfft(np.abs(spectrum) ** 2)[:lags]
    energy = np.concatenate([[0.0], np.cumsum(x**2)])
    lag = np.arange(lags)
    norm = energy[n - lag] + energy[n] - energy[lag]
    score = 2.0 * correlation / np.maximum(norm, 1e-300)

    # Skip the peak at zero lag, which every signal has.
    negative = np.flatnonzero(score < 0.0)
    if not len(negative):
        return float("nan"), 0.0
    start = max(int(negative[0]), int(sample_rate / fmax), 1)
    middle = score[1:-1]
    peaks = 1 + np.flatnonzero(
        (middle >= score[:-2]) & (middle > score[2:]) & (middle > 0.0)
    )
    peaks = peaks[peaks >= start]
    if not len(peaks):
        return float("nan"), 0.0

    best = np.max(score[peaks])
    peak = int(peaks[score[peaks] >= PEAK_FRACTION * best][0])
    left, top, right = score[peak - 1 : peak + 2]
    offset = 0.5 * (left - right) / (left - 2.0 * top + right)
    return float(sample_rate / (peak + offset)), float(top)


def estimate_pitch(
    signal: np.ndarray,
    sample_rate: float,
    *,
    fmin: float = 28.0,
    fmax: float = 1400.0,
    window_seconds: float = 0.12,
    hop_seconds: float = 0.04,
    n_windows: int = 3,
    silence: float = 1e-3,
    min_clarity: float = 0.8,
    agreement_cents: float = 25.0,
) -> PitchEstimate:
    """Fundamental frequency at the end of ``signal``."""
    window = int(window_seconds * sample_rate)
    hop = int(hop_seconds * sample_rate)
    needed = window + (n_windows - 1) * hop
    if len(signal) < needed:
        raise ValueError(
            f"need {needed / sample_rate:.2f} s of signal to read a pitch, "
            f"got {len(signal) / sample_rate:.2f} s"
        )
    tail = np.asarray(signal, dtype=float)[len(signal) - needed :]
    frames = [tail[i * hop : i * hop + window] for i in range(n_windows)]

    level = min(float(np.sqrt(np.mean(frame**2))) for frame in frames)
    if level < silence:
        return PitchEstimate(float("nan"), 0.0, level, "silent")

    readings = [_period(frame, sample_rate, fmin, fmax) for frame in frames]
    frequencies = np.array([frequency for frequency, _ in readings])
    clarity = min(c for _, c in readings)
    if not np.all(np.isfinite(frequencies)):
        return PitchEstimate(float("nan"), 0.0, level, "unclear")

    if clarity < min_clarity:
        status = "unclear"
    elif cents(frequencies.max(), frequencies.min()) > agreement_cents:
        status = "moving"
    else:
        status = "steady"
    return PitchEstimate(float(np.median(frequencies)), clarity, level, status)


def track_pitch(signal: np.ndarray, sample_rate: float, start: float = 0.0,
                hop_seconds: float = 0.05, **options) -> list[PitchEstimate]:
    """Single-window readings through ``signal``, for following a sweep."""
    window = int(options.get("window_seconds", 0.12) * sample_rate)
    hop = int(hop_seconds * sample_rate)
    return [
        estimate_pitch(signal[i : i + window], sample_rate, n_windows=1, **options)
        for i in range(int(start * sample_rate), len(signal) - window + 1, hop)
    ]


def dominant_frequency(signal: np.ndarray, sample_rate: float) -> float:
    """Frequency of the loudest partial. **Describes timbre, not pitch.**"""
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    return float(np.fft.rfftfreq(len(signal), 1.0 / sample_rate)[np.argmax(spectrum)])
