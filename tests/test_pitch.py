"""Checks on the pitch readout, against signals whose pitch is known.

Everything said about how well the instrument holds a note rests on this, so
it is tested on its own, away from the instrument.
"""

from __future__ import annotations

import numpy as np
import pytest

from trombolese.pitch import cents, dominant_frequency, estimate_pitch, track_pitch

SAMPLE_RATE = 48_000.0


def tone(frequency: float, levels=(1.0,), seconds: float = 0.5,
         sample_rate: float = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    return sum(
        level * np.sin(2.0 * np.pi * (i + 1) * frequency * t + 0.7 * i)
        for i, level in enumerate(levels)
    )


@pytest.mark.parametrize("sample_rate", [44_100.0, 48_000.0, 96_000.0])
@pytest.mark.parametrize("frequency", [36.0, 90.0, 175.3, 352.0, 703.0])
def test_reads_a_known_pitch(frequency: float, sample_rate: float) -> None:
    heard = estimate_pitch(
        tone(frequency, (1.0, 0.5, 0.3), sample_rate=sample_rate), sample_rate
    )
    assert heard.steady
    assert abs(cents(heard.frequency, frequency)) < 1.0


@pytest.mark.parametrize("second", [1.5, 2.5, 4.0])
def test_a_loud_second_harmonic_is_not_an_octave(second: float) -> None:
    """The fault this replaces: the loudest partial moves, the note does not."""
    signal = tone(172.0, (1.0, second, 0.5))
    assert dominant_frequency(signal, SAMPLE_RATE) > 330.0
    assert abs(cents(estimate_pitch(signal, SAMPLE_RATE).frequency, 172.0)) < 1.0


def test_a_real_octave_is_still_reported() -> None:
    low = estimate_pitch(tone(172.0, (1.0, 2.0)), SAMPLE_RATE)
    high = estimate_pitch(tone(344.0, (1.0, 0.5)), SAMPLE_RATE)
    assert cents(high.frequency, low.frequency) == pytest.approx(1200.0, abs=2.0)


def test_silence_is_not_a_pitch() -> None:
    heard = estimate_pitch(np.zeros(24_000), SAMPLE_RATE)
    assert heard.status == "silent"
    assert np.isnan(heard.frequency)


def test_a_note_that_dies_away_is_silent() -> None:
    signal = tone(172.0)
    signal[-4000:] = 0.0
    signal[-6000:] *= 1e-4
    assert estimate_pitch(signal, SAMPLE_RATE).status == "silent"


def test_noise_is_unclear() -> None:
    noise = np.random.default_rng(1).normal(size=24_000)
    assert estimate_pitch(noise, SAMPLE_RATE).status == "unclear"


def test_a_note_still_changing_is_not_steady() -> None:
    t = np.arange(24_000) / SAMPLE_RATE
    glide = np.sin(2.0 * np.pi * (150.0 * t + 150.0 * t**2))
    assert not estimate_pitch(glide, SAMPLE_RATE).steady


def test_too_short_a_signal_is_refused() -> None:
    with pytest.raises(ValueError, match="to read a pitch"):
        estimate_pitch(np.zeros(1000), SAMPLE_RATE)


def test_tracking_finds_a_jump() -> None:
    signal = np.concatenate([tone(172.0), tone(344.0)])
    track = track_pitch(signal, SAMPLE_RATE)
    assert abs(cents(track[0].frequency, 172.0)) < 1.0
    assert abs(cents(track[-1].frequency, 344.0)) < 1.0
