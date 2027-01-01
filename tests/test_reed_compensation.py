"""Checks on the correction that stops the reed morph dragging the pitch."""

from __future__ import annotations

import numpy as np
import pytest

from trombolese import Trombolese, pitch_neutral
from trombolese.pitch import cents, dominant_frequency, track_pitch
from trombolese.reed import ReedParameters
from trombolese.synth import (
    Controls,
    ReedCompensation,
    Voice,
    compensate_reed_morph,
    sounding_pitch,
)

SAMPLE_RATE = 48_000.0
PRESSURE = 4200.0
EMBOUCHURE = 176.0


def held(alpha: float, beta: float) -> Controls:
    return Controls(pressure=PRESSURE, lip_frequency=EMBOUCHURE,
                    alpha=alpha, beta=beta)


@pytest.fixture(scope="module")
def instrument() -> Trombolese:
    return pitch_neutral(Trombolese(), regime=3, n_alpha=3)


@pytest.fixture(scope="module")
def compensation(instrument: Trombolese) -> ReedCompensation:
    return compensate_reed_morph(
        instrument, embouchure=EMBOUCHURE, alphas=(0.0, 0.5, 1.0), n_beta=5,
        pressure=PRESSURE,
    )


class TestLookup:
    TABLE = ReedCompensation(
        alphas=np.array([0.0, 1.0]), betas=np.array([0.0, 1.0]),
        slide_offsets=np.array([[0.0, -0.2], [-0.1, -0.5]]),
        target_frequency=200.0,
    )

    @pytest.mark.parametrize("alpha, beta, expected", [
        (0.0, 0.0, 0.0), (0.0, 1.0, -0.2), (1.0, 0.0, -0.1), (1.0, 1.0, -0.5),
        (0.0, 0.5, -0.1), (0.5, 0.0, -0.05), (0.5, 0.5, -0.2),
        (-1.0, 2.0, -0.2),  # held at the edges, never extrapolated
    ])
    def test_the_trim_is_bilinear(self, alpha, beta, expected) -> None:
        assert self.TABLE.slide_at(alpha, beta) == pytest.approx(expected)

    def test_the_embouchure_is_left_alone(self, instrument: Trombolese) -> None:
        """Rescaling it is what used to drop notes by an octave."""
        voice = Voice(instrument, reed_compensation=self.TABLE)
        voice.render(64, held(0.5, 1.0))
        assert voice._reed.lip.frequency == pytest.approx(EMBOUCHURE)


class TestUncompensated:
    def test_the_morph_drags_the_pitch_flat(self, instrument: Trombolese) -> None:
        voice = Voice(instrument)
        lips, reed = (sounding_pitch(voice, held(0.5, beta)) for beta in (0.0, 1.0))
        assert lips.steady and reed.steady
        assert -300.0 < cents(reed.frequency, lips.frequency) < -120.0

    def test_the_octave_jump_was_in_the_readout(self, instrument: Trombolese) -> None:
        """At (0.75, 1.0) the second harmonic leads, but the note goes down.

        The loudest partial rises by nearly an octave between these two notes.
        That reading is what the old compensation was designed to correct.
        """
        voice = Voice(instrument)
        before = sounding_pitch(voice, held(0.75, 0.875))
        after = sounding_pitch(voice, held(0.75, 1.0))
        assert -150.0 < cents(after.frequency, before.frequency) < 0.0

        voice.reset()
        signal = voice.render(int(0.8 * SAMPLE_RATE), held(0.75, 1.0))[-8192:]
        assert dominant_frequency(signal, SAMPLE_RATE) > 1.9 * after.frequency


class TestCalibration:
    def test_every_grid_point_was_tuned(self, compensation: ReedCompensation) -> None:
        assert np.all(np.isfinite(compensation.residual_cents))
        assert np.max(np.abs(compensation.residual_cents)) < 10.0
        assert np.min(compensation.clarity) > 0.9

    def test_the_trim_shortens_the_reed_end(
        self, compensation: ReedCompensation
    ) -> None:
        """An inward-striking valve sounds flat; only shortening fixes that."""
        assert np.all(compensation.slide_offsets[:, -1] < -0.1)

    def test_it_records_how_it_was_measured(
        self, compensation: ReedCompensation
    ) -> None:
        assert compensation.pressure == PRESSURE
        assert compensation.embouchure == EMBOUCHURE
        assert compensation.sample_rate == SAMPLE_RATE

    @pytest.mark.parametrize("alpha", [0.0, 0.25, 0.5, 0.75, 1.0])
    def test_it_holds_the_pitch_everywhere(
        self, instrument: Trombolese, compensation: ReedCompensation, alpha: float
    ) -> None:
        """On the grid and between it, every note speaks and none is far out.

        No point is excused: a silent or unsteady note fails here, where the
        test this replaces allowed a third of them to go missing.
        """
        voice = Voice(instrument, reed_compensation=compensation)
        for beta in (0.0, 0.125, 0.375, 0.625, 0.875, 1.0):
            heard = sounding_pitch(voice, held(alpha, beta))
            assert heard.steady, f"{heard.status} at beta={beta}"
            error = cents(heard.frequency, compensation.target_frequency)
            assert abs(error) < 60.0, f"{error:+.0f} cents at beta={beta}"


class TestSustainedSweep:
    """One held note with the reed moving under it, which is how it is played."""

    @pytest.mark.parametrize("alpha, rising", [
        pytest.param(0.0, True, marks=pytest.mark.xfail(
            reason="the note wobbles for about half a second near beta = 0.1 "
                   "at the cylindrical end; see README, Still not solved",
            strict=False,
        )),
        (0.0, False), (0.5, True), (0.5, False), (1.0, True), (1.0, False),
    ])
    def test_the_note_neither_jumps_nor_drops_out(
        self, instrument: Trombolese, compensation: ReedCompensation,
        alpha: float, rising: bool,
    ) -> None:
        def automation(position: float) -> Controls:
            travel = float(np.clip((position - 0.2) / 0.75, 0.0, 1.0))
            return held(alpha, travel if rising else 1.0 - travel)

        voice = Voice(instrument, reed_compensation=compensation)
        output = voice.render(int(3.0 * SAMPLE_RATE), automation=automation)
        track = track_pitch(output, SAMPLE_RATE, start=0.45)

        assert all(reading.steady for reading in track)
        errors = np.array([
            cents(reading.frequency, compensation.target_frequency)
            for reading in track
        ])
        assert np.max(np.abs(errors)) < 80.0
        assert np.max(np.abs(np.diff(errors))) < 50.0


class TestTheFrequencyRatioKeepsTheMorphSmooth:
    """The ratio decides how far the valve wanders while the morph happens.

    A large one walks the valve's resonance straight across the bore's regime
    boundaries, and the note really does jump partway through the sweep.
    """

    @staticmethod
    def sweep(instrument: Trombolese, ratio: float) -> list:
        voice = Voice(
            instrument, reed_parameters=ReedParameters(reed_frequency_ratio=ratio)
        )
        return [
            sounding_pitch(voice, held(0.0, float(beta)))
            for beta in np.linspace(0.0, 1.0, 9)
        ]

    @staticmethod
    def largest_jump(notes: list) -> float:
        return max(
            abs(cents(b.frequency, a.frequency)) for a, b in zip(notes, notes[1:])
        )

    def test_the_default_ratio_keeps_the_sweep_continuous(
        self, instrument: Trombolese
    ) -> None:
        notes = self.sweep(instrument, ReedParameters().reed_frequency_ratio)
        assert all(note.steady for note in notes)
        assert self.largest_jump(notes) < 60.0

    def test_a_large_ratio_walks_the_valve_across_regimes(
        self, instrument: Trombolese
    ) -> None:
        """Guards the choice: 2.0 was an earlier default."""
        assert self.largest_jump(self.sweep(instrument, 2.0)) > 400.0
