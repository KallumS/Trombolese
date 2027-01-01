"""A playable Trombolese voice: reed, bore and the controls between them.

Ties :mod:`trombolese.reed` to :mod:`trombolese.waveguide` and exposes the
instrument as something you can actually play. Controls are read at block rate
and the model runs at audio rate.

The control set
---------------
Five continuous dimensions, of which only three have any precedent:

``pressure``
    Breath, in pascals. As on any wind instrument, it sets loudness, brightness
    and -- past a threshold -- whether the note speaks at all.
``lip_frequency``
    What the player's embouchure is tuned to. At the brass end of the reed
    morph this selects which regime of the bore speaks, exactly as lipping into
    a partial does on a trombone.
``slide``
    Extra tubing, in metres. Continuous pitch, as a trombone slide.
``alpha``
    The bore morph, cylinder to cone. **No precedent.**
``beta``
    The reed morph, lips to double reed. **No precedent.**
``vent``
    The register vent, shut to open. A woodwind's octave key, except that this
    one travels along the bore as the morph changes where the pressure node is.

``alpha`` and ``beta`` are independent, so a double reed can be put on a
cylindrical bore or brass lips on a conical one -- pairings no instrument
family has ever had to make a decision about.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .bore import Trombolese
from .pitch import PitchEstimate, cents, estimate_pitch
from .reed import Reed, ReedParameters
from .waveguide import SectionedBore, Waveguide, section_bore

__all__ = ["Controls", "Voice", "ReedCompensation", "compensate_reed_morph",
           "sounding_pitch"]


@dataclass
class Controls:
    """The instrument's five continuous inputs, plus the blowing pressure."""

    pressure: float = 0.0
    lip_frequency: float = 60.0
    slide: float = 0.0
    alpha: float = 0.0
    beta: float = 0.0
    vent: float = 0.0


@dataclass(frozen=True)
class ReedCompensation:
    """Length trim that stops the reed morph dragging the pitch.

    An outward-striking valve sounds a bore resonance sharp and an
    inward-striking one sounds it flat, so sweeping ``beta`` from lips to
    double reed walks the note down, by up to about 275 cents. Only a change
    of length moves a note within its regime, so the correction is a slide
    trim, mostly negative: the reed end has to be shortened to meet the pitch
    the lips were sounding.

    **The embouchure is deliberately left alone.** An earlier version also
    rescaled it, to cure octave jumps that turned out to be a fault in the
    pitch readout: the second harmonic had become the loudest partial. At some
    settings that rescaling selected a regime an octave down, and so created
    the very fault it was there to remove.

    The trim is tabulated over ``alpha`` as well as ``beta``, because the
    reed's pull depends on the bore it drives, and is read bilinearly: within
    a regime, pitch goes smoothly with length.

    It is measured at one breath pressure and one embouchure, recorded here.
    Away from those it still removes most of the drift but not all of it.

    Built by :func:`compensate_reed_morph`.
    """

    alphas: np.ndarray
    betas: np.ndarray
    slide_offsets: np.ndarray
    target_frequency: float

    #: How far each grid point was from the target after trimming; NaN where
    #: no steady note was found.
    residual_cents: np.ndarray | None = None
    #: Periodicity of the note at each grid point, 0 to 1.
    clarity: np.ndarray | None = None
    pressure: float = float("nan")
    embouchure: float = float("nan")
    sample_rate: float = float("nan")

    def slide_at(self, alpha: float, beta: float) -> float:
        """Length trim in metres, interpolated between grid points."""
        along_beta = [np.interp(beta, self.betas, row) for row in self.slide_offsets]
        return float(np.interp(alpha, self.alphas, along_beta))


@dataclass
class Voice:
    """One sounding Trombolese.

    Parameters
    ----------
    instrument:
        The geometry. Pass a waveguide-tuned, pitch-compensated instrument if
        the morph is meant to hold its pitch.
    block_size:
        How often controls are read, in samples. The geometry is re-sectioned
        once per block, so this trades control latency against the cost of
        rebuilding the coefficient vectors.
    """

    instrument: Trombolese
    sample_rate: float = 48_000.0
    block_size: int = 64
    reed_parameters: ReedParameters = field(default_factory=ReedParameters)
    dispersion_reference_hz: float = 150.0

    #: Trims the length so that morphing the reed does not move the pitch. Build one with :func:`compensate_reed_morph`.
    reed_compensation: ReedCompensation | None = None

    def __post_init__(self) -> None:
        self._bore = self._section(0.0, 0.0)
        self._guide = Waveguide(self._bore)
        self._reed = Reed(self.sample_rate, self.reed_parameters,
                          self.instrument.air)
        self._dc_state = 0.0
        self._previous_radiated = 0.0
        self._geometry_key: tuple[float, float, float] | None = None

    def _section(self, alpha: float, slide: float,
                 vent: float = 0.0) -> SectionedBore:
        return section_bore(
            self.instrument, alpha, slide, self.sample_rate,
            dispersion_reference_hz=self.dispersion_reference_hz,
            vent_opening=vent,
        )

    def _apply_geometry(self, alpha: float, slide: float, vent: float) -> None:
        """Re-section the bore, but only when the controls have actually moved."""
        key = (round(alpha, 4), round(slide, 5), round(vent, 3))
        if key == self._geometry_key:
            return
        # Nothing is recorded until the new bore exists. Saving the key first
        # meant an impossible geometry was refused once and then, its key now
        # matching, silently accepted with the old bore still in place.
        bore = self._section(alpha, slide, vent)
        self._guide.adopt(bore)
        self._bore = bore
        self._geometry_key = key

    def render(
        self,
        n_samples: int,
        controls: Controls | None = None,
        automation=None,
    ) -> np.ndarray:
        """Render ``n_samples`` of audio.

        ``automation`` is an optional callable taking a normalised position in
        ``[0, 1]`` and returning a :class:`Controls`, which is how the sweeping
        gestures are driven.
        """
        controls = controls or Controls()
        output = np.empty(n_samples)
        impedance = self._bore.characteristic_impedance(0)

        for start in range(0, n_samples, self.block_size):
            stop = min(start + self.block_size, n_samples)

            if automation is not None:
                controls = automation(start / max(n_samples - 1, 1))

            slide = controls.slide
            if self.reed_compensation is not None:
                slide += self.reed_compensation.slide_at(
                    controls.alpha, controls.beta
                )

            self._apply_geometry(controls.alpha, slide, controls.vent)
            impedance = self._bore.characteristic_impedance(0)
            self._reed.set_morph(controls.beta, controls.lip_frequency)

            for n in range(start, stop):
                injected = self._reed.step(
                    controls.pressure, self._guide.mouthpiece_return, impedance
                )
                radiated = self._guide.step(injected)

                # Radiation from the mouth goes as the time derivative of the
                # wave, which is most of why a bell sounds bright; the leaky
                # integrator that follows removes the DC the reed injects.
                differentiated = radiated - self._previous_radiated
                self._previous_radiated = radiated
                self._dc_state = 0.995 * self._dc_state + differentiated
                output[n] = self._dc_state

        return output

    def reset(self) -> None:
        self._guide.reset()
        self._reed.reset()
        self._dc_state = 0.0
        self._previous_radiated = 0.0


def sounding_pitch(voice: Voice, controls: Controls,
                   seconds: float = 0.6) -> PitchEstimate:
    """Play a held note from silence and read the pitch it settles on."""
    voice.reset()
    return estimate_pitch(
        voice.render(int(seconds * voice.sample_rate), controls), voice.sample_rate
    )


def compensate_reed_morph(
    instrument: Trombolese,
    embouchure: float = 176.0,
    alphas: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    pressure: float = 4200.0,
    n_beta: int = 9,
    seconds: float = 0.6,
    sample_rate: float = 48_000.0,
    reed_parameters: ReedParameters | None = None,
    tolerance_cents: float = 1.0,
    max_steps: int = 5,
) -> ReedCompensation:
    """Measure the length trim that holds pitch across the reed morph.

    The target is the note sounded at ``beta = 0`` on the middle bore shape.
    Each grid point starts from its neighbour's trim and is refined by playing
    it: within a regime frequency goes nearly as one over length, so a few
    steps are enough. Points that never give a steady note keep the
    neighbour's trim and are marked by a NaN residual, rather than being tuned
    to whatever an unsteady reading said.

    Calibration takes a few minutes. It is an offline step whose result is a
    small table.
    """
    voice = Voice(instrument, sample_rate=sample_rate,
                  reed_parameters=reed_parameters or ReedParameters())
    alphas = np.asarray(alphas, dtype=float)
    betas = np.linspace(0.0, 1.0, n_beta)
    offsets = np.zeros((len(alphas), n_beta))
    residuals = np.full_like(offsets, np.nan)
    clarity = np.zeros_like(offsets)

    def play(alpha: float, beta: float, slide: float = 0.0) -> PitchEstimate:
        return sounding_pitch(
            voice,
            Controls(pressure=pressure, lip_frequency=embouchure,
                     alpha=alpha, beta=beta, slide=slide),
            seconds=seconds,
        )

    reference = play(float(alphas[len(alphas) // 2]), 0.0)
    if not reference.steady:
        raise ValueError(f"no steady note at beta = 0 ({reference.status})")
    target = reference.frequency

    for row, alpha in enumerate(alphas):
        length = instrument.total_length(float(alpha))
        limit = 0.3 * instrument.bore_length_at(float(alpha))

        for column, beta in enumerate(betas):
            trim = offsets[row, column - 1] if column else 0.0
            offsets[row, column] = trim
            for _ in range(max_steps):
                heard = play(float(alpha), float(beta), trim)
                if not heard.steady:
                    break
                error = cents(heard.frequency, target)
                # NaN compares false, so the first reading is always kept.
                if not abs(error) >= abs(residuals[row, column]):
                    offsets[row, column] = trim
                    residuals[row, column] = error
                    clarity[row, column] = heard.clarity
                if abs(error) <= tolerance_cents:
                    break
                trim = float(np.clip(
                    (length + trim) * heard.frequency / target - length,
                    -limit, limit,
                ))

    return ReedCompensation(
        alphas=alphas, betas=betas, slide_offsets=offsets,
        target_frequency=target, residual_cents=residuals, clarity=clarity,
        pressure=pressure, embouchure=embouchure, sample_rate=sample_rate,
    )
