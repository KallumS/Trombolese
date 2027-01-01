# Trombolese

A physical-modelling wind instrument that crosses a trombone with an oboe, with
one twist neither parent has: the bore itself is a continuous control. A single
parameter morphs it from a cylinder to a cone while the instrument is playing,
which changes not just its timbre but *which pitches it can sound*.

## Where it stands

**It plays, offline.** The Python in `src/trombolese/` is a complete instrument:
bore, reed, breath, slide and register vent, rendered to audio files rather
than in real time. [Hear it](#hear-it) in `audio/`.

- **Stage 1**, the acoustic model, works out where the bore resonates and how
  the morph moves those resonances. It is the authority for everything after.
- **Stage 2**, the sounding instrument, is a waveguide checked against stage 1,
  driven by a reed that morphs from brass lips to a double reed.
- **The Faust port is not an instrument yet.** One part, an earlier single-valve
  reed, was compiled and matched the Python of its day; the reed has since been
  redesigned and the bore is not assembled. The file passes its input through.

How it got here, dead ends included, is in
[docs/SESSION-LOG.md](docs/SESSION-LOG.md).

## Why a bore morph is the interesting parameter

A cylindrical tube driven at a closed end resonates on **odd harmonics** and
overblows at the **twelfth**. A cone resonates on the **complete harmonic
series** and overblows at the **octave**. Those are different instrument
families, and no physical wind instrument can travel between them: the bore is
brass, and brass does not move.

Here it does, continuously, as a playable parameter.

![Migration of the playing regimes](out/regimes-light.png)

At `alpha = 0` the resonances sit at 1, 3, 5, 7 times the fundamental — the
odd-harmonic signature of a closed cylinder. At `alpha = 1` they have migrated
to 1, 2, 3, 4. Every position in between is playable, and the transition is
smooth and monotonic rather than a jump between two states.

The overblow interval — what you get when you tighten your lip rather than move
the slide — travels from a twelfth to an octave:

![Overblow interval across the morph](out/overblow-light.png)

## Results

At 20 °C, with the slide closed and pitch compensation on:

| alpha | throat | truncation | bore length | f₁ (Hz) | f₂/f₁ | regime ratios |
|------:|-------:|-----------:|------------:|--------:|------:|---------------|
| 0.00 | 6.95 mm | — | 2.15 m | 35.85 | 3.044 | 1, 3.04, 5.08, 7.05 |
| 0.25 | 5.71 mm | 0.637 | 2.60 m | 35.85 | 2.599 | 1, 2.60, 4.27, 5.93 |
| 0.50 | 4.47 mm | 0.408 | 3.05 m | 35.85 | 2.310 | 1, 2.31, 3.72, 5.14 |
| 0.75 | 3.24 mm | 0.249 | 3.49 m | 35.85 | 2.132 | 1, 2.13, 3.34, 4.57 |
| 1.00 | 2.00 mm | 0.133 | 3.90 m | 35.85 | 2.045 | 1, 2.05, 3.12, 4.21 |

## Pitch neutrality, and the gesture it buys

Left alone, the morph is not pitch-neutral: a cone sounds its fundamental near
`c / 2L` where a cylinder of the same length sounds `c / 4L`, so turning the
bore conical lifts the pitch by most of an octave. `compensate_pitch` solves,
at each morph position, for the bore length that puts the fundamental back
where it started — holding it to **0.00 cents** across the whole sweep.

![Bore length holding the fundamental](out/compensation-light.png)

The instrument has to grow by a factor of 1.81 to manage it, from 2.80 m
overall at the cylindrical end to 4.55 m at the conical one.

Compensation leaves the cone's shape alone: its truncation ratio works out to be
just the ratio of its two end radii, with the length cancelling entirely. That
is a statement about the cone, not about the whole instrument. The bell and
mouthpiece do not grow with the bore, so the resonance ratios do shift.
Measured at `alpha = 1`:

| bore length | f₂/f₁ | f₃/f₁ | f₄/f₁ |
|---:|---:|---:|---:|
| 2.15 m | 2.023 | 3.033 | 3.869 |
| 3.90 m | 2.045 | 3.120 | 4.211 |

The series stays recognisably harmonic, and the octave overblow survives, but
length is not free of side effects.

### Only one regime can be held, so hold the one being played

Compensating for the fundamental is not enough, and the model said so the first
time the gesture was rendered: the note jumped between partials instead of
holding. The reason is structural. The morph exists precisely to change the
*ratios* between regimes — 1, 3, 5, 7 becoming 1, 2, 3, 4 — so holding all of
them still is a contradiction in terms. Pin the fundamental and the second
regime still slides from 3.04 times it down to 2.05, nearly seven semitones, and a
player sustaining a note up there hears it lurch.

So `compensate_pitch` takes a `regime` argument, and it should be the regime
actually being played. Holding the third gives an instrument that stays put in
a normal register:

| alpha | bore length | f₁ | f₂ | **f₃** |
|------:|------------:|----:|----:|-------:|
| 0.00 | 2.150 m | 35.85 | 109.14 | **182.07** |
| 0.50 | 2.173 m | 49.73 | 113.94 | **182.07** |
| 1.00 | 2.312 m | 59.64 | 120.89 | **182.07** |

That also costs far less instrument: 7.5% of extra length rather than 81%.

What it buys is the defining gesture. With the played regime pinned, `alpha`
becomes a purely timbral control and the bore can be swept *while a note
sustains* — the pitch staying put while the spectrum around it transforms from
a cylinder's odd harmonics into a cone's full series. Rendered, it holds within
about 35 cents across the sweep once the note has settled, and about 100
counting its first half second. Nothing made of brass can do that.

## Two things the geometry got wrong on the first pass

Both were found by sweeping the model and noticing the resonances did not move
the way the textbook says they should. They are design constraints on the
instrument, not incidental bugs, and they are the main reason this stage exists
at all — both would have been far more expensive to discover in DSP.

**1. The throat cannot carry a long cylindrical section.** The first version
kept a trombone's 0.55 m cylindrical slide, at the throat radius, ahead of the
taper. A truncated cone only behaves like a complete one if whatever replaces
its missing apex has roughly the volume of that apex; 0.55 m of narrow tube has
several times too much, and acts as a transmission line rather than a
compliance besides. The result was an instrument whose upper resonances ignored
the morph completely — only the fundamental moved. The slide is now part of the
taper itself.

**2. A cone cannot reach the bell at a trombone's bore radius.** Opening from
2 mm to 6.95 mm over 2.15 m truncates the cone at 29% of its apex distance, far
too stubby for a harmonic series: the regimes come out at 1, 2.21, 3.51 instead
of 1, 2, 3. Reaching 15 mm instead puts the truncation at 13% and the regimes
at 1, 2.05, 3.14. **The conical limit of this instrument is therefore
necessarily wider-bored than its cylindrical limit** — nearer a euphonium than
a trombone. The bell's *mouth* stays fixed at 108 mm so the radiating aperture,
and hence the radiation impedance, is constant across the morph; only the
bell's entry follows the bore.

![Bore profile across the morph](out/bore-profiles-light.png)

## Running it

```bash
pip install -e ".[dev]"
python scripts/explore_morph.py          # table + figures into out/
python scripts/render_audio.py           # audio demos into audio/
python scripts/explore_morph.py --uncompensated   # let the morph move the pitch
python scripts/explore_morph.py --slide 0.3 --no-figures
pytest
```

As a library:

```python
import numpy as np
from trombolese import Trombolese, find_resonances, pitch_neutral, scan_morph

instrument = pitch_neutral(Trombolese())   # omit for raw geometry
freqs = np.linspace(20.0, 900.0, 20_000)

regimes = find_resonances(instrument.response(freqs, alpha=0.5), fmax=900.0)
print(regimes.freqs, regimes.overblow_ratio)

scan = scan_morph(instrument, freqs)      # the whole sweep at once
```

Every geometric parameter is a field on `Trombolese`, so alternative
instruments are a constructor call:

```python
Trombolese(bore_length=1.2, cone_bell_entry_radius=0.022, bell_radius=0.06)
```

## How it works

The bore is a chain of cylindrical and conical frusta. Each gets a 2×2 transfer
matrix relating pressure and volume flow at its input to those at its output;
chaining is a matrix product, and the input impedance follows from the
radiation impedance at the mouth. Everything is vectorised over frequency.

Peaks of `|Z_in|` are the playing regimes: both a lip reed and a double reed
are pressure-controlled valves behaving close to a flow source, so they
cooperate with *maxima* of input impedance.

Two implementation notes worth keeping:

- The conical matrix is **built from the spherical-wave solutions rather than
  transcribed**. Collecting the two independent solutions into a basis matrix
  `V(x)` gives the segment matrix as `V(x1) V(x2)⁻¹` directly, which is harder
  to get wrong than a memorised closed form, handles contracting cones with no
  special case, and is checked against the cylindrical limit in the tests.
  Referencing the exponentials to the segment's own start, rather than to the
  apex, is what stops a gently tapered segment — whose apex may be kilometres
  away — from overflowing.
- Resonance peaks are refined by **parabolic interpolation**, which matters more
  than grid density: a 10,000-point grid then agrees with an 80,000-point one to
  0.002 cents, at an eighth of the cost.

## What this model does not include

This is about stage 1. These bound how far its numbers should be trusted. None
of them move the resonance frequencies much, but several matter a great deal
for the sound.

- **No excitation.** Stage 1 is the resonator alone — it says where the
  instrument *wants* to oscillate, not what comes out. Stage 2 adds the reed.
- **Plane and spherical waves only.** No higher-order transverse modes. Safe
  below roughly 14 kHz for the bore, but it degrades inside the bell flare.
- **A crude mouthpiece.** Two cylinders — a cup and a throat — collapsing toward
  a reed staple as the bore turns conical. A real mouthpiece is what pulls a
  brass instrument's stretched modes into an almost-harmonic series, so leaving
  it out would misrepresent the trombone limit; two cylinders get the broad
  effect and not the detail.
- **An approximate radiation impedance.** Exact in the low- and high-frequency
  limits, an engineering fit between them. A waveguide implementation will want
  a proper reflection-function fit.
- **No nonlinear propagation.** At trombone dynamics, nonlinear steepening is a
  large part of the brassy timbre. It barely moves the resonance frequencies,
  so it is deferred — but it is not optional if you want this to *sound* like a
  trombone at forte.
- **No tone holes and no wall vibration.**

# Stage 2 — the sounding instrument

The resonator is a **Kelly–Lochbaum scattering ladder**: the bore sliced into
cylindrical sections one sample of propagation long, with pressure waves
travelling both ways and scattering wherever the cross-section changes.

Most waveguide brass models use one delay-line pair and a lumped reflection
filter standing in for the whole bell. That is much cheaper, and right when the
bore is fixed — but it hides the bore shape inside a filter fit, which is
exactly the thing that has to vary here. A ladder keeps the geometry explicit:
the shape *is* the coefficient vector, so morphing is a control-rate
recomputation and nothing else.

## Getting the waveguide to agree with stage 1

The ladder started out **25–60 cents sharp** at every regime. Three hypotheses
died before the right one:

- *Spatial discretisation?* No — the error did not shrink from 48 kHz to
  384 kHz.
- *The mouthpiece's tiny features?* No — removing it changed nothing.
- *The bell's stepped-cylinder approximation?* No — removing the bell left the
  error intact.

It was the **boundary-layer phase-velocity correction**. Stage 1's complex
wavenumber has `Re(k) = ω/c + α`, so waves travel a few percent *slower* than
`c` and every resonance sits correspondingly flat. A plain ladder propagates at
exactly `c`. Predicted error at f₁: 65.6 cents. Measured: 68.3.

The correction has to be **distributed, not lumped** — a second thing the model
had to be asked twice. Folding it into the termination did nothing for the low
regimes, because at low frequency the bell reflects the wave long before it
reaches the mouth, so a delay at the mouth is never traversed. Moved into every
section, as a one-pole carrying that section's share of the delay, the f₁ error
fell from +61 cents to −3.

The radiation **end correction** matters for the same reason and in the same
direction: `0.6133 a` is 66 mm on this bell, 2.4% of the instrument.

With both in place the ladder reproduces the design:

| alpha | f₂/f₁ (stage 1) | f₂/f₁ (waveguide) | f₃/f₁ (stage 1) | f₃/f₁ (waveguide) |
|------:|----------------:|------------------:|----------------:|------------------:|
| 0.00 | 3.044 | 2.995 | 5.078 | 4.972 |
| 0.50 | 2.310 | 2.295 | 3.716 | 3.678 |
| 1.00 | 2.045 | 2.044 | 3.120 | 3.119 |

Absolute frequencies still differ by up to about 30 cents, because a one-pole's
group delay is flat where the true excess delay falls as `1/√f`. Since the
waveguide *is* the instrument, the instrument is what gets tuned:
`tune_to_waveguide` re-solves the compensation against the ladder's own
resonances, holding the played regime to within a couple of cents.

## The excitation

Brass lips are **outward-striking** — pressure blows them open. A double reed is
**inward-striking** — the same pressure blows it shut. Nearly everything that
separates how the two families speak follows from that one sign. The reed morph
is a **crossfade between two valves**, one of each kind, each keeping its full
response to pressure; `beta` runs 0 → 1 and sets their share of the opening.
(Sweeping one valve's sign from +1 to −1 was tried first, and goes dead in the
middle.)

`beta` is independent of `alpha`, so a double reed can go on a cylinder or
brass lips on a cone — pairings no instrument family has ever had to decide
about.

Flow and pressure define each other through the bore's impedance, so the pair
is solved **exactly, as a quadratic**, rather than iterated or guessed from the
previous sample; that is what keeps it stable when blown hard.

Two findings from getting it to play at all, both now in the code as warnings:

- **Below about Q = 7 the valve does not oscillate**, it only rings down from
  the attack. The first version was silent-but-plausible for this reason.
- **The closing pressure must stay well above the blowing pressure.** When it
  does not, the valve slams into its end stops every cycle and degenerates into
  a relaxation oscillator the bore alone controls — at which point the
  embouchure stops selecting regimes and the instrument is unplayable. This was
  the difference between lip = 108 Hz producing 255 Hz and producing 115 Hz.

What comes out behaves like a wind instrument: it self-sustains, it gets louder
*and brighter* with breath (spectral centroid 116 → 392 Hz across the dynamic
range), the embouchure lips it up through the partials, silence sits between
the partials where no regime is available, and running the slide out under a
held embouchure eventually **loses the note**, because the partial has walked
away from the lips. Let the lips follow the slide and it holds.

## Hear it

`python scripts/render_audio.py` writes five files to `audio/`, and a sixth
with `--tune-reed`:

| file | what it demonstrates |
|------|----------------------|
| `bore-glissando.wav` | **the gesture** — one held note, bore morphing underneath it at constant pitch |
| `brass-regimes.wav` | lipping up through the partials at the cylindrical end |
| `crescendo.wav` | the spectrum opening up with breath |
| `reed-morph.wav` | lips toward double reed at a fixed bore |
| `slide.wav` | ordinary continuous pitch, the lips following the slide |
| `reed-morph-tuned.wav` | the same reed sweep with its pitch compensated (`--tune-reed`) |

# Playing an instrument that does not exist

Two of the five controls have no precedent, and no existing technique or
notation covers them. That is a design problem in its own right, not something
a MIDI mapping settles.

| control | precedent | what it does |
|---------|-----------|--------------|
| breath | universal | loudness, brightness, whether it speaks |
| embouchure | brass | selects which regime sounds |
| slide | trombone | continuous pitch |
| **`alpha`** | **none** | cylinder ↔ cone: *which partials exist* |
| **`beta`** | **none** | lips ↔ double reed: how the note starts and holds |

## What makes these genuinely new

`alpha` is not a filter sweep. A filter changes the balance of partials that
are already there; `alpha` changes **which partials the instrument is capable
of sounding**. Sweeping it under a held note moves the odd-harmonic series of a
cylinder into the complete series of a cone, so partials that did not exist
fade in and the note's identity changes while its pitch does not. The nearest
familiar thing is a vowel morph on a voice — and even that is a filter.

It also has a consequence with no analogue at all: because `alpha` moves the
regimes relative to one another, a player holding a fixed embouchure while
sweeping it will at some point find the regime beneath them has walked away,
and the note should **jump to a neighbouring partial**: an overblow triggered by
geometry rather than by embouchure — a *bore break*. That is a prediction from
the resonances. It has not been confirmed since the pitch readout was corrected
(below); with the played regime held, the note does not break at all.

## Proposed control surface

**MPE keyboard**, one voice per note:

- pitch bend (X) → slide, ±24 semitones
- slide/timbre (Y) → **`alpha`**
- pressure (Z) → breath
- channel CC 74 → **`beta`**
- embouchure tracks the note number by default, offset by a pedal

**Wind controller**, which suits it better:

- breath → breath
- bite → embouchure, so partials are lipped as on a real brass instrument
- thumb ribbon → **`alpha`**
- key/valve → slide positions, quantised

The honest recommendation is a **ribbon or a pedal for `alpha`**, not a knob.
The gesture is a sweep with musical shape and needs a continuous, bimanual,
absolute-position control. A knob is for setting a value; `alpha` is played.

## The conical end, and what was actually wrong with it

The conical end was reported here as unruly: at `alpha = 1` the embouchure
stopped selecting regimes cleanly. Chasing it turned up something more useful
than a fix.

**It was not the cone.** It was the pitch compensation. An instrument tuned to
hold its *pedal* note has to be 4.55 m long, and that length packs its regimes
in: 35.6 Hz apart, against 54.6 Hz for the 2.96 m instrument that holds the
third regime instead. The excitation has far less to discriminate between.
Compensating for the regime actually played, which the audio script already
did, gives it more room.

| compensation | length at `alpha = 1` | regime spacing |
|---|---|---|
| regime 1 (the pedal) | 4.55 m | 35.6 Hz |
| regime 3 (a playing register) | 2.96 m | 54.6 Hz |

This section used to add that embouchure control was "erratic" in the first
case and "monotone" in the second. Re-read with a proper pitch estimate, both
climb steadily as the embouchure rises from 70 to 190 Hz with the double reed.
The spacing is real; that contrast was not.

## Tuning the reed morph out

Sweeping `beta` from lips to double reed walks the note flat, by up to 275
cents: an outward-striking valve sounds a bore resonance sharp and an
inward-striking one sounds it flat. Only a change of length moves a note within
its regime, so the correction is a **slide trim**, measured by playing the
instrument and tabulated over both `alpha` and `beta`.

| held notes across the whole bore and reed plane | silent | median | worst |
|---|---:|---:|---:|
| uncorrected | 0 of 289 | 49 cents | 275 cents |
| **corrected** | 0 of 289 | 1 cent | **42 cents** |

(48 kHz, 4200 Pa, calibrated embouchure. 44.1 and 96 kHz give the same picture.
`python scripts/check_reed_morph.py` repeats the survey on a coarser grid and
can write every reading to a CSV.)

### The octave jumps that were not there

For a long time this section was about octave jumps, and concluded that the last
of them needed pitch tracking inside the synthesis loop. They were a measuring
error. Pitch was read as the loudest partial, and this instrument exists to move
energy between partials: at some settings the second harmonic becomes the
loudest while the note carries on beneath it. At `alpha = 0.75, beta = 1` the
readout said 346 Hz; the note is 172 Hz. Of the 289 uncorrected notes above,
**none** jumps an octave.

The old correction made it worse. It rescaled the embouchure to cure those
jumps, and near the conical double-reed corner it chose one less than half as
tight. That sounds a note an octave *down*, whose loud second harmonic the
readout then reported as perfectly in tune. Leaving the embouchure alone fixed
it. Replacing only the readout and recalibrating the old scheme did not.

Pitch is now read from the period of the waveform
([pitch.py](src/trombolese/pitch.py)), several windows have to agree, and a
silent or unclear note is reported as such instead of being given a number.

### The valve's frequency ratio

`reed_frequency_ratio` sets how far the double reed sits above the embouchure.
It was chosen with the old readout, so it has been measured again. The choice
stands: a large ratio walks the valve across the bore's regime boundaries and
the note really does jump. Worst step between neighbouring eighths of `beta`:

| ratio | 1.0 | 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|
| `alpha <= 0.5` | silent dead zone | **66 cents** | 489 cents or more | 937 cents or more |

An oboe reed really does resonate an order of magnitude above the notes it
plays, so 1.25 looks physically timid. But this bore is three metres of cone,
its double reed would be contrabassoon-sized, and the striking sign that
actually distinguishes the two valves survives at any ratio.

### Where the correction stops working

It is measured at one breath pressure and one embouchure.

- **Breath.** At 3600 Pa it holds within about 50 cents. By 3000 Pa a few notes
  fail to speak or drop. From 5000 Pa upward some notes near `beta = 1` split
  into a much lower one. They do that without the correction too, so this is the
  instrument blown hard, not the table.
- **Embouchure.** Lipping up or down bends the note, as it should: 6% either way
  moves it by about 35 cents, with a few points going further.

## The register vent

A vent was built anyway, because it is a real mechanism this instrument was
missing, and it works — it is just not the answer to the question above.

A side hole shunts the bore through the inertance of the air in it,
`Z = jωρt/S`. That impedance *rises* with frequency, which is the whole trick:
low regimes see something close to a short circuit to the outside and are
spoiled, high ones see an impedance large enough to ignore. One small hole
therefore removes an instrument's lower register and leaves the upper one
standing. In the acoustic model it removes regimes 1 and 2 outright while moving
regime 3 by 10–18 cents. Played, it silences a 131 Hz note completely at
`alpha = 0.5` and leaves the one above speaking, though sharpened from 199 to
219 Hz: a good deal more than the resonance alone moves.

The interesting part is **where to put it**. A register hole works by sitting
at a pressure *node* of the regime it preserves — on a real instrument that
spot is found once and drilled. Here the bore changes shape while the
instrument plays, so the node moves, and the vent has to travel with it:

| alpha | 0.00 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| vent position, fraction along the bore | 0.16 | 0.18 | 0.20 | 0.22 | 0.26 |

A hole drilled for the cylindrical end is in the wrong place at the conical
one. `fit_register_vent` searches for the node at each morph position and
stores the schedule.

Two things had to be learned by getting them wrong, and both are now in the
code as the reasons for constraints that would otherwise look arbitrary. The
search first reported *infinite* promotion at a useless position, because a
vent that destroys the target regime as well leaves nothing underneath it to
compare against — holding the target's pitch is a constraint, not a quantity to
trade away. And a regime has several nodes, all of which promote it, so the
search jumped between them from one morph position to the next; taking the
earliest node that does essentially as well keeps the schedule smooth.

## Still not solved

- **Notation.** There is no way to write a bore glissando. A second stave line
  showing `alpha` against time, as a continuous contour, is the obvious start.
- **A wobble at the cylindrical end.** Sweeping the reed slowly upward at
  `alpha = 0`, the corrected note turns rough for about half a second near
  `beta = 0.1` and then recovers. The note can settle in two slightly different
  states there and the trim sits on the boundary. Sweeping down is clean, and so
  are the other bore shapes tried. Aiming for a slightly different pitch did not
  cure it.
- **The register vent is a mechanism without a part to play yet.** It does what
  a register key does, but the problem it was built for turned out to have a
  different cause, and opening it while lipping fights the embouchure rather
  than helping it. It wants a role in the fingering scheme — an octave key the
  player operates deliberately — rather than an automatic one.

# Where this goes next

The target remains a Faust DSP core shipped as a **CLAP** plugin, and `dsp/`
holds the port in progress.

**The Faust file is behind the Python and is not an instrument.** What was
verified is its single-valve primitive, which matched the Python sample by
sample at the time. Since then the Python reed became two crossfaded valves with
a frequency ratio of 1.25; Faust still has one valve, whose response vanishes at
`beta = 0.5`, and a ratio of 3.5. The Python in `src/trombolese/` is the
authority.

The bore has an unsolved problem too. Faust fixes structure at compile time, but
this instrument changes length while it plays. The plan in the file is a fixed
ladder of 640 sections plus an adjustable delay, and that cannot work: the
shortest bore needs 391 sections at 48 kHz, and a delay can only add length. It
needs a ladder whose active length varies within preallocated storage, in C++ if
Faust makes that too awkward.

## The Faust toolchain

Faust is in Ubuntu's **universe** repository and installs with
`apt-get install faust` — but only after `apt-get update`, because the base
image ships no package lists and the install otherwise fails with a bare
"unable to locate package", which reads exactly like the package not existing.
That is why the port was written blind the first time round.

`.claude/hooks/session-start.sh` now installs it, along with the Python
dependencies, on every Claude Code on the web session; `.claude/settings.json`
registers the hook. Once it is on the default branch every future session gets
a container with `faust` on the path and `PYTHONPATH` pointing at `src/`.
Locally the hook exits immediately, assuming a machine that is already set up.

Remaining work, in order:

1. Port the two-valve reed, and compare its opening and flow with the Python at
   `beta` 0, 0.5 and 1 and through a sweep, attack included. Then prototype a
   variable-length ladder, porting `test_uniform_ladder_matches_the_textbook`
   first: an off-by-one in the loop is silent and pitch-shifting.
2. Replace the constant-delay dispersion with a fitted fractional-order filter,
   which is what closes the remaining ~30 cents.
3. Per-section one-pole losses, for a frequency-dependent damping the current
   scalar cannot give.
4. Voice allocation and MPE, then the CLAP wrapper.
5. Nonlinear (brassy) propagation — not optional if it is to sound like a
   trombone at forte.

## Layout

```
src/trombolese/
    constants.py   air properties against temperature
    acoustics.py   losses, radiation, transfer matrices        \
    bore.py        geometry and input impedance                 > stage 1
    analysis.py    resonances, harmonic fitting, compensation  /
    plots.py       the study figures, light and dark
    waveguide.py   the scattering ladder                       \
    reed.py        the morphable excitation                     > stage 2
    synth.py       the playable voice                          /
    pitch.py       reading the pitch of a rendered note
docs/
    SESSION-LOG.md the full design record: measurements and dead ends
dsp/
    trombolese.dsp the Faust port -- behind the Python, not an instrument yet
scripts/
    explore_morph.py   the design study: table and figures
    render_audio.py    the audio demonstrations
    check_reed_morph.py  how well the reed morph holds its pitch
tests/
```

Figures are generated in both light and dark variants; the README shows the
light ones.
