# Thermal cue τ — calibration status and limits (DR-32, DR-33 OPEN)

## What τ is

`τ_v = (T_trunk − T_ref)_{18:30} − (T_trunk − T_ref)_{08:30}` per view (MASTER §8.1). The PDF gives **no literature support for τ as a decay cue**: it must prove itself in the pilot, and DR-14 removes it from the primary model if its repeatability is unacceptable.

## Calibration honesty rules (implemented)

| Situation | What the code does |
|---|---|
| Phase 1 loader returns `ThermalFrame.temperature_c = None` (always, until DR-32 is confirmed) | τ is computed from **raw pixel values**; `tau_is_calibrated = False`; unit = *relative raw thermal units* |
| Both AM and PM frames provide `temperature_c` (future radiometric pipeline) | τ in kelvin (a °C difference); `tau_is_calibrated = True` |
| Only one frame calibrated | treated as uncalibrated |
| Colour-mapped JPEG/PNG thermal (3 channels) | reduced to a channel mean; **never calibrated** (a palette image is not a temperature map) |
| `views.csv: thermal_is_radiometric` | recorded but never used to *claim* calibration on its own |

`feature_manifest.json → tau_calibration_status` is one of `uncalibrated_relative_units`, `calibrated_kelvin`, `mixed_calibrated_and_relative`, `no_valid_tau`. **Relative τ values from different cameras, gain settings or sessions are not comparable** unless the camera's raw-to-temperature mapping is fixed and known.

## Proposals implemented pending DR-33

* **T_trunk** = median of thermal pixels under the trunk mask.
* **T_ref** (`background_median`) = median of frame pixels outside the trunk mask dilated by 2 px. Alternative `none` sets T_ref = 0. A field protocol (e.g. a reference board or a fixed wall patch) would replace this once DR-33 is decided.
* **RGB → thermal mask transfer** (`assumed_coaligned`): the RGB trunk mask is resized with nearest-neighbour interpolation onto the thermal grid. This assumes both cameras share the field of view (true for many dual-sensor handheld cameras; must be checked for the actual camera).
* **AM ↔ PM registration** (`phase_correlation`, optional): a translation-only shift is estimated between frames; the PM mask is shifted; shifts > 4 px invalidate τ and reduce `q_tau` proportionally below that.
* τ is invalid (`thermal_valid = False`, NaN, `q_tau = 0`) when a frame is missing, shapes differ, fewer than 6 trunk pixels land on the thermal grid, or `include_tau: false` (DR-14).

## What can and cannot be measured with non-radiometric images

* **Can:** relative trunk-vs-background contrast changes between morning and evening *for the same camera and settings*, and their test–retest repeatability.
* **Cannot:** absolute temperatures, comparisons across different cameras, or physically interpretable heat-flux quantities.

## Pilot repeatability

`scripts/11_pilot_repeatability.py` reports the pooled within-(tree, slot) SD of τ across sessions. The tolerance must be **fixed before looking at pilot data** (DR-65) and passed as `--tau-tolerance`; without it the decision is `undecided_tolerance_not_set`. The script never changes `configs/features.yaml` by itself.
