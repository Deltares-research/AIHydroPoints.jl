# Plan: event support (`Vector{Dict{String,TimeSeries}}`)

## Problem
All data flows as one continuous `Dict{String,TimeSeries}` per split. We want to
train on, validate on and predict **events**: several separate, possibly
different-length periods (e.g. storms), without changing MultiTimeSeries.jl.

## Core idea
- An **event** is a `Dict{String,TimeSeries}` exactly as today (key = variable name,
  all variables on one shared time axis).
- A dataset of events is a `Vector` of those dicts. A continuous series is a vector
  of length 1.
- The **event id** is *not* the dict key (the key stays the variable role:
  `"stress_x"`, `"pressure"`, `"surge"`, ...). Ids travel beside the vector as
  `event_ids::Vector{String}`, so the same variable name (e.g. `"waterlevel"`) in
  different events never collides: each event has its own dict.
- Events of unequal length need no padding. Both pilot models build samples that are
  independent of neighbouring samples, so events are preprocessed one by one and the
  samples concatenated along the last (batch-time) axis.

## Pilot models
Two different kinds of preprocessing are used to prove the design:

| | `LinearSurgeModel` | `ProductTideModel` |
|---|---|---|
| Input | `stress_x/y`, `pressure` (+ lag windows) | `input["waterlevel"]` (only times, lats, lons are used) |
| Samples | `ntimes - nlags + 1` windows per event | every time step of every event |
| `x` | `(x_flat,)`, `(3*nwind*nlags, nvalid)` | `(x_station (4,nst,ntimes), x_doodson (2*nfreqs,ntimes))` |
| Event boundary risk | window must not cross events (guaranteed: windows are built per event) | none (no lags); Doodson phases come from absolute timestamps, so events at arbitrary dates are fine |
| Short event | `ntimes < nlags` gives 0 samples: warn and skip | not applicable |
| Fitted state | none | none |

Both end in the same generic `preprocess(model, inputs, targets)`, so passing both
confirms the generic path does not depend on windowing.

## Conventions to follow
(From CLAUDE.md, README.md, plan.md.)
- Settings stay `Dict{String,Any}`; results stay `NamedTuple`; no new structs.
- Invalid input throws descriptive `error(...)`, prefixed with the function name
  (`load_data: ...`). Docstrings use the existing `"""` signature style.
- Existing `Dict` method signatures and behaviour are unchanged; events are added
  through new dispatch methods only.
- Tests live in `test/`, are registered in `test/runtests.jl`, write to `temp_dir`,
  and use `test_data/`.
- After each change: update `docs/`, check `README.md`, update `plan.md` checkboxes
  (CLAUDE.md "After each change").
- Every checkpoint runs `pixi run julia --project -e "using Pkg; Pkg.test()"`;
  phases touching the training pipeline also run `bash check_training_scripts.sh`.

## Execution: phased, with review breakpoints
Work proceeds one phase at a time. At the end of each phase: run the listed check,
summarise the changed files, then **stop and wait** for the user to inspect. The user
stages and commits each phase themselves; no `git add`/`git commit` from the agent.
Start the next phase only when the user says so.

## Decisions (Phase 0, to be confirmed)

| # | Decision | Recommendation |
|---|---|---|
| 1 | Container | Event = `Dict{String,TimeSeries}`; dataset = `Vector` of them; ids in `event_ids::Vector{String}`. |
| 2 | TOML | New optional `event` key on `[[data_settings.files]]` (add to `_FILE_ENTRY_KEYS`). `split` stays per entry; all entries of one event must agree on it. |
| 3 | `load_data` result | A split with `event` keys returns `(input=Vector, target=Vector, event_ids=Vector{String})`. A split without returns today's `(input=Dict, target=Dict)`. Both may coexist in one TOML, but not inside a single split. |
| 4 | `format_version` | No bump: `event` is purely additive. (Older builds would reject the unknown key; confirm you are happy with that.) |
| 5 | Validation split | `validation_split > 0` with events holds out the last `ceil(frac * nevents)` events (deterministic, mirrors the existing "from the end" rule), keeping at least one train event. A single event falls back to today's sample-tail split. An explicit `split = "validation"` still takes priority. |
| 6 | Splitting order | Split by event **before** preprocessing. |
| 7 | Shuffling | Only at sample level, after preprocessing, via the existing `Flux.DataLoader(...; shuffle=true)`. Mixing events in a batch is allowed for these models. |
| 8 | Scope order | `LinearSurgeModel` + `ProductTideModel` first, complete through outputs and predictions (Phases 1-4); other model families only afterwards (Phase 5). |

Rationale for 6 and 7:
- Splitting after preprocessing (the current `_take_last_dim`) would cut events in
  half, and neighbouring windows overlap by `nlags-1` steps, so train and val would
  share data.
- Splitting first keeps `train_model!`'s current order (train preprocess, then val
  preprocess reusing fitted state) valid.
- Never shuffle time steps before windowing: that destroys the lag structure.

**Checkpoint 0:** decisions approved.

## Phase 1: loading events (`src/data_loading.jl`) — DONE, awaiting review

1. Add `"event"` to `_FILE_ENTRY_KEYS`; in `_validate_file_entry` require it to be a
   non-empty `String`.
2. In `load_data`, group entries by `(split, event)`. Entries without `event` form the
   legacy single group of their split. A split that mixes entries with and without
   `event` raises an error. All entries of one event must share the same `split`.
3. Build each group's flat dict through the existing `_load_entry!` and
   `_intersect_times`, so intersection becomes per event.
4. Make a repeated `as` key within one group an error. (`_load_entry!` currently does
   `flat[as] = ts`, a silent overwrite; this is the collision case.)
5. Cross-event validation per split: all events have the same keys and the same
   location names (the models need a fixed variable set and location order); missing
   `model_io` variables are reported with the event id.
6. Return the shapes from decision 3; `event_ids` in TOML file order.
7. Tests in `test/test_data_loading.jl`, using existing files in `test_data/`: two
   events cut from `surge_schureman_2011.nc` + `era5_wind_stress_2011_testing.jld2`
   with different `timerange` values (no new data needed). Error cases: duplicate
   variable in an event, mixed event/non-event entries, mismatched keys or locations,
   event spanning two splits. Existing tests pass unchanged.
8. Docs: "Example: multiple events" and the `event` key in
   `docs/data_input_settings.md`; update the `load_data` docstring.

**Checkpoint 1:** `test_data_loading.jl` and the full suite green; nothing downstream
uses events yet.

## Phase 2: preprocess and predict on events — DONE, awaiting review

All in `src/models/abstract_flux_model.jl`. Both pilot models use the *same* generic
code, so no change in `AbstractSurgeModel.jl` or `AbstractTideModel.jl`.

1. `const _EventData = Vector{<:Dict{String,TimeSeries}}`.
2. `_cat_last(parts::Vector{<:Tuple})`: concatenate the input tuples of all events
   along the last axis of each tensor (`cat(...; dims = ndims(a))`), recursing into
   nested tuples, the same shapes `_take_last_dim` already handles. Needed for the 3-D
   `x_station` and 2-D `x_doodson` of the tide model as well as the 2-D surge `x_flat`.
3. Generic methods on `AbstractFluxModel`:
   - `predict(model, events::_EventData)` -> `Vector` of per-event output dicts.
   - `preprocess(model, inputs::_EventData, targets::_EventData)`: check equal
     length; run the existing per-event train-form `preprocess`; `_cat_last` the `x`
     tuples and `hcat` the `y` matrices. Skip and `@warn` (with the event index) for
     events that yield 0 samples; error if all are empty.
4. Tests:
   - `test/models/test_LinearSurgeModel.jl`: a one-event vector equals the `Dict` path
     (`x` and `y`); two events equal the concatenation of the single-event results;
     total samples = `sum(n_i - nlags + 1)`; windows never straddle the boundary (the
     last window of event 1 contains no event-2 values); a short event is skipped with
     a warning.
   - `test/models/test_ProductTideModel.jl`: same equality/concatenation tests;
     `size(x_station, 3)` and `size(x_doodson, 2)` equal the total number of time
     steps; two events with a gap between their dates give Doodson arguments equal to
     those computed per event.

**Checkpoint 2:** new tests and the full suite green. Inspect tensor shapes on a
two-event example in the REPL.

## Phase 3: training and the pipeline — DONE, awaiting review

Implementation notes (where it differs from the first plan):
- `train_model!` keeps its exact single-series signature (adding a `Union` signature made
  it ambiguous with the `AbstractModel` fallback). The event form is a separate method;
  both call one shared `_train_model!`.
- There is no `_populate_output_metadata!` on this branch (the block is inline), so the
  first event is taken through a small `_first_event` helper instead. The cross-event
  variable/location check is `_check_event_series`, run in the event form of `preprocess`.
- `_EventData` moved to `data_loading.jl` so `input_processing.jl` (included earlier)
  can use it; the validation split is `_split_validation_events`.
- `write_outputs` raises a clear error for an event split until Phase 4 replaces it.

1. `train_model!` (`abstract_flux_model.jl`): event form (see above); the body goes
   through `preprocess` dispatch.
2. Output metadata (`out_names`, ...) taken from the first event; all events checked for
   the same variables and location names.
3. `_split_validation_events(inputs, targets, frac)`: for a `Dict`, identity (existing
   behaviour untouched); for events with `validation_split > 0` and no explicit
   validation data, hold out the last events (decision 5); a single event falls back to
   the sample-tail split. Split happens before preprocessing; fitted state then comes
   from the train events only.
4. `Vector` methods for `validate_and_augment_settings!` (`input_processing.jl`; take
   the first event as the reference after cross-event validation) and `create_model`
   (`model_registry.jl`; the `train_input` argument is only passed through).
5. `train.jl`: `data["training"].input` is whatever shape the loader returned, so the
   flow should be type-agnostic. Confirm the `"training"`/`"validation"` lookups and
   `create_model` call.
6. Tests: train each pilot on a two-event vector, with and without `validation_split`
   (`test_LinearSurgeModel.jl`, `test_ProductTideModel.jl`); val events are the last
   events and share no event with train; return values and `losses` lengths as in the
   existing tests.
7. End-to-end: `examples/LinearSurgeModel_events.toml` and
   `examples/ProductTideModel_events.toml` (events from existing `test_data/` via
   `timerange`), both added to `check_training_scripts.sh`/`.ps1`.
8. Docs: `docs/training_settings.md` (`validation_split` semantics with events),
   `docs/design.md` (event data flow), `docs/model_settings.md` if relevant.

**Checkpoint 3:** both pilots train and save on events end to end; full suite and
`check_training_scripts.sh` green. Training and the pipeline now work for the pilots;
outputs follow in Phase 4. Other model families are deliberately left until the two
pilots work completely, including outputs and predictions (Phase 5).

## Phase 4: outputs and prediction (pilots only) — DONE, awaiting review

Implementation notes: `write_outputs` iterates `_output_units` (one unit per event,
label `<name>_<event_id>`; one unit labelled `<name>` for a continuous split, so its file
names and summary values are unchanged) and runs the existing helpers per unit, which
needed no change. The summary RMSE is `sqrt(mean(abs2, errors))` as before for a
continuous split and pooled in Float64 over all events otherwise. `timerange` and
`residual_path` on an event entry are an error. `predict.jl` needed no change. The
events examples now also have a two-event testing split, and
`examples/predict_LinearSurgeModel_events.toml` was added. `test/test_plot_utils.jl`
needed no change (helpers untouched); the output tests are in `test/test_events.jl`.

`write_outputs` (`abstract_flux_model.jl`) and `predict.jl` pass a `Dict` to the
plotting/statistics helpers.

1. Keep `_plot_station_series`, `_write_station_stats`, etc. unchanged.
2. In `write_outputs`, when a split holds events, loop over events and call the same
   helpers per event with the label `"$(name)_$(event_id)"`, preserving the existing
   file naming.
3. `summary.toml`: `rmse_<name>` pooled over events, sample-weighted, so the
   leaderboard meaning is unchanged; per-event RMSE as extra keys.
4. `do_residuals`: one JLD2 per event (or a clear error in a first version).
5. `predict.jl`: calls `create_model(model_settings, Dict{String,TimeSeries}())`;
   verify it works with events.
6. Tests in `test/test_plot_utils.jl` and a new `test/test_events.jl` (registered in
   `runtests.jl`). Update `docs/output_settings.md`, which already uses "event"
   loosely for a `timerange` window inside one series; make the distinction explicit.

7. Verify with both pilots: `train(toml)` and `predict(toml)` on
   `examples/LinearSurgeModel_events.toml` and `examples/ProductTideModel_events.toml`
   (plus a `predict_*` TOML for the events case), inspecting the written plots, stats
   CSVs, series files and `summary.toml`. Also run the existing non-event examples to
   confirm file names and values are unchanged.

**Checkpoint 4:** `train` + `predict` on the events examples produce per-event plots,
`stats_*.csv` and a sensible `summary.toml` for both pilots; full suite and smoke test
green. **This is the main review point**: the whole event workflow (load, preprocess,
train, validate, predict, outputs) is proven on a windowed and a non-windowed family.
Phase 5 only starts after this is signed off.

## Phase 5: other model families
One sub-step per family; each gets a short test mirroring Phase 2 and, where the
family has an example TOML, an events variant or smoke test. Stop after 5b.

- **5a. Remaining surge and surge-interaction models** (Conv, Dense, Attention,
  BiLinear, DenseSurgeInteraction): `_surge_lag_windows` and `_tide_lag_windows` are
  per-event already; tests only.
- **5b. `AbstractInteractionModel`**: the one real change. Z-score stats
  (`input_mu`, `input_std`, `output_mu`, `output_std`) are fitted on the first
  `preprocess` call, so the generic per-event loop would fit them on the first event
  only. Add a pre-pass `_fit_interaction_stats!` over all training events; the generic
  path then reuses the stored values. Test: stats equal those from the concatenated
  data.
- **5c. Wave models**: per-event windows; tests and `out_names` alignment check.
- **5d. `DeepONetTideModel`**: same as `ProductTideModel`; tests only. (Volume model
  `MeerpeilModel`: check it behaves per event, including broadcast of the meerpeil
  series.)

**Checkpoint 5:** per family, the family's tests and the full suite green; outputs
still work for each.

## Phase 6: close-out
- README.md: test count, `data_loading.jl` row, design bullets.
- `docs/settings.md`, `docs/notes_dimensions.md` if needed.
- Tick the `plan.md` checkboxes (add an open task for events, linked to this file) and
  record the final test counts.
- Full `Pkg.test()` and `check_training_scripts.sh`; clean up test output.

## Risks and open items
- **Short events** (windowed models): 0 samples; warn per event, error if all empty.
- **Unequal event lengths**: long events dominate the sample count. Per-event
  weighting is deferred.
- **Event-level split options**: a seeded random or explicit-id split can later be
  added inside `_split_validation_events`.
- **Mixing events in a batch** is only valid for stateless, window-based models. A
  future stateful or full-sequence model needs per-event batching or padding with a
  mask.
- **Location order** across events is enforced by the loader (Phase 1.5); tide models
  do not call `_check_and_align_locations`, so they rely on this guarantee.
- **`format_version`**: unbumped by decision 4; revisit if event keys ever become
  required.
