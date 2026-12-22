
# Data input settings

For training, the data input is controlled by the `data_settings` dictionary in the toml file.
We want to have a single `load_data` function that can load any dataset based on the settings
and return input and target time series already separated per split.

> Every input TOML must declare a top-level `format_version` (currently `2`); see
> [Format versions](settings.md#format-versions). Each `[[data_settings.files]]`
> entry accepts only the keys `path`, `format`, `split`, `variables`, and the
> optional `locations`, `timerange`, `source`, `event`, `drop_missing_locations`,
> `missing_value`, `drop_constant_locations` — unknown keys are rejected. The optional
> `[data_settings]` key `common_locations` is described under
> [Key design decisions](#key-design-decisions).


## Example: surge model

The script loads:
- a NetCDF file with the surge time series (quantity `"surge"`)
- a JLD2 file with wind stress and pressure fields (`"stress_x"`, `"stress_y"`, `"pressure"`)

for two splits (training = 2011, testing = 2012), and feeds them into the model as
`input = {stress_x, stress_y, pressure}` and `target = {surge}`.

### TOML

```toml
[[data_settings.files]]
  path      = "test_data/surge_schureman_2011.nc"
  format    = "netcdf"
  split     = "training"
  variables = ["surge"]
  locations = ["VLISSGN", "HOEKVHLD"]   # omit to load all locations

[[data_settings.files]]
  path      = "test_data/era5_wind_stress_2011_testing.jld2"
  format    = "jld2"
  split     = "training"
  variables = ["stress_x", "stress_y", "pressure"]

[[data_settings.files]]
  path      = "test_data/surge_schureman_2012.nc"
  format    = "netcdf"
  split     = "testing"
  variables = ["surge"]
  locations = ["VLISSGN", "HOEKVHLD"]

[[data_settings.files]]
  path      = "test_data/era5_wind_stress_2012_validation.jld2"
  format    = "jld2"
  split     = "testing"
  variables = ["stress_x", "stress_y", "pressure"]

# Which variables go into the model's input dict vs. target dict.
[data_settings.model_io]
  input  = ["stress_x", "stress_y", "pressure"]
  target = ["surge"]
```

### Parsed Dict (what `TOML.parsefile` returns)

```julia
Dict{String,Any}(
  "data_settings" => Dict{String,Any}(
    "files" => [
      Dict("path"=>"test_data/surge_schureman_2011.nc",
           "format"=>"netcdf", "split"=>"training",
           "variables"=>["surge"],
           "locations"=>["VLISSGN","HOEKVHLD"]),
      Dict("path"=>"test_data/era5_wind_stress_2011_testing.jld2",
           "format"=>"jld2", "split"=>"training",
           "variables"=>["stress_x","stress_y","pressure"]),
      Dict("path"=>"test_data/surge_schureman_2012.nc",
           "format"=>"netcdf", "split"=>"testing",
           "variables"=>["surge"],
           "locations"=>["VLISSGN","HOEKVHLD"]),
      Dict("path"=>"test_data/era5_wind_stress_2012_validation.jld2",
           "format"=>"jld2", "split"=>"testing",
           "variables"=>["stress_x","stress_y","pressure"]),
    ],
    "model_io" => Dict(
      "input"  => ["stress_x","stress_y","pressure"],
      "target" => ["surge"],
    ),
  )
)
```

### Result of `load_data(data_settings)`

```julia
Dict{String, NamedTuple}(
  "training" => (
    input  = Dict("stress_x"=>TimeSeries,  # values: (nwind, ntrain)
                  "stress_y"=>TimeSeries,
                  "pressure"=>TimeSeries),
    target = Dict("surge"=>TimeSeries),    # values: (2, ntrain), names: ["VLISSGN","HOEKVHLD"]
  ),
  "testing" => (
    input  = Dict("stress_x"=>TimeSeries,  # values: (nwind, ntest)
                  "stress_y"=>TimeSeries,
                  "pressure"=>TimeSeries),
    target = Dict("surge"=>TimeSeries),    # values: (2, ntest)
  ),
)
```

The training script then becomes:

```julia
data = load_data(data_settings)
train_model!(model, train_settings, data["training"].input, data["training"].target)
predict(model, data["testing"].input)
```

### Example: single file split by timerange

When training and validation come from the same file, repeat the entry with different
`split` and `timerange` values:

```toml
[[data_settings.files]]
  path      = "test_data/surge_schureman_2010_2012.nc"
  format    = "netcdf"
  split     = "training"
  timerange = ["2010-01-01", "2011-12-31"]
  variables = ["surge"]

[[data_settings.files]]
  path      = "test_data/surge_schureman_2010_2012.nc"
  format    = "netcdf"
  split     = "testing"
  timerange = ["2012-01-01", "2012-12-31"]
  variables = ["surge"]
```

---

## Example: wave model

The script loads a directory of NOOS files covering 2021, then splits by time:
training = Jan–Sep, testing = Oct–Dec.  Input is wind speed and direction; target
is significant wave height.  The same files appear twice with different `timerange`
values — one entry per split.

### TOML

```toml
[[data_settings.files]]
  path      = "test_data/waves_2021"
  format    = "noos"
  source    = "knmi_harmonie40_wind"
  split     = "training"
  timerange = ["2021-01-01", "2021-09-30T23:00:00"]
  variables = ["wind_speed", "wind_direction"]

[[data_settings.files]]
  path      = "test_data/waves_2021"
  format    = "noos"
  source    = "swan_dcsm_harmonie"
  split     = "training"
  timerange = ["2021-01-01", "2021-09-30T23:00:00"]
  variables = ["wave_height"]

[[data_settings.files]]
  path      = "test_data/waves_2021"
  format    = "noos"
  source    = "knmi_harmonie40_wind"
  split     = "testing"
  timerange = ["2021-10-01", "2021-12-31T23:00:00"]
  variables = ["wind_speed", "wind_direction"]

[[data_settings.files]]
  path      = "test_data/waves_2021"
  format    = "noos"
  source    = "swan_dcsm_harmonie"
  split     = "testing"
  timerange = ["2021-10-01", "2021-12-31T23:00:00"]
  variables = ["wave_height"]

[data_settings.model_io]
  input  = ["wind_speed", "wind_direction"]
  target = ["wave_height"]
```

### Result of `load_data(data_settings)`

```julia
Dict{String, NamedTuple}(
  "training" => (
    input  = Dict("wind_speed"     => TimeSeries,  # values: (nwind, ntrain)
                  "wind_direction" => TimeSeries),
    target = Dict("wave_height"    => TimeSeries),  # values: (nstations, ntrain)
  ),
  "testing" => (
    input  = Dict("wind_speed"     => TimeSeries,  # values: (nwind, ntest)
                  "wind_direction" => TimeSeries),
    target = Dict("wave_height"    => TimeSeries),  # values: (nstations, ntest)
  ),
)
```

---

## Example: multiple events

A split can hold several separate **events** (e.g. storms) instead of one continuous
series. Give every file entry of the split an `event` id; entries sharing an id are
one event. Events may have different lengths and need not be adjacent in time.

### TOML

```toml
# Event "storm_a": two files, restricted to the same window
[[data_settings.files]]
  path      = "test_data/surge_schureman_2011.nc"
  format    = "netcdf"
  split     = "training"
  event     = "storm_a"
  timerange = ["2011-01-05", "2011-01-12"]
  variables = ["surge"]

[[data_settings.files]]
  path      = "test_data/era5_wind_stress_2011_testing.jld2"
  format    = "jld2"
  split     = "training"
  event     = "storm_a"
  timerange = ["2011-01-05", "2011-01-12"]
  variables = ["stress_x", "stress_y", "pressure"]

# Event "storm_b": same variables, shorter window
[[data_settings.files]]
  path      = "test_data/surge_schureman_2011.nc"
  format    = "netcdf"
  split     = "training"
  event     = "storm_b"
  timerange = ["2011-03-01", "2011-03-04"]
  variables = ["surge"]

[[data_settings.files]]
  path      = "test_data/era5_wind_stress_2011_testing.jld2"
  format    = "jld2"
  split     = "training"
  event     = "storm_b"
  timerange = ["2011-03-01", "2011-03-04"]
  variables = ["stress_x", "stress_y", "pressure"]

[data_settings.model_io]
  input  = ["stress_x", "stress_y", "pressure"]
  target = ["surge"]
```

### Result of `load_data(data_settings)`

```julia
Dict{String, NamedTuple}(
  "training" => (
    input     = [Dict("stress_x"=>TimeSeries, ...),   # event "storm_a"
                 Dict("stress_x"=>TimeSeries, ...)],  # event "storm_b"
    target    = [Dict("surge"=>TimeSeries),
                 Dict("surge"=>TimeSeries)],
    event_ids = ["storm_a", "storm_b"],               # same order as the vectors
  ),
)
```

Each event is an ordinary `Dict{String,TimeSeries}` with its own time intersection, so
the same variable name (e.g. `"surge"`) appears in every event without colliding. The
dict key is still the variable name; the event id lives in `event_ids`.

Rules, all checked by `load_data`:
- Within one split either every entry has an `event` or none does. A split without
  `event` keeps the `(input=Dict, target=Dict)` result shown above, so both kinds can
  coexist in one TOML (e.g. events for `"training"`, one continuous `"testing"` series).
- An event id belongs to one split.
- Every event provides all `model_io` variables, with the same locations in the same
  order. "Same" means the same names and the same coordinates (to within 1e-4 degrees).
  Each event is checked against the first one as soon as it is loaded, so a mismatch is
  reported before the remaining files are read. The error names the event and its file(s)
  and describes the difference briefly (a different count with a few missing or extra
  names, the same names in another order, or other coordinates). Select a common set in a
  fixed order with `locations = [...]` on every file entry to fix it.
- A variable provided by more than one file entry of the same split/event is an error
  (use `as` to give each a distinct name); previously the later entry silently replaced
  the earlier one.

> Events are loaded and can be preprocessed, predicted, trained on and written out
> (`preprocess`, `predict`, `train_model!` and `write_outputs` on a `Vector` of event
> dicts, see [design.md](design.md#events-a-vector-of-series-dicts) and
> [Outputs for event splits](output_settings.md#outputs-for-event-splits); examples:
> `examples/LinearSurgeModel_events.toml`, `examples/ProductTideModel_events.toml`,
> `examples/predict_LinearSurgeModel_events.toml`).

---

## Key design decisions

**`files[].split`** — arbitrary label (`"training"`, `"testing"`, `"validation"`, …)
used by the training script to select which entries to load.  Split membership is
explicit per entry rather than implied by nesting.

**`files[].event`** — optional non-empty string identifying an event within a split
(see [Example: multiple events](#example-multiple-events)).  Entries with the same
`event` are merged into one event.

**`files[].timerange`** — optional two-element array of ISO-8601 strings.  When
omitted, the full file is loaded.  Listing the same file twice with different
`split`/`timerange` values is the canonical way to carve training and validation
windows out of a single source file.

**`files[].variables`** — two forms are supported and may be mixed:
- Plain string: `"stress_x"` — the on-disk name is used as-is in the in-memory dict.
- Table with alias: `{ name = "u10", as = "stress_x" }` — use when the on-disk name
  and the model-facing name differ.

**`files[].locations`** — optional list of location names to load from the file.  When
omitted, all locations in the file are loaded.

**`files[].drop_missing_locations`** — optional `true`/`false` (default `false`), only for
`format = "netcdf"`.  NetCDF values equal to the variable's fill value are read as
`missing`, and a series with missing values cannot be loaded.  With
`drop_missing_locations = true` the locations that are missing at **every** time (e.g.
model output points that never produced data) are left out when reading; a location that
is only partly missing is still an error.  Applied before `locations` and `timerange`.
When events are loaded, the same locations must remain in every event.

**`files[].missing_value`** — optional number, only together with
`drop_missing_locations = true`.  Also counts this value as missing, for variables whose
file does not declare it as a fill value (e.g. a literal `-999` that the file does not
flag).  A location that has the value at only some times is an error.  It applies to all
variables of the entry.

**`files[].drop_constant_locations`** — optional `true`/`false` (default `false`), any
format.  Leaves out the locations whose value is exactly the same at every time of the
file, e.g. model output points that only hold a bed level (a dry point's water level).
Applied before `locations` and `timerange`.  Use it with care: for variables that are
legitimately constant in places (wind or pressure outside a storm) it would drop valid
locations, a different set per event.  Which locations are constant can differ between
events; use `common_locations` (below) to get the same locations in all of them.

**`data_settings.common_locations`** — optional `true`/`false` (default `false`), a key of
the `[data_settings]` table itself.  Restricts every variable, in all splits and events
together, to the locations that every event has (in the order of the first one).
Without it, events whose locations differ are an error (see the rules above); with it,
locations that are dropped per file are dropped everywhere.  It works per variable, so
input and target variables may still have different locations, and it errors when a
variable has no location in common.  Example, together with `drop_constant_locations`:

```toml
[data_settings]
common_locations = true
```

**NetCDF station names** — trailing whitespace of fixed-width station names (e.g. names
padded to 256 characters) is removed when a NetCDF file is loaded, so names can be used
in output file names.

**`files[].path`** — relative to the directory containing the TOML file.
Absolute paths are also accepted.  For `format = "noos"`, `path` is a directory
loaded via `NoosTimeSeriesCollection`; for other formats it is a file path.

**`files[].source`** — required for `format = "noos"`.  Selects a sub-collection by
source name (maps to the second argument of `get_series_from_collection`).  Ignored
for other formats.

**`model_io.input` / `model_io.target`** — determines how loaded variables are routed
into the `input` and `target` dicts returned by `load_data`.

---

## Location alignment at inference time

When running `predict`, the locations in the supplied data may differ from those
seen during training.  The following rules apply automatically:

| Situation | Behaviour |
|---|---|
| Locations in a different order than training | Reordered to match the training order |
| Data contains extra locations not used by the model | Extra locations silently dropped |
| Data is missing a location the model requires | Error with a clear message listing the missing locations |

This applies to **input** variables for surge, wave, and interaction models (which
have a fixed input grid), and to **target** variables when computing statistics or
plots (e.g. `write_stats`, time-series plots, scatter plots).

Tide models generalise to arbitrary station locations and do not have this constraint.
