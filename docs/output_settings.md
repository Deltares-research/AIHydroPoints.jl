# Output settings

Output is controlled by the optional `[output_settings]` table in the run TOML file.
It has two levels: global keys that apply to the whole run, and a
`[[output_settings.outputs]]` array whose entries each describe one output block
(a full split or a named window within a split).

> **"Event" has two meanings here.** An output entry with a `timerange` selects a
> *window* inside one continuous series (e.g. a storm within a test year). Separately,
> a *data split can hold several events*, loaded from file entries that share an
> `event` key (see [Data input settings](data_input_settings.md#example-multiple-events));
> see [Outputs for event splits](#outputs-for-event-splits) below.

---

## Global keys

| Key | Default | Description |
|---|---|---|
| `series_format` | `"netcdf"` | Format for written time-series files. One of `"netcdf"`, `"jld2"`, `"noos"`. |
| `residual_format` | `"jld2"` | Format of the files written by `write_residuals`, set once for the whole run like `series_format` and with the same writers and file naming: `"jld2"` (`residual_<name>.jld2`, variable `values`), `"netcdf"` (`residual_<name>.nc`) or `"noos"` (one file per station in `residual_<name>/`). The variable is always `<quantity>_residual` (e.g. `waterlevel_residual`; in JLD2 it is stored as `values` with that quantity). The default stays JLD2 so existing runs are unchanged. The NetCDF writer warns that such a file is not CF compliant (the quantity has no standard name or units) but writes it; read it back with `variables = ["waterlevel_residual"]`. A per-entry `residual_path` is a single file and cannot be combined with `"noos"`. |
| `write_summary` | `true` | Write a `summary.toml` with overall RMSE, model parameter count, and predict time. |
| `tidal_analysis_constituents` | `"year"` | Constituent set for tidal analysis. String preset (`"year"`, `"month"`) or explicit list. |
| `tidal_analysis_max_constituents` | `20` | Maximum number of constituents shown in tidal analysis plots. |

---

## Per-entry keys (`[[output_settings.outputs]]`)

Each entry describes one output block. Entries with no `timerange` cover the full split;
entries with a `timerange` define a named event sub-window. The `name` field is used as
the label in output file names; if omitted, the `split` label is used.

| Key | Default | Description |
|---|---|---|
| `split` | — | **Required.** Which data split to use (e.g. `"test"`, `"train"`). |
| `name` | `split` value | Label used in output file names. Required when the same split appears more than once. |
| `timerange` | full split | Two ISO-8601 strings restricting all outputs to a sub-window. Same syntax as `data_settings.files[].timerange`. |
| `plot_timeseries` | `true` if split is `"testing"`, else `false` | Plot predicted vs observed time series, one PNG per station. |
| `plot_fft` | `false` | Plot FFT spectra (observations, predicted, residual), one PNG per station. |
| `plot_scatter` | `false` | Scatter plot of predicted vs observed, one PNG per station. Renders at `density=:auto`: transparent points for small series, a `log10(count)` density heatmap for large ones (> 10 000 points). |
| `scatter_add_fit` | `true` | Overlay a least-squares fit line and an r/slope/offset/bias stats box on the scatter plot. Only applies when `plot_scatter` is enabled; set `false` to omit. |
| `scatter_add_qq` | `true` | Overlay a quantile-quantile curve (`sort(obs)` vs `sort(pred)`) with labelled percentile dots on the scatter plot. Only applies when `plot_scatter` is enabled; set `false` to omit. |
| `plot_stats` | `false` | Geographic maps of per-station statistics (station lon/lat scatter on an EMODnet bathymetry background) in `<name>_stats/`. `true` maps RMSE + bias; a list (e.g. `["rmse","bias"]`) selects stats. The basemap is fetched once and cached (offline → plotted without background). |
| `write_stats` | `true` if split is `"testing"`, else `false` | Write per-station statistics (RMSE, bias, correlation) to `stats_<name>.csv`. |
| `write_series` | `false` | Write predicted time series to `series_<name>.<ext>` in `series_format`. |
| `write_residuals` | `false` | Write observed − predicted residual series to `residual_<name>.<ext>` (or `residual_path`), in the global `residual_format`. |
| `plot_tidal_analysis` | `false` | *(Tide models only.)* Run harmonic analysis on obs and predicted; save per-station amplitude+phase comparison PNGs to `<name>_tidal_analysis/`. Controlled by global keys `tidal_analysis_constituents` and `tidal_analysis_max_constituents`. |

> **Renamed in format version 2:** the plot flags gained a `plot_` prefix
> (`timeseries` → `plot_timeseries`, `fft` → `plot_fft`, `scatter` →
> `plot_scatter`, `tidal_analysis` → `plot_tidal_analysis`) and `residuals` →
> `write_residuals`, giving a consistent `plot_*` (PNG) / `write_*` (file) scheme.
> See [settings.md](settings.md#format-versions).

If no `[[output_settings.outputs]]` entries are given, a single default entry is used
(equivalent to `split = "testing"` with per-entry defaults applied).

---

## Output file naming

All files are written relative to `model_dir`. Per-station plots go into a subfolder
named `<name>_<type>` so that plots for different splits and event windows stay
separated and are easy to browse.

| Output | Path |
|---|---|
| Time-series plot | `<name>_timeseries/<station>.png` |
| FFT plot | `<name>_fft/<station>.png` |
| Scatter plot | `<name>_scatter/<station>.png` |
| Per-station stat maps | `<name>_stats/map_<stat>.png` |
| Statistics | `stats_<name>.csv` |
| Predicted series | `series_<name>.<ext>` |
| Run summary | `summary.toml` |

Where `<name>` is the entry's `name` value (defaults to `split`), and `<ext>` is
determined by `series_format`.

---

## Outputs for event splits

When a split holds several events (its file entries have an `event` key, see
[Data input settings](data_input_settings.md#example-multiple-events)), an output entry
for that split is written **event by event**: every output above is produced once per
event, and the event id is appended to the entry label, so `<name>` becomes
`<name>_<event_id>` in all file and folder names:

| Output | Path for event `storm_a` of entry `testing` |
|---|---|
| Time-series plot | `testing_storm_a_timeseries/<station>.png` |
| Statistics | `stats_testing_storm_a.csv` |
| Predicted series | `series_testing_storm_a.<ext>` |
| Residuals | `residual_testing_storm_a.jld2` (`.nc` / directory with the global `residual_format`) |

(Characters that are not allowed in file names, such as `/`, `:` or spaces, are replaced
by `_`.)  A continuous split is unchanged.  Specific to event splits:

- `summary.toml` gets `rmse_<name>`, the RMSE pooled over all values of all events, plus
  one `rmse_<name>_<event_id>` per event; `predict_time_<name>_s` covers all events.
- `timerange` and `residual_path` are an error on an entry for an event split (a window
  or a single file does not make sense across events); `plot_stats` maps are written per
  event like the other outputs.
- An event with fewer time steps than the model needs for one sample (`nlags`) is an
  error, since it cannot be predicted.

See `examples/LinearSurgeModel_events.toml` and `examples/predict_LinearSurgeModel_events.toml`.

---

## Example

```toml
[output_settings]
series_format = "netcdf"
write_summary = true

# Full test split: plots, scatter, stats
[[output_settings.outputs]]
split           = "testing"
plot_timeseries = true
plot_fft        = false
plot_scatter    = true
write_stats     = true
write_series    = false

# Full train split: stats only
[[output_settings.outputs]]
split           = "training"
plot_timeseries = false
plot_fft        = false
plot_scatter    = false
write_stats     = true
write_series    = false

# Named event within test split: all outputs including FFT
[[output_settings.outputs]]
split           = "testing"
name            = "storm_jan_2012"
timerange       = ["2012-01-13", "2012-01-16"]
plot_timeseries = true
plot_fft        = true
plot_scatter    = true
write_stats     = true
write_series    = false
```

---

## Current status

The `[[output_settings.outputs]]` design is implemented in
`src/models/abstract_flux_model.jl` (`write_outputs`) and
`src/plot_utils.jl` (helpers).

### Implemented

| Feature | Key | Notes |
|---|---|---|
| Time-series plot | `plot_timeseries` | `_plot_station_series`; 2-panel (predicted + residual) |
| FFT plot | `plot_fft` | `_plot_station_fft`; 2-panel (obs + pred spectrum, residual spectrum); uses `hatyan_core.fft_series` |
| Scatter plot | `plot_scatter` | `_plot_station_scatter`; uses `MultiTimeSeries.scatter` (`density=:auto`) |
| Scatter fit overlay | `scatter_add_fit` | `_plot_station_scatter`; overlays `MultiTimeSeries.linear_fit!` |
| Scatter Q-Q overlay | `scatter_add_qq` | `_plot_station_scatter`; overlays `MultiTimeSeries.qq!` |
| Per-station stat maps | `plot_stats` | `_plot_station_stats`; `plot_map` (cached EMODnet WMS bathymetry) + `scatter!`; RMSE/bias maps |
| Per-station stats | `write_stats` | `_write_station_stats`; uses `MultiTimeSeries.compute_statistics`; writes CSV |
| Series output | `write_series` | `_write_station_series`; supports `"netcdf"`, `"jld2"`, `"noos"` |
| Run summary | `write_summary` | writes `summary.toml` with `runid`, `description`, `model_name`, `out_quantities`, `n_params`, `train_time_s`, `rmse_<name>` (respects `timerange`), `predict_time_<name>_s`; for event splits `rmse_<name>` is pooled over the events and `rmse_<name>_<event_id>` is added per event |
| `timerange` per entry | `timerange` | ISO-8601 strings; restricts all outputs (plots, stats, and summary RMSE) to the specified window |
