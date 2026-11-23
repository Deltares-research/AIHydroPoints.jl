# AbstractVolumeModel.jl
#
# Intermediate abstract type for all lake-volume models.  Sits between
# AbstractFluxModel and concrete volume models (MeerpeilModel, etc.) and
# implements the shared volume-specific logic: waterlevel extraction, output
# allocation, train-form preprocess, and postprocess!.
#
# Concrete subtypes must implement: get_flux_model, get_settings, preprocess.
#
# Volume models separate the slow lake-volume signal (lake-level changes driven
# by e.g. inflow/outflow) from the waterlevel, analogous to the tide/surge split
# for coastal stations.  How the slow signal is obtained is model-specific (a
# given meerpeil series, or estimated from discharges); the output always carries
# the "surge" key so it can be used directly as the target of a surge model.

"""
    AbstractVolumeModel <: AbstractFluxModel

Abstract supertype for lake-volume models: models that remove the slow
lake-volume signal from waterlevel series at the output stations, leaving the
wind-driven part as `"surge"`.

The following settings are populated automatically by `train_model!` on first
call: `"out_names"`, `"out_lons"`, `"out_lats"`, `"out_quantity"`.

## Input convention

- `input["waterlevel"]` — waterlevel at the output stations (required by all
  volume models).  Further input keys (e.g. a meerpeil series, discharges) are
  model-specific.
- `target["surge"]` — waterlevel minus the lake-volume signal (training only).

## Shared implementations

- [`_volume_waterlevel`](@ref) / [`_alloc_volume_output`](@ref) — helpers for the
  per-model `preprocess`.
- train-form `preprocess(m, input, target)` — `y = target values`, no lag window.
- `postprocess!` — writes the 2-D `(nstations, ntimes)` output into `output["surge"]`.

`forward` and `train_model!` are inherited from `AbstractFluxModel`; models
without trainable parameters (e.g. `MeerpeilModel`) override `train_model!`.

## Concrete subtypes must implement

- `get_flux_model(m)` — return the underlying Flux model
- `get_settings(m)` — return `Dict{String, Any}`
- `preprocess(m, input) -> (Tuple, Dict{String,TimeSeries})` — per-model tensor assembly

The Flux model must return a 2-D `(nstations, ntimes)` array.
"""
abstract type AbstractVolumeModel <: AbstractFluxModel end

# ──────────────────────────────────────────────────────────────────────────────
# Shared data extraction — waterlevel + output allocation
# ──────────────────────────────────────────────────────────────────────────────

"""
    _volume_waterlevel(model::AbstractVolumeModel, input::Dict{String, TimeSeries})
        -> (Matrix{Float32}, TimeSeries)

Return `(x_waterlevel, ts)` where `ts` is `input["waterlevel"]`, reordered to
`settings["out_names"]` when present, and `x_waterlevel :: Float32 (nstations, ntimes)`
its values.
"""
function _volume_waterlevel(model::AbstractVolumeModel, input::Dict{String, TimeSeries})
    settings = get_settings(model)
    ts = input["waterlevel"]
    if haskey(settings, "out_names")
        ts = _check_and_align_locations(ts, settings["out_names"], "input[\"waterlevel\"]")
    end
    return Float32.(get_values(ts)), ts
end

"""
    _alloc_volume_output(model::AbstractVolumeModel, ts::TimeSeries)
        -> Dict{String, TimeSeries}

Allocate the zero-initialised `Dict("surge" => ts_out)` output container with the
times, station names and coordinates of the (aligned) waterlevel series `ts`.
"""
function _alloc_volume_output(model::AbstractVolumeModel, ts::TimeSeries)
    settings = get_settings(model)
    out_ts = TimeSeries(
        zeros(Float32, size(get_values(ts))),
        get_times(ts),
        get_names(ts),
        Float64.(get_longitudes(ts)),
        Float64.(get_latitudes(ts)),
        get(settings, "out_quantity", "surge"),
        string(typeof(model)),
    )
    return Dict{String, TimeSeries}("surge" => out_ts)
end

# ──────────────────────────────────────────────────────────────────────────────
# train-form preprocess / postprocess! — shared across all volume models
# ──────────────────────────────────────────────────────────────────────────────

"""
    preprocess(model::AbstractVolumeModel, input, target) -> (Tuple, Matrix)

Train-form preprocess: build the input tuple (reusing the per-model 2-arg form)
and the target `y = get_values(target["surge"])` of shape `(nstations, ntimes)`.
"""
function preprocess(model::AbstractVolumeModel, input::Dict{String, TimeSeries},
                    target::Dict{String, TimeSeries})
    x, _ = preprocess(model, input)
    y = Float32.(get_values(first(values(target))))   # (nstations, ntimes)
    return x, y
end

"""
    postprocess!(output::Dict{String, TimeSeries}, model::AbstractVolumeModel,
                 y::AbstractMatrix)

Write the 2-D predictions `y` of shape `(nstations, ntimes)` into
`output["surge"]` in-place.
"""
function postprocess!(output::Dict{String, TimeSeries}, model::AbstractVolumeModel,
                      y::AbstractMatrix)
    output["surge"].values .= y
end
