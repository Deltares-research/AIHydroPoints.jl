# AbstractVolumeModel.jl
#
# Intermediate abstract type for all lake-volume models.  Sits between
# AbstractFluxModel and concrete volume models (MeerpeilModel, etc.) and
# implements the shared volume-specific logic: station/time reference, output
# allocation, train-form preprocess, and postprocess!.
#
# Concrete subtypes must implement: get_flux_model, get_settings, preprocess.
#
# Volume models predict the slow lake-volume signal (lake-level changes driven by
# e.g. inflow/outflow) at the output stations — the lake analogue of the tide
# models.  How the signal is obtained is model-specific (a given meerpeil series,
# or estimated from discharges).  The wind-driven surge is the residual
# waterlevel − prediction (`write_residuals = true` in `[output_settings]`),
# which serves as the target of a surge model.

"""
    AbstractVolumeModel <: AbstractFluxModel

Abstract supertype for lake-volume models: models that predict the slow
lake-volume signal at the output stations, analogous to the tide models.  The
residual `waterlevel − prediction` is the wind-driven surge.

The following settings are populated automatically by `train_model!` on first
call: `"out_names"`, `"out_lons"`, `"out_lats"`, `"out_quantity"`.

## Input convention

- `input["waterlevel"]` — waterlevel at the output stations.  Like the tide
  models, it provides the times and station metadata; whether its values are
  used is model-specific.  Further input keys (e.g. a meerpeil series,
  discharges) are model-specific.
- `target["waterlevel"]` — observed/modelled waterlevel (training only).

## Shared implementations

- [`_volume_reference`](@ref) / [`_alloc_volume_output`](@ref) — helpers for the
  per-model `preprocess`.
- train-form `preprocess(m, input, target)` — `y = target values`, no lag window.
- `postprocess!` — writes the 2-D `(nstations, ntimes)` output into `output["waterlevel"]`.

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
# Shared helpers — station/time reference + output allocation
# ──────────────────────────────────────────────────────────────────────────────

"""
    _volume_reference(model::AbstractVolumeModel, input::Dict{String, TimeSeries})
        -> TimeSeries

Return `input["waterlevel"]`, reordered to `settings["out_names"]` when present.
Provides the times and station metadata of the output.
"""
function _volume_reference(model::AbstractVolumeModel, input::Dict{String, TimeSeries})
    settings = get_settings(model)
    ts = input["waterlevel"]
    if haskey(settings, "out_names")
        ts = _check_and_align_locations(ts, settings["out_names"], "input[\"waterlevel\"]")
    end
    return ts
end

"""
    _alloc_volume_output(model::AbstractVolumeModel, ts::TimeSeries)
        -> Dict{String, TimeSeries}

Allocate the zero-initialised `Dict("waterlevel" => ts_out)` output container with
the times, station names and coordinates of the reference series `ts`.
"""
function _alloc_volume_output(model::AbstractVolumeModel, ts::TimeSeries)
    settings = get_settings(model)
    out_ts = TimeSeries(
        zeros(Float32, length(get_names(ts)), length(get_times(ts))),
        get_times(ts),
        get_names(ts),
        Float64.(get_longitudes(ts)),
        Float64.(get_latitudes(ts)),
        get(settings, "out_quantity", "waterlevel"),
        string(typeof(model)),
    )
    return Dict{String, TimeSeries}("waterlevel" => out_ts)
end

# ──────────────────────────────────────────────────────────────────────────────
# train-form preprocess / postprocess! — shared across all volume models
# ──────────────────────────────────────────────────────────────────────────────

"""
    preprocess(model::AbstractVolumeModel, input, target) -> (Tuple, Matrix)

Train-form preprocess: build the input tuple (reusing the per-model 2-arg form)
and the target `y = get_values(target["waterlevel"])` of shape `(nstations, ntimes)`.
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
`output["waterlevel"]` in-place.
"""
function postprocess!(output::Dict{String, TimeSeries}, model::AbstractVolumeModel,
                      y::AbstractMatrix)
    output["waterlevel"].values .= y
end
