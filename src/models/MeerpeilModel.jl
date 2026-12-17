# MeerpeilModel.jl
#
# Concrete subtype of AbstractVolumeModel that predicts the lake-volume signal as
# the meerpeil (lake-mean water level), the same at every output station.  The
# residual waterlevel − meerpeil is the wind-driven surge.
# Has no trainable parameters, so it overrides train_model! with a fit-evaluation
# only (no optimisation loop).

using Flux
using Printf: @sprintf

"""
    MeerpeilModel <: AbstractVolumeModel

Predicts the lake-volume signal at the output stations as the meerpeil
(lake-mean water level).  The residual `waterlevel − meerpeil`
(`write_residuals = true`) is the wind-driven surge.  Has no trainable parameters.

## Constructor

```julia
model = MeerpeilModel(settings::Dict{String, Any})
```

Optional key in `settings`: `"meerpeil"` (Real) — constant meerpeil fallback.

## Input convention

- `input["waterlevel"]` — provides the times and output stations (values unused).
- `input["meerpeil"]`   — meerpeil series at **one** location, broadcast to all
  stations (optional).  When present it is used in both training and inference,
  so the meerpeil/surge separation is exact; when absent the constant
  `settings["meerpeil"]` is used.

## Tensor layout

`preprocess` returns the 1-tuple `(x_meerpeil,)` with
`x_meerpeil :: Float32 (nstations, ntimes)` — the meerpeil repeated over stations.
The flux model is the parameter-free `Chain(only)`, which unwraps the 1-tuple.
"""
mutable struct MeerpeilModel <: AbstractVolumeModel
    flux_model
    settings :: Dict{String, Any}
end

"""
    MeerpeilModel(settings::Dict{String, Any}) -> MeerpeilModel

Construct a `MeerpeilModel` from `settings`.

Optional key: `"meerpeil"` (Real) — constant meerpeil used when the input has no
`"meerpeil"` series.
"""
function MeerpeilModel(settings::Dict{String, Any})
    if haskey(settings, "meerpeil") && !(settings["meerpeil"] isa Real)
        error("MeerpeilModel: settings[\"meerpeil\"] must be a number, " *
              "got $(repr(settings["meerpeil"]))")
    end
    # `only` unwraps the 1-tuple `(x_meerpeil,)` from preprocess so the flux model
    # is callable uniformly as `chain(x)`; there are no trainable parameters.
    return MeerpeilModel(Chain(only), settings)
end

get_flux_model(m::MeerpeilModel) = m.flux_model
get_settings(m::MeerpeilModel)   = m.settings

# ──────────────────────────────────────────────────────────────────────────────
# Internal helper: meerpeil series or constant
# ──────────────────────────────────────────────────────────────────────────────

"""
    _meerpeil_values(model::MeerpeilModel, input::Dict{String, TimeSeries},
                     times::AbstractVector) -> Matrix{Float32}

Return the meerpeil as a `(1, ntimes)` matrix on `times`.

- If `input` contains `"meerpeil"`: its values are used.  The series must have
  exactly one location and the same times as the waterlevel.
- Otherwise the constant `settings["meerpeil"]` is repeated over `times`.

Errors when neither a series nor a constant is available.
"""
function _meerpeil_values(model::MeerpeilModel, input::Dict{String, TimeSeries},
                          times::AbstractVector)
    if haskey(input, "meerpeil")
        ts = input["meerpeil"]
        nloc = length(get_names(ts))
        nloc == 1 || error(
            "input[\"meerpeil\"] must have exactly one location, got $nloc: $(get_names(ts))")
        get_times(ts) == times || error(
            "input[\"meerpeil\"] times do not match input[\"waterlevel\"] times")
        return Float32.(get_values(ts))
    end
    settings = get_settings(model)
    haskey(settings, "meerpeil") || error(
        "MeerpeilModel: no meerpeil available — provide input[\"meerpeil\"] " *
        "or set the constant model_settings[\"meerpeil\"]")
    return fill(Float32(settings["meerpeil"]), 1, length(times))
end

# ──────────────────────────────────────────────────────────────────────────────
# preprocess
# (train-form preprocess, forward and postprocess! are inherited)
# ──────────────────────────────────────────────────────────────────────────────

"""
    preprocess(model::MeerpeilModel, input::Dict{String, TimeSeries})
        -> (Tuple, Dict{String, TimeSeries})

Returns `((x_meerpeil,), output)` where `x_meerpeil :: Float32 (nstations, ntimes)`
is [`_meerpeil_values`](@ref) repeated over the stations of the reference
[`_volume_reference`](@ref), and `output` comes from [`_alloc_volume_output`](@ref).
"""
function preprocess(model::MeerpeilModel, input::Dict{String, TimeSeries})
    ts        = _volume_reference(model, input)
    nstations = length(get_names(ts))
    mp        = _meerpeil_values(model, input, get_times(ts))   # (1, ntimes)
    x_meerpeil = repeat(mp, nstations, 1)                        # (nstations, ntimes)
    return (x_meerpeil,), _alloc_volume_output(model, ts)
end

# ──────────────────────────────────────────────────────────────────────────────
# train_model! — no optimisation loop (no trainable parameters)
# ──────────────────────────────────────────────────────────────────────────────

"""
    train_model!(model::MeerpeilModel, train_settings::TrainingSettings,
                 input::Dict{String, TimeSeries}, target::Dict{String, TimeSeries};
                 val_input=nothing, val_target=nothing)
        -> (Vector{Float32}, Vector{Float32})

`MeerpeilModel` has no trainable parameters, so there is no optimisation loop.
This populates the output metadata (`"out_names"`, `"out_lons"`, `"out_lats"`,
`"out_quantity"`) from `target` and evaluates the fit, i.e. the RMSE of the
residual `waterlevel − meerpeil` (the surge).

Returns `([train_rmse], [val_rmse])` — one "epoch" each, so the result fits the
loss-plot / summary flow of `train`.  `val_rmse` is computed on
`val_input`/`val_target` if given, otherwise on the last `validation_split`
fraction of the training data; the val vector is empty when there is none.
"""
function train_model!(model::MeerpeilModel, train_settings::TrainingSettings,
                      input::Dict{String, TimeSeries}, target::Dict{String, TimeSeries};
                      val_input::Union{Dict{String,TimeSeries},Nothing}  = nothing,
                      val_target::Union{Dict{String,TimeSeries},Nothing} = nothing)
    _populate_output_metadata!(get_settings(model), target)

    x, y = preprocess(model, input, target)
    rmse(x, y) = Float32(sqrt(Flux.mse(forward(model, x), y)))

    val_losses = Float32[]
    if !isnothing(val_input)
        x_val, y_val = preprocess(model, val_input, val_target)
        push!(val_losses, rmse(x_val, y_val))
        train_losses = Float32[rmse(x, y)]
    else
        nfull = size(y, ndims(y))
        n_val = round(Int, train_settings.validation_split * nfull)
        n_train = nfull - n_val
        train_losses = Float32[rmse(_take_last_dim(x, 1:n_train), y[:, 1:n_train])]
        if n_val > 0
            push!(val_losses, rmse(_take_last_dim(x, n_train+1:nfull), y[:, n_train+1:end]))
        end
    end

    msg = @sprintf("MeerpeilModel (no trainable parameters)  train RMSE: %.4f",
                   train_losses[end])
    isempty(val_losses) || (msg *= @sprintf("  val RMSE: %.4f", val_losses[end]))
    @info msg

    return train_losses, val_losses
end
