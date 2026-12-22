# abstract_flux_model.jl
#
# Defines two types:
#
#   AbstractFluxModel <: AbstractModel   — abstract; implements predict,
#       save_params, load_params! once, in terms of get_flux_model and the
#       three customisation points preprocess / forward / postprocess!.
#
#   MyFluxModel <: AbstractFluxModel     — concrete; holds a Flux chain and a
#       settings dict.  Concrete domain models (TideModel, SurgeModel, …) are
#       constructed as MyFluxModel values, with domain-specific preprocess /
#       forward / postprocess! methods dispatching on the model type.

using CSV
using DataFrames
using Flux
using JLD2
using Statistics: mean
using Printf: @sprintf
using ProgressMeter: Progress, next!
using hatyan_core: constituent_list

# ──────────────────────────────────────────────────────────────────────────────
# AbstractFluxModel
# ──────────────────────────────────────────────────────────────────────────────

"""
    AbstractFluxModel <: AbstractModel

Abstract supertype for all Flux.jl-based AI-Hydro forecast models.

Sits between `AbstractModel` and concrete model types, implementing the generic
Flux machinery (`predict`, `save_params`, `load_params!`) once while leaving
data mapping and network architecture as customisation points.

```
AbstractModel
    └── AbstractFluxModel   — implements predict, save_params, load_params!
            └── MyFluxModel — imaginary concrete struct: Flux chain + settings dict;
                              domain models are MyFluxModel values with
                              domain-specific preprocess / forward / postprocess
```

## Tensor layout

Each model owns its own tensor layout. The only contract enforced at this
level is the *shape of the containers* exchanged between the customisation
points, not the internal axis arrangement:

- `preprocess` returns `(x, output)` where `x` is a **tuple of tensors** — a
  1-tuple for single-input models (`LinearSurgeModel`, `ConvSurgeModel`), an
  N-tuple for multi-input models (`AttentionSurgeModel`, wave, interaction).
  Each model arranges its tensor(s) in the layout its Flux layers actually
  need; there is no shared "canonical" input layout.
- `forward` returns a 2-D array `(locations, time)` — predictions per location
  per batch-time step.

`time` (batch-time) is always the **last** axis of every tensor in `x` and of
the `forward` output, so it acts as the batch dimension: the whole time series
is processed in a single pass, and `Flux.DataLoader((x, y))` batches every
tensor along that axis consistently (nested tuples are batched element-wise).

## Interface implemented at this level

`predict`, `save_params`, and `load_params!` are provided here and are inherited
by all subtypes without modification.

## Required customisation points

| Method | Signature | Purpose |
|---|---|---|
| `preprocess`    | `(m::M, input::Dict{String,TimeSeries}) -> (Tuple, Dict{String,TimeSeries})` | Build input tensor(s) as a tuple and pre-allocate output |
| `forward`       | `(m::M, x::Tuple) -> Array{Float32,2}` | Run Flux forward pass; return `(locations, time)` |
| `postprocess!`  | `(output::Dict{String,TimeSeries}, m::M, y::AbstractMatrix)` | Fill pre-allocated output in-place from 2-D `y` |
| `get_flux_model`| `(m::M) -> <Flux model>` | Return the underlying Flux model |
| `get_settings`  | `(m::M) -> Dict{String,Any}` | Return model settings |
"""
abstract type AbstractFluxModel <: AbstractModel end

# ──────────────────────────────────────────────────────────────────────────────
# predict — implemented once for all AbstractFluxModel subtypes
# ──────────────────────────────────────────────────────────────────────────────

"""
    predict(model::AbstractFluxModel, input::Dict{String, TimeSeries})
        -> Dict{String, TimeSeries}

Run inference by chaining `preprocess → forward → postprocess!`.

`preprocess` returns both the input `x` (a tuple of tensors, each with batch-time
as its last axis) and a pre-allocated output `Dict{String, TimeSeries}` with the
correct metadata (times, station names, coordinates) and zero-initialised values.
`forward` runs the Flux model and returns a 2-D `(locations, time)` array.
`postprocess!` fills the pre-allocated output values in-place.
"""
function predict(model::AbstractFluxModel, input::Dict{String, TimeSeries})
    x, output = preprocess(model, input)
    y = forward(model, x)
    postprocess!(output, model, y)
    return output
end

# ──────────────────────────────────────────────────────────────────────────────
# Events — a dataset of several separate periods
# ──────────────────────────────────────────────────────────────────────────────

# `_EventData` (a vector of per-event dicts) is defined in data_loading.jl.

# Either one continuous series dict or a vector of event dicts.
const _SeriesData = Union{Dict{String, TimeSeries}, _EventData}

# The first series dict of `data`: itself for a single series, event 1 for events.
_first_event(data::Dict{String, TimeSeries}) = data
_first_event(data::_EventData) = first(data)

"""
    _event_ntimes(event::Dict{String, TimeSeries}) -> Int

Number of time steps of an event (all its series share one time axis).
"""
_event_ntimes(event::Dict{String, TimeSeries}) = length(get_times(first(values(event))))

"""
    _event_min_ntimes(model::AbstractFluxModel) -> Int

Fewest time steps an event needs to yield at least one sample: `nlags` for the
lag-window models, 1 for models without a `"nlags"` setting (e.g. tide models).
"""
_event_min_ntimes(model::AbstractFluxModel) = get(get_settings(model), "nlags", 1)

"""
    predict(model::AbstractFluxModel, events::Vector{<:Dict{String, TimeSeries}})
        -> Vector{Dict{String, TimeSeries}}

Event form of `predict`: run the single-series `predict` on every event and return
the outputs in the same order.  Windows are built inside each event, so none can
cross an event boundary.  An event too short to give a sample (fewer than
`nlags` time steps) is an error, so that the result stays aligned with `events`.
"""
function predict(model::AbstractFluxModel, events::_EventData)
    _check_event_ntimes(model, events)
    return [predict(model, event) for event in events]
end

# Error unless every event has enough time steps for at least one sample.
function _check_event_ntimes(model::AbstractFluxModel, events::_EventData)
    nmin = _event_min_ntimes(model)
    for (i, event) in enumerate(events)
        _event_ntimes(event) >= nmin || error(
            "predict: event $i has $(_event_ntimes(event)) time steps, fewer than the " *
            "$nmin needed for one sample.")
    end
    return nothing
end

# ──────────────────────────────────────────────────────────────────────────────
# train_model! — one generic loop for all AbstractFluxModel families
# ──────────────────────────────────────────────────────────────────────────────

"""
    _take_last_dim(x::Tuple, idx) -> Tuple

Slice every tensor in `x` along its last (batch-time / sample) axis at indices
`idx`, returning a new tuple of materialised arrays.  Used to split a
preprocessed input tuple into train/validation portions.
"""
_take_last_dim(x::Tuple, idx) = map(a -> copy(selectdim(a, ndims(a), idx)), x)

"""
    preprocess(model, input, target) -> (x::Tuple, y)

Training-time form of `preprocess`: build the input tuple `x` **and** the target
matrix `y` already in the model's flux-output space (2-D, batch/sample as the
last axis).  This is the per-family seam the generic `train_model!` relies on;
each concrete family implements it.  Any train-time fitting (e.g. Z-score
statistics) is done here and stored in the model settings so that inference and
the validation split reuse the same values.
"""
function preprocess(model::AbstractFluxModel, input::Dict{String, TimeSeries},
                    target::Dict{String, TimeSeries})
    error("train-form preprocess(model, input, target) not implemented for $(typeof(model))")
end

"""
    _check_event_series(events, role)

Error unless every event has the same variables and the same location names (in the
same order) as event 1.  `load_data` already guarantees this; the check protects
callers that build the event vectors themselves.
"""
function _check_event_series(events::_EventData, role::AbstractString)
    ref = first(events)
    for (i, event) in enumerate(events)
        Set(keys(event)) == Set(keys(ref)) || error(
            "preprocess: $role event $i has variables $(sort(collect(keys(event)))) " *
            "but event 1 has $(sort(collect(keys(ref)))).")
        for (k, ts) in event
            problem = _location_mismatch(ts, ref[k])
            isnothing(problem) || error(
                "preprocess: $role variable \"$k\" of event $i has different locations " *
                "than event 1: $problem. " * _EVENT_LOCATIONS_HINT)
        end
    end
    return nothing
end

"""
    _cat_last(parts) -> Array or Tuple

Concatenate per-event preprocess results along the last (batch-time / sample) axis.
`parts` is a vector of arrays, or of equally long tuples of arrays (recursing into
nested tuples, like the input tuple `x`).
"""
_cat_last(parts::AbstractVector{<:AbstractArray}) = cat(parts...; dims=ndims(first(parts)))
_cat_last(parts::AbstractVector{<:Tuple}) =
    ntuple(i -> _cat_last([p[i] for p in parts]), length(first(parts)))

"""
    preprocess(model, inputs::Vector{<:Dict{String, TimeSeries}},
               targets::Vector{<:Dict{String, TimeSeries}}) -> (x::Tuple, y)

Event form of the train-form `preprocess`: run the single-series train-form
`preprocess` on every event and concatenate the samples along the last axis of
every tensor in `x` and of `y`.  Samples are independent (each lag window is built
inside one event), so events of different lengths need no padding and no window
crosses an event boundary.

An event with fewer time steps than the model needs for one sample (`nlags`) is
skipped with a warning; it is an error if no event remains.

Any train-time fitted state (e.g. Z-score statistics, stored in the model settings
by the first call) is currently fitted on the first event only.
"""
function preprocess(model::AbstractFluxModel, inputs::_EventData, targets::_EventData)
    length(inputs) == length(targets) || error(
        "preprocess: got $(length(inputs)) input events but $(length(targets)) target events.")
    isempty(inputs) && error("preprocess: no events given.")
    _check_event_series(inputs,  "input")
    _check_event_series(targets, "target")
    nmin  = _event_min_ntimes(model)
    parts = Tuple[]
    for (i, (input, target)) in enumerate(zip(inputs, targets))
        if _event_ntimes(input) < nmin
            @warn "preprocess: skipping event $i, it has $(_event_ntimes(input)) time " *
                  "steps, fewer than the $nmin needed for one sample."
            continue
        end
        push!(parts, preprocess(model, input, target))
    end
    isempty(parts) && error("preprocess: no event has the $nmin time steps needed for one sample.")
    x = _cat_last([p[1] for p in parts])
    y = _cat_last([p[2] for p in parts])
    return x, y
end

"""
    _split_validation_events(input, target, frac)
        -> (train_input, train_target, val_input, val_target)

Hold out validation data **by event**, before preprocessing: the last
`ceil(frac * nevents)` events (at least one, always leaving at least one training
event) become the validation set.  Splitting after preprocessing would cut an event
in two and, because neighbouring lag windows overlap, leak training samples into
validation.

For a single series, for `frac <= 0`, or for a single event, nothing is split and
`val_input`/`val_target` are `nothing`; `train_model!` then falls back to holding out
the tail of the samples.
"""
_split_validation_events(input::Dict{String, TimeSeries}, target::Dict{String, TimeSeries},
                         frac::Real) = (input, target, nothing, nothing)

function _split_validation_events(input::_EventData, target::_EventData, frac::Real)
    length(input) == length(target) || error(
        "train_model!: got $(length(input)) input events but $(length(target)) target events.")
    n = length(input)
    (frac <= 0 || n < 2) && return (input, target, nothing, nothing)
    n_val   = clamp(ceil(Int, frac * n), 1, n - 1)
    n_train = n - n_val
    return (input[1:n_train], target[1:n_train], input[n_train+1:end], target[n_train+1:end])
end

"""
    train_model!(model::AbstractFluxModel, train_settings::TrainingSettings,
                 input::Dict{String, TimeSeries}, target::Dict{String, TimeSeries};
                 val_input=nothing, val_target=nothing)
        -> (Vector{Float32}, Vector{Float32})

Single generic training loop shared by **every** model family.  Minibatch Adam
over `Flux.DataLoader((x, y))`, where `x` is the input tuple from the train-form
`preprocess(model, input, target)` and the flux model is called uniformly as
`m(x)`.  Handles per-epoch train/val RMSE, `params_best.jld2` on best val,
epoch checkpoints, and learning-rate decay.

Regularisation / early stopping (all opt-in via `train_settings`):
- `weight_decay > 0` wraps Adam in `OptimiserChain(WeightDecay, Adam)`.
- `input_noise_std > 0` adds Gaussian noise to every input tensor per batch.
- `early_stopping_epochs` halts once validation RMSE has not improved for that
  many consecutive epochs (requires validation data; `nothing` disables).

Validation: if `val_input`/`val_target` are given they are preprocessed directly
(and take priority over `validation_split`); otherwise the last
`validation_split` fraction of the last axis is held out via `_take_last_dim`.

On first call, `"out_names"`, `"out_lons"`, `"out_lats"`, and `"out_quantity"`
are populated from the first `TimeSeries` in `target`.  Returns
`(train_losses, val_losses)` per epoch; `val_losses` is empty when there is no
validation data.

If validation data is present and a `model_dir` checkpoint directory is
configured, `model` is reloaded from `params_best.jld2` before returning, so
it (and the caller's handle to it) end up holding the best-validation-epoch
weights rather than whatever the final epoch happened to be — the two can
differ substantially when training doesn't converge monotonically. With no
validation data, or no `model_dir`, there is no persisted "best" to reload
and `model` is left at its final-epoch state, as before.

For several separate periods use the event form (vectors of dicts), see
`train_model!(model, train_settings, inputs::Vector, targets::Vector)`.
"""
function train_model!(model::AbstractFluxModel, train_settings::TrainingSettings,
                      input::Dict{String, TimeSeries}, target::Dict{String, TimeSeries};
                      val_input::Union{_SeriesData,Nothing}  = nothing,
                      val_target::Union{_SeriesData,Nothing} = nothing)
    return _train_model!(model, train_settings, input, target, val_input, val_target)
end

"""
    train_model!(model::AbstractFluxModel, train_settings::TrainingSettings,
                 inputs::Vector{<:Dict{String, TimeSeries}},
                 targets::Vector{<:Dict{String, TimeSeries}};
                 val_input=nothing, val_target=nothing)
        -> (Vector{Float32}, Vector{Float32})

Event form of `train_model!` (one `Dict{String, TimeSeries}` per event, see
`load_data`).  The samples of all events are concatenated for training, see the
event form of `preprocess`.

With `validation_split > 0` and no explicit `val_input`/`val_target`, whole events
are held out for validation (the last `ceil(validation_split * nevents)`, see
`_split_validation_events`) before preprocessing, instead of the tail of the samples.
With a single event it falls back to the sample tail.  Explicit validation data (a
dict or a vector of events) takes priority.  Everything else works as for a single
series; the output metadata comes from the first event.
"""
function train_model!(model::AbstractFluxModel, train_settings::TrainingSettings,
                      input::_EventData, target::_EventData;
                      val_input::Union{_SeriesData,Nothing}  = nothing,
                      val_target::Union{_SeriesData,Nothing} = nothing)
    return _train_model!(model, train_settings, input, target, val_input, val_target)
end

# Shared implementation of both `train_model!` forms (single series and events).
function _train_model!(model::AbstractFluxModel, train_settings::TrainingSettings,
                       input::_SeriesData, target::_SeriesData,
                       val_input::Union{_SeriesData,Nothing},
                       val_target::Union{_SeriesData,Nothing})

    settings = get_settings(model)

    # Populate output metadata from target if not yet present
    if !haskey(settings, "out_names")
        ts_ref = first(values(_first_event(target)))
        settings["out_names"]    = get_names(ts_ref)
        settings["out_lons"]     = Float64.(get_longitudes(ts_ref))
        settings["out_lats"]     = Float64.(get_latitudes(ts_ref))
        settings["out_quantity"] = get_quantity(ts_ref)
    end

    # Events: hold out whole events for validation BEFORE preprocessing (no-op for a
    # single series or when explicit validation data is given).
    if isnothing(val_input)
        input, target, val_input, val_target =
            _split_validation_events(input, target, train_settings.validation_split)
    end

    # Build train tensors (per-family train-form preprocess). y is 2-D with the
    # batch/sample axis last; x is the input tuple sharing that last axis.
    x_full, y_full = preprocess(model, input, target)

    # Validation: explicit data takes priority over the fraction split. The val
    # preprocess runs AFTER the train one, so any fitted stats (Z-score) are
    # already stored and reused.
    if !isnothing(val_input)
        x_val, y_val = preprocess(model, val_input, val_target)
        x, y         = x_full, y_full
        has_val      = true
    else
        nfull   = size(y_full, ndims(y_full))
        n_val   = round(Int, train_settings.validation_split * nfull)
        has_val = n_val > 0
        if has_val
            n_train = nfull - n_val
            x       = _take_last_dim(x_full, 1:n_train)
            y       = y_full[:, 1:n_train]
            x_val   = _take_last_dim(x_full, n_train+1:nfull)
            y_val   = y_full[:, n_train+1:end]
        else
            x, y  = x_full, y_full
            x_val = y_val = nothing
        end
    end

    flux_model = get_flux_model(model)
    # Weight decay (L2) is opt-in: wrap Adam in an OptimiserChain only when the
    # coefficient is > 0, otherwise use bare Adam (unchanged behaviour).
    base_opt   = Adam(train_settings.learning_rate)
    opt_rule   = train_settings.weight_decay > 0 ?
                 Flux.Optimisers.OptimiserChain(
                     Flux.Optimisers.WeightDecay(train_settings.weight_decay), base_opt) :
                 base_opt
    opt_state  = Flux.setup(opt_rule, flux_model)
    current_lr = Float64(train_settings.learning_rate)
    noise_std  = Float64(train_settings.input_noise_std)
    # DataLoader batches the nested tuple ((x1,…,xN), y) element-wise along the
    # last axis, yielding (xb::Tuple, yb) each iteration. Flux model is called as
    # m(xb) — every flux model is callable on its input tuple.
    loader = Flux.DataLoader((x, y); batchsize=train_settings.batch_size, shuffle=true)

    checkpoint_dir = get(settings, "model_dir", nothing)

    # Remove any losses.csv left over from a previous run in this model_dir
    # before training starts. Otherwise an external poller reading the file
    # (see pybridge/mlflow_train.py) can pick up stale rows from the last
    # run before this call's first epoch overwrites them — and if this run
    # ends up shorter than the previous one, its own rows never get seen.
    if !isnothing(checkpoint_dir)
        rm(joinpath(checkpoint_dir, "losses.csv"); force=true)
    end

    train_losses  = Float32[]
    val_losses    = Float32[]
    showvalues    = Pair{String,String}[]
    progress      = Progress(train_settings.nepochs; desc="Training: ", showspeed=true)
    log_every     = max(1, train_settings.nepochs ÷ 10)
    best_val_rmse        = Inf32
    best_epoch           = 0
    epochs_since_improve = 0

    for epoch in 1:train_settings.nepochs
        for (xb, yb) in loader
            # Input-noise augmentation (opt-in): perturb every input tensor with
            # Gaussian noise of std `noise_std`. `xb` is the batched input tuple.
            xin = noise_std > 0 ?
                  map(a -> a .+ eltype(a)(noise_std) .* randn(eltype(a), size(a)), xb) : xb
            _, grads = Flux.withgradient(flux_model) do m
                Flux.mse(m(xin), yb)
            end
            Flux.update!(opt_state, flux_model, grads[1])
        end

        train_rmse = sqrt(Flux.mse(flux_model(x), y))
        push!(train_losses, train_rmse)

        empty!(showvalues)
        push!(showvalues, "train RMSE" => @sprintf("%.4f", train_rmse))
        if has_val
            val_rmse = sqrt(Flux.mse(flux_model(x_val), y_val))
            push!(val_losses, val_rmse)
            push!(showvalues, "val RMSE  " => @sprintf("%.4f", val_rmse))
            if val_rmse < best_val_rmse
                best_val_rmse        = val_rmse
                best_epoch           = epoch
                epochs_since_improve = 0
                if !isnothing(checkpoint_dir)
                    save_params(model, joinpath(checkpoint_dir, "params_best.jld2"); overwrite=true)
                end
            else
                epochs_since_improve += 1
            end
        end

        # Rewrite losses.csv from the in-memory loss history every epoch
        # (rather than appending), so it's always a complete, consistent
        # file for an external poller to read — no open file handle to
        # manage across the loop, and nothing to clean up if training is
        # interrupted (e.g. by early stopping's `break` below).
        if !isnothing(checkpoint_dir)
            CSV.write(joinpath(checkpoint_dir, "losses.csv"),
                      DataFrame(epoch      = 1:length(train_losses),
                                train_rmse = round.(train_losses; digits=6),
                                val_rmse   = has_val ? round.(val_losses; digits=6) : missing))
        end

        next!(progress; showvalues)

        if !isnothing(checkpoint_dir) && !isnothing(train_settings.checkpoints) &&
                epoch in train_settings.checkpoints
            save_params(model, joinpath(checkpoint_dir, "params_epoch_$(epoch).jld2"); overwrite=true)
        end

        if epoch % log_every == 0 || epoch == train_settings.nepochs
            msg = @sprintf("epoch %d/%d  train RMSE: %.4f", epoch, train_settings.nepochs, train_rmse)
            has_val && (msg *= @sprintf("  val RMSE: %.4f", val_losses[end]))
            @info msg
        end

        if !isnothing(train_settings.lr_decay_factor) &&
                !isnothing(train_settings.lr_decay_epochs) &&
                epoch % train_settings.lr_decay_epochs == 0
            current_lr *= train_settings.lr_decay_factor
            Flux.Optimisers.adjust!(opt_state, current_lr)
        end

        # Early stopping: halt when validation RMSE has not improved for
        # `early_stopping_epochs` consecutive epochs (requires validation data;
        # `nothing` disables it).
        if has_val && !isnothing(train_settings.early_stopping_epochs) &&
                epochs_since_improve >= train_settings.early_stopping_epochs
            @info @sprintf("Early stopping at epoch %d/%d: no val improvement for %d epochs.",
                           epoch, train_settings.nepochs, train_settings.early_stopping_epochs)
            break
        end
    end

    # Return the best-validation-epoch weights, not whatever the final epoch
    # happened to be (task 17 / plan.md) -- the two can differ substantially
    # when training doesn't converge monotonically. Only possible when we
    # actually persisted a best checkpoint (has_val + a configured model_dir).
    if has_val && !isnothing(checkpoint_dir)
        best_path = joinpath(checkpoint_dir, "params_best.jld2")
        if isfile(best_path)
            load_params!(model, best_path)
            @info @sprintf("Reloaded best-epoch (%d) weights (val RMSE %.4f) before returning.",
                           best_epoch, best_val_rmse)
        end
    end

    return train_losses, val_losses
end

# ──────────────────────────────────────────────────────────────────────────────
# Location alignment helper
# ──────────────────────────────────────────────────────────────────────────────

"""
    _check_and_align_locations(ts, expected_names, label) -> TimeSeries

Return `ts` with locations reordered to match `expected_names`.

- Extra locations in `ts` are silently dropped.
- If any name in `expected_names` is absent from `ts`, an informative error is thrown.

`label` is included in the error message to identify the source (e.g. `"input[\\"stress_x\\"]"`).
"""
function _check_and_align_locations(ts::TimeSeries,
                                    expected_names::Vector{String},
                                    label::String)
    available   = get_names(ts)
    missing_loc = setdiff(expected_names, available)
    if !isempty(missing_loc)
        error("""$label: expected locations are missing.
  expected : $expected_names
  available: $available
  missing  : $(collect(missing_loc))""")
    end
    return select_locations_by_names(ts, expected_names)
end

# ──────────────────────────────────────────────────────────────────────────────
# save_params / load_params! — implemented once using get_flux_model
# ──────────────────────────────────────────────────────────────────────────────

"""
    save_params(model::AbstractFluxModel, file::String; overwrite::Bool=false)

Serialise trained Flux weights to `file` (JLD2 format) via `Flux.state`.
Settings are **not** included; retrieve them with `get_settings`.

Throws an error if the parent directory does not exist, or if the file already
exists and `overwrite` is `false`.
"""
function save_params(model::AbstractFluxModel, file::String; overwrite::Bool=false)
    isdir(dirname(file)) || error("directory does not exist: $(dirname(file))")
    !overwrite && isfile(file) && error("file already exists (use overwrite=true): $file")
    flux_model = get_flux_model(model)
    jldsave(file; model_state = Flux.state(flux_model))
end

"""
    load_params!(model::AbstractFluxModel, file::String)

Load trained weights from `file` into `model` in-place via `Flux.loadmodel!`.
Build the model from its settings first so the architecture matches the file.
"""
function load_params!(model::AbstractFluxModel, file::String)
    flux_model = get_flux_model(model)
    model_state = JLD2.load(file, "model_state")
    Flux.loadmodel!(flux_model, model_state)
    return model
end

# ──────────────────────────────────────────────────────────────────────────────
# Customisation-point fallbacks — clear errors for missing implementations
# ──────────────────────────────────────────────────────────────────────────────

"""
    preprocess(model::AbstractFluxModel, input::Dict{String, TimeSeries})
        -> (Tuple, Dict{String, TimeSeries})

Map `input` to model-specific input tensor(s) and a pre-allocated output container.

Returns a tuple `(x, output)` where:
- `x` is a **tuple of tensors** in the layout this model's Flux layers need
  (a 1-tuple for single-input models). Batch-time is the last axis of every
  tensor so `Flux.DataLoader` can batch them consistently.
- `output` is a `Dict{String, TimeSeries}` with the correct output metadata
  (variable names, station names, coordinates, time axis) and zero-initialised
  `values` matrices.  `postprocess!` will fill these in-place.

Responsibilities:
- Select and order input variables and locations.
- Apply input scaling or normalisation.
- Assemble the lagged input window (`time_lag = 1` means no lag).
- Arrange the data into the model's preferred tensor layout(s).
- Allocate the output `TimeSeries` objects with `zeros(Float32, ...)` values.

Must be implemented for each concrete model type.
"""
function preprocess(model::AbstractFluxModel, input::Dict{String, TimeSeries})
    error("preprocess not implemented for $(typeof(model))")
end

"""
    forward(model::AbstractFluxModel, x::Tuple) -> AbstractMatrix

Run the Flux forward pass on the input tuple `x` produced by `preprocess` and
return the model's raw 2-D output.

The flux model is called with the tuple as a **single argument**
(`get_flux_model(model)(x)`) — every flux model in the package is callable on its
input tuple (single-input Dense/Conv chains prepend `only` to unwrap the 1-tuple;
multi-arg models carry a `(m)(x::Tuple) = m(x...)` method). This one generic
definition therefore serves all families; `postprocess!` maps the raw output into
the `Dict{String, TimeSeries}` result.
"""
forward(model::AbstractFluxModel, x::Tuple) = get_flux_model(model)(x)

"""
    postprocess!(output::Dict{String, TimeSeries}, model::AbstractFluxModel,
                 y::AbstractMatrix)

Fill the pre-allocated `output` with values from the 2-D Flux output `y` of
shape `(locations, time)`.

`output` is the dict returned by `preprocess`; its `TimeSeries` values matrices
already have the right shape and can be written to with `.=`.  Apply any inverse
scaling here before writing.

Must be implemented for each concrete model type.
"""
function postprocess!(output::Dict{String, TimeSeries}, model::AbstractFluxModel,
                      y)
    error("postprocess! not implemented for $(typeof(model))")
end

"""
    get_flux_model(model::AbstractFluxModel) -> <Flux model>

Return the underlying Flux chain stored in `model`.  Used by `save_params` and
`load_params!`.

`MyFluxModel` implements this automatically via its `flux_model` field.
Custom subtypes of `AbstractFluxModel` must implement it themselves.
"""
function get_flux_model(model::AbstractFluxModel)
    error("get_flux_model not implemented for $(typeof(model))")
end

# ──────────────────────────────────────────────────────────────────────────────
# FluxModel — concrete struct that domain models use
# ──────────────────────────────────────────────────────────────────────────────

"""
    MyFluxModel

Concrete subtype of `AbstractFluxModel` that wraps any Flux chain together with an inference-time settings dictionary.

Intended as the base concrete type for domain models (`TideModel`, `SurgeModel`,
…).  Domain-specific behaviour is provided by `preprocess`, `forward`, and
`postprocess` methods that dispatch on `MyFluxModel`.

```julia
# Construct
model = MyFluxModel(my_chain, settings)

# Domain-specific methods
preprocess(m::MyFluxModel, input) = ...
forward(m::MyFluxModel, x)        = ...
postprocess(m::MyFluxModel, y)    = ...
```

`get_flux_model` and `get_settings` are already implemented for `MyFluxModel`.
`predict`, `save_params`, and `load_params!` are inherited from
`AbstractFluxModel`.
"""
mutable struct MyFluxModel <: AbstractFluxModel
    flux_model
    settings   :: Dict{String, Any}
end

get_flux_model(m::MyFluxModel) = m.flux_model
get_settings(m::MyFluxModel)   = m.settings

# ──────────────────────────────────────────────────────────────────────────────
# write_outputs — default implementation for all AbstractFluxModel subtypes
# ──────────────────────────────────────────────────────────────────────────────

"""
    _output_units(model, split_data, name, entry) -> Vector{NamedTuple}

The pieces `write_outputs` produces outputs for, as `(label, input, target)`:
a continuous split is one unit labelled `name` (so file names are unchanged); a split
holding events (see `load_data`) is one unit per event, labelled `<name>_<event_id>`
(characters not allowed in file names are replaced by `_`).

Errors for an event split when the entry has a `timerange` or a `residual_path`
(a window or a single file does not make sense across events), or when an event is too
short for the model to predict.
"""
function _output_units(model::AbstractFluxModel, split_data, name::AbstractString,
                       entry::AbstractDict)
    if !(split_data.input isa _EventData)
        return [(label=name, input=split_data.input, target=split_data.target)]
    end
    for key in ("timerange", "residual_path")
        haskey(entry, key) && error(
            "write_outputs: output entry \"$name\" sets \"$key\", which is not supported " *
            "for a split that holds events.")
    end
    _check_event_ntimes(model, split_data.input)
    ids = hasproperty(split_data, :event_ids) ? split_data.event_ids :
          ["event_$i" for i in eachindex(split_data.input)]
    return [(label=replace("$(name)_$(id)", r"[\\/:*?\"<>|\s]" => "_"), input=i, target=t)
            for (id, i, t) in zip(ids, split_data.input, split_data.target)]
end

"""
    _prediction_errors(output, target, timerange) -> Matrix

`observed - predicted` for the first key of `output`, with the target aligned to the
prediction times (and restricted to `timerange` when given).
"""
function _prediction_errors(output::Dict{String, TimeSeries},
                            target::Dict{String, TimeSeries}, timerange)
    out_key  = first(keys(output))
    ts_pred  = output[out_key]
    ts_true  = target[out_key]
    t_start  = get_times(ts_pred)[1]
    t_end    = get_times(ts_pred)[end]
    ts_true  = select_timespan(ts_true, t_start, t_end)
    if !isnothing(timerange)
        ts_pred = select_timespan(ts_pred, timerange[1], timerange[2])
        ts_true = select_timespan(ts_true, timerange[1], timerange[2])
    end
    return get_values(ts_true) .- get_values(ts_pred)
end

"""
    write_outputs(model::AbstractFluxModel, data::Dict, all_settings::Dict)

Generate outputs for all entries in `all_settings["output_settings"]["outputs"]`.
`data` is the dict returned by `load_data`.  Each entry selects a split (and
optionally a `timerange` sub-window) and controls which outputs to produce.

A split that holds events (see `load_data`) is written event by event: every output
helper runs once per event, with the entry label extended to `<name>_<event_id>` in
all file and folder names (see `_output_units`).  `summary.toml` then gets the RMSE
pooled over all events as `rmse_<name>` plus one `rmse_<name>_<event_id>` per event.
A `timerange` or `residual_path` on an entry of an event split is an error.

`all_settings` is the full settings dict so that other sections (e.g.
`model_settings`, `train_settings`) are available for summary logging.

See `docs/output_settings.md` for the full schema and defaults.
"""
function write_outputs(model::AbstractFluxModel, data::Dict, all_settings::Dict)
    output_settings = get(all_settings, "output_settings", Dict{String,Any}())
    save_dir = get_settings(model)["model_dir"]
    outputs  = get(output_settings, "outputs",
                   [Dict{String,Any}("split" => "test")])
    # Format of the residual files, a global setting like `series_format`
    residual_format = get(output_settings, "residual_format", "jld2")
    residual_format in ("netcdf", "jld2", "noos") || error(
        "write_outputs: residual_format = \"$residual_format\". " *
        "Use \"netcdf\", \"jld2\", or \"noos\".")

    for entry in outputs
        split = entry["split"]
        haskey(data, split) || continue

        name      = get(entry, "name",      split)
        timerange = get(entry, "timerange", nothing)
        units     = _output_units(model, data[split], name, entry)

        do_timeseries     = get(entry, "plot_timeseries",     split == "testing")
        do_fft            = get(entry, "plot_fft",            false)
        do_scatter        = get(entry, "plot_scatter",        false)
        do_stats          = get(entry, "write_stats",         split == "testing")
        do_series         = get(entry, "write_series",        false)
        do_tidal_analysis = get(entry, "plot_tidal_analysis", false) &&
                            model isa AbstractTideModel
        do_residuals      = get(entry, "write_residuals",     false)
        residual_path     = get(entry, "residual_path",   nothing)
        scatter_add_fit   = get(entry, "scatter_add_fit",     true)
        scatter_add_qq    = get(entry, "scatter_add_qq",      true)
        plot_stats_val    = get(entry, "plot_stats",          false)
        stats_list        = plot_stats_val === true ? [:rmse, :bias] :
                            plot_stats_val isa AbstractVector ? Symbol.(plot_stats_val) : Symbol[]
        do_stats_map      = !isempty(stats_list)

        if do_timeseries || do_fft || do_scatter || do_stats_map || do_stats ||
                do_series || do_tidal_analysis || do_residuals
          for unit in units
            label  = unit.label
            target = unit.target
            out    = predict(model, unit.input)

            if do_timeseries
                subdir = joinpath(save_dir, "$(label)_timeseries")
                mkpath(subdir)
                _plot_station_series(out, target, subdir;
                                     timerange = timerange)
            end

            if do_fft
                subdir = joinpath(save_dir, "$(label)_fft")
                mkpath(subdir)
                _plot_station_fft(out, target, subdir;
                                  timerange = timerange)
            end

            if do_scatter
                subdir = joinpath(save_dir, "$(label)_scatter")
                mkpath(subdir)
                _plot_station_scatter(out, target, subdir;
                                      timerange = timerange,
                                      add_fit = scatter_add_fit,
                                      add_qq  = scatter_add_qq)
            end

            if do_stats_map
                subdir = joinpath(save_dir, "$(label)_stats")
                mkpath(subdir)
                _plot_station_stats(out, target, subdir;
                                    stats = stats_list, timerange = timerange)
            end

            if do_stats
                _write_station_stats(out, target,
                                     joinpath(save_dir, "stats_$(label).csv");
                                     timerange = timerange)
            end

            if do_series
                fmt = get(output_settings, "series_format", "netcdf")
                _write_station_series(out, target, save_dir, label, fmt;
                                      timerange = timerange)
            end

            if do_residuals
                out_key  = first(keys(out))
                ts_pred  = out[out_key]
                ts_true  = target[out_key]
                t_start  = get_times(ts_pred)[1]
                t_end    = get_times(ts_pred)[end]
                ts_true  = select_timespan(ts_true, t_start, t_end)
                if !isnothing(timerange)
                    ts_pred = select_timespan(ts_pred, timerange[1], timerange[2])
                    ts_true = select_timespan(ts_true, timerange[1], timerange[2])
                end
                resid_vals = get_values(ts_true) .- get_values(ts_pred)
                ts_resid   = TimeSeries(
                    resid_vals,
                    get_times(ts_true),
                    get_names(ts_true),
                    get_longitudes(ts_true),
                    get_latitudes(ts_true),
                    get_quantity(ts_pred) * "_residual",
                    get_source(ts_true),
                )
                if isnothing(residual_path)
                    resid_path = _write_series_file(ts_resid, save_dir, "residual_$(label)",
                                                    residual_format)
                else
                    residual_format == "noos" && error(
                        "write_outputs: \"residual_path\" is a single file and cannot be " *
                        "combined with residual_format = \"noos\".")
                    resid_path = residual_path
                    isfile(resid_path) && rm(resid_path)
                    residual_format == "netcdf" ? write_to_netcdf(ts_resid, resid_path) :
                                                  write_to_jld2(ts_resid, resid_path)
                end
                @info "Residual written to $resid_path"
            end

            if do_tidal_analysis
                subdir = joinpath(save_dir, "$(label)_tidal_analysis")
                mkpath(subdir)
                clist_spec = get(output_settings, "tidal_analysis_constituents", "year")
                clist = clist_spec isa Vector ? clist_spec : constituent_list(clist_spec)
                max_c = get(output_settings, "tidal_analysis_max_constituents", 20)
                _plot_station_tidal_analysis(out, target, subdir;
                                             const_list       = clist,
                                             max_constituents = max_c,
                                             timerange        = timerange)
            end
          end
        end
    end

    if get(output_settings, "write_summary", true)
        settings = get_settings(model)
        summary  = Dict{String,Any}()
        run_info = get(all_settings, "run_info", Dict{String,Any}())
        summary["runid"]          = get(run_info, "runid", "")
        summary["description"]    = get(run_info, "description", "")
        summary["model_name"]     = settings["model_name"]
        summary["out_quantities"] = settings["out_quantities"]
        summary["n_params"]       = sum(length, Flux.trainables(get_flux_model(model)))
        if haskey(output_settings, "train_time_s")
            summary["train_time_s"] = output_settings["train_time_s"]
        end

        for entry in outputs
            split = entry["split"]
            haskey(data, split) || continue
            name      = get(entry, "name", split)
            timerange = get(entry, "timerange", nothing)
            units     = _output_units(model, data[split], name, entry)

            t0   = time()
            outs = [predict(model, unit.input) for unit in units]
            summary["predict_time_$(name)_s"] = round(time() - t0; digits=3)

            # RMSE pooled over all values of all events (one unit for a continuous split)
            all_errors = [_prediction_errors(out, unit.target, timerange)
                          for (unit, out) in zip(units, outs)]
            if length(units) == 1
                summary["rmse_$(name)"] = round(sqrt(mean(abs2, only(all_errors))); digits=6)
            else
                for (unit, errors) in zip(units, all_errors)
                    summary["rmse_$(unit.label)"] = round(sqrt(mean(abs2, errors)); digits=6)
                end
                sumsq = sum(e -> sum(abs2, Float64.(e)), all_errors)
                count = sum(length, all_errors)
                summary["rmse_$(name)"] = round(sqrt(sumsq / count); digits=6)
            end
        end

        toml_write(joinpath(save_dir, "summary.toml"), summary; overwrite=true)
    end

    return nothing
end
