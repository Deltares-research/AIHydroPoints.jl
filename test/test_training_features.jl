using Test
using AIHydroPoints
using Dates

# Minimal LinearSurgeModel fixtures (self-contained).
function _ft_ts(values::Matrix{Float32}, quantity::String)
    nstations, ntimes = size(values)
    times = DateTime(2020, 1, 1) .+ Hour.(0:ntimes-1)
    names = ["s$i" for i in 1:nstations]
    lons  = Float64.(1:nstations)
    lats  = Float64.(51 .+ (1:nstations))
    return TimeSeries(values, times, names, lons, lats, quantity, "test")
end

_ft_input(; nwind=3, ntimes=60) = Dict{String,TimeSeries}(
    "stress_x" => _ft_ts(randn(Float32, nwind, ntimes), "stress_x"),
    "stress_y" => _ft_ts(randn(Float32, nwind, ntimes), "stress_y"),
    "pressure" => _ft_ts(ones(Float32, nwind, ntimes) .* 1.0f5, "pressure"),
)

_ft_target(; nstations=2, ntimes=60) =
    Dict{String,TimeSeries}("surge" => _ft_ts(randn(Float32, nstations, ntimes), "surge"))

_ft_model(; nstations=2, nwind=3, nlags=4) = LinearSurgeModel(Dict{String,Any}(
    "nlocations_output" => nstations, "nlocations_input" => nwind, "nlags" => nlags))

@testset "weight_decay active (+ LR decay on OptimiserChain)" begin
    input, target = _ft_input(), _ft_target()
    # weight_decay > 0 wraps Adam in OptimiserChain; lr_decay exercises adjust!
    # on that chain (the main API risk).
    ts = TrainingSettings(nepochs=4, batch_size=16, learning_rate=1.0e-2,
                          weight_decay=1.0e-2, lr_decay_factor=0.5, lr_decay_epochs=2)
    tl, _ = train_model!(_ft_model(), ts, input, target)
    @test length(tl) == 4
    @test all(isfinite, tl)
end

@testset "input_noise_std active" begin
    input, target = _ft_input(), _ft_target()
    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1.0e-3,
                          input_noise_std=0.1)
    tl, _ = train_model!(_ft_model(), ts, input, target)
    @test length(tl) == 3
    @test all(isfinite, tl)
end

@testset "early stopping halts before nepochs" begin
    input, target = _ft_input(ntimes=80), _ft_target(ntimes=80)
    # Random target is unlearnable → val RMSE plateaus → short patience stops early.
    ts = TrainingSettings(nepochs=200, batch_size=16, learning_rate=5.0e-3,
                          validation_split=0.3, early_stopping_epochs=3)
    tl, vl = train_model!(_ft_model(), ts, input, target)
    @test length(tl) == length(vl)
    @test length(tl) < 200
end

@testset "early stopping disabled with nothing runs full nepochs" begin
    input, target = _ft_input(ntimes=80), _ft_target(ntimes=80)
    ts = TrainingSettings(nepochs=8, batch_size=16, learning_rate=1.0e-3,
                          validation_split=0.3, early_stopping_epochs=nothing)
    tl, _ = train_model!(_ft_model(), ts, input, target)
    @test length(tl) == 8
end

@testset "train_model! returns best-epoch weights, not final-epoch (task 17)" begin
    model_dir = joinpath(temp_dir, "train_model_best_epoch_test")
    mkpath(model_dir)
    input, target = _ft_input(ntimes=80), _ft_target(ntimes=80)
    model = LinearSurgeModel(Dict{String,Any}(
        "nlocations_output" => 2, "nlocations_input" => 3, "nlags" => 4,
        "model_dir" => model_dir))
    # Random target is unlearnable, so val RMSE wanders rather than converging
    # monotonically -- a realistic case where final != best.
    ts = TrainingSettings(nepochs=30, batch_size=16, learning_rate=5.0e-3,
                          validation_split=0.3, early_stopping_epochs=nothing)
    train_model!(model, ts, input, target)

    best_path = joinpath(model_dir, "params_best.jld2")
    @test isfile(best_path)
    # The model handle train_model! mutated in place must already match
    # params_best.jld2 -- reloading it independently should be a no-op.
    returned_weight = copy(get_flux_model(model)[2].weight)
    load_params!(model, best_path)
    @test get_flux_model(model)[2].weight ≈ returned_weight
end

@testset "train_model! without model_dir still returns final-epoch (no best to reload)" begin
    input, target = _ft_input(), _ft_target()
    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1.0e-3,
                          validation_split=0.3)
    # No model_dir in settings -> no params_best.jld2 is ever written, so
    # train_model! has nothing to reload and must not error.
    tl, vl = train_model!(_ft_model(), ts, input, target)
    @test length(tl) == 3
    @test length(vl) == 3
end

# ── events ────────────────────────────────────────────────────────────────────

@testset "_split_validation_events holds out the last whole events" begin
    split = AIHydroPoints._split_validation_events
    ins  = [_ft_input(ntimes=20 + i) for i in 1:4]
    tgs  = [_ft_target(ntimes=20 + i) for i in 1:4]

    tr_in, tr_tg, va_in, va_tg = split(ins, tgs, 0.25)
    @test length(tr_in) == 3 && length(va_in) == 1
    @test tr_in == ins[1:3] && va_in == ins[4:4]
    @test tr_tg == tgs[1:3] && va_tg == tgs[4:4]

    # ceil: 0.3 * 4 = 1.2 -> 2 validation events
    _, _, va_in, _ = split(ins, tgs, 0.3)
    @test length(va_in) == 2
    # a tiny fraction still holds out one event; a huge one keeps one training event
    _, _, va_in, _ = split(ins, tgs, 0.01)
    @test length(va_in) == 1
    tr_in, _, va_in, _ = split(ins, tgs, 1.0)
    @test length(tr_in) == 1 && length(va_in) == 3

    # nothing to split: frac 0, a single event, or a plain series
    for (i, t, f) in ((ins, tgs, 0.0), (ins[1:1], tgs[1:1], 0.5))
        r = split(i, t, f)
        @test r[1] === i && r[2] === t && isnothing(r[3]) && isnothing(r[4])
    end
    d_in, d_tg = _ft_input(), _ft_target()
    r = split(d_in, d_tg, 0.5)
    @test r[1] === d_in && r[2] === d_tg && isnothing(r[3]) && isnothing(r[4])

    @test_throws ErrorException split(ins, tgs[1:3], 0.25)
end

@testset "train_model! on events: validation_split holds out whole events" begin
    # Three equal events; the target of event 2 is NaN. With validation_split = 0.5
    # events 2 and 3 are validation, so training only sees event 1 and stays finite
    # while validation is NaN. A split of the concatenated samples would instead put
    # half of the NaN event into training.
    n = 30
    ins = [_ft_input(ntimes=n) for _ in 1:3]
    tgs = [_ft_target(ntimes=n) for _ in 1:3]
    tgs[2]["surge"].values .= NaN32
    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1.0e-3,
                          validation_split=0.5, early_stopping_epochs=nothing)
    tl, vl = train_model!(_ft_model(), ts, ins, tgs)
    @test length(tl) == 3
    @test all(isfinite, tl)
    @test length(vl) == 3
    @test all(isnan, vl)
end

@testset "train_model! on events: explicit validation events take priority" begin
    ins = [_ft_input(ntimes=40), _ft_input(ntimes=30)]
    tgs = [_ft_target(ntimes=40), _ft_target(ntimes=30)]
    val_in, val_tg = [_ft_input(ntimes=25)], [_ft_target(ntimes=25)]
    # validation_split would hold out event 2, but explicit validation data wins:
    # a NaN second training event then shows up in the training loss, not validation
    tgs[2]["surge"].values .= NaN32
    ts = TrainingSettings(nepochs=2, batch_size=16, learning_rate=1.0e-3,
                          validation_split=0.5, early_stopping_epochs=nothing)
    tl, vl = train_model!(_ft_model(), ts, ins, tgs; val_input=val_in, val_target=val_tg)
    @test length(vl) == 2
    @test all(isnan, tl)
end

@testset "train_model! on events: single event, no validation, mixed with Dict validation" begin
    ts = TrainingSettings(nepochs=2, batch_size=16, learning_rate=1.0e-3,
                          validation_split=0.3, early_stopping_epochs=nothing)
    # one event: falls back to the sample-tail split
    tl, vl = train_model!(_ft_model(), ts, [_ft_input(ntimes=60)], [_ft_target(ntimes=60)])
    @test length(tl) == 2 && length(vl) == 2

    # no validation at all
    ts0 = TrainingSettings(nepochs=2, batch_size=16, learning_rate=1.0e-3)
    tl, vl = train_model!(_ft_model(), ts0, [_ft_input(), _ft_input(ntimes=40)],
                          [_ft_target(), _ft_target(ntimes=40)])
    @test length(tl) == 2 && isempty(vl)

    # training events with a continuous validation series
    tl, vl = train_model!(_ft_model(), ts0, [_ft_input(), _ft_input(ntimes=40)],
                          [_ft_target(), _ft_target(ntimes=40)];
                          val_input=_ft_input(ntimes=50), val_target=_ft_target(ntimes=50))
    @test length(vl) == 2
end
