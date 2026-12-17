using Test
using AIHydroPoints
using Dates
using Statistics: mean

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

"""Build a minimal TimeSeries (nloc × ntimes) with the given location names."""
function make_volume_ts(values::Matrix{Float32}, quantity::String;
                        names = ["s$i" for i in 1:size(values, 1)])
    nloc, ntimes = size(values)
    times = DateTime(2020, 1, 1) .+ Hour.(0:ntimes-1)
    return TimeSeries(values, times, names, Float64.(1:nloc), Float64.(51 .+ (1:nloc)),
                      quantity, "test")
end

"""Input dict with waterlevel at `nstations` and (optionally) a 1-location meerpeil series."""
function make_meerpeil_input(; nstations=3, ntimes=40, with_series=true)
    input = Dict{String, TimeSeries}(
        "waterlevel" => make_volume_ts(randn(Float32, nstations, ntimes), "waterlevel"))
    if with_series
        input["meerpeil"] = make_volume_ts(randn(Float32, 1, ntimes), "meerpeil";
                                           names=["lake"])
    end
    return input
end

"""Target dict: the waterlevel itself (like the tide models)."""
make_meerpeil_target(input) = Dict{String, TimeSeries}("waterlevel" => input["waterlevel"])

"""Expected surge residual `waterlevel − meerpeil series`."""
expected_surge(input) = get_values(input["waterlevel"]) .- get_values(input["meerpeil"])

# ──────────────────────────────────────────────────────────────────────────────
# Construction
# ──────────────────────────────────────────────────────────────────────────────

@testset "MeerpeilModel construction" begin
    settings = Dict{String, Any}("meerpeil" => -0.2)
    m = MeerpeilModel(settings)
    @test m isa AbstractVolumeModel
    @test m isa AbstractFluxModel
    @test get_settings(m) === settings

    # constant is optional
    @test MeerpeilModel(Dict{String, Any}()) isa MeerpeilModel

    # non-numeric constant is rejected
    err = @test_throws ErrorException MeerpeilModel(Dict{String, Any}("meerpeil" => "-0.2"))
    @test occursin("must be a number", err.value.msg)
end

# ──────────────────────────────────────────────────────────────────────────────
# predict — series vs constant
# ──────────────────────────────────────────────────────────────────────────────

@testset "MeerpeilModel predict" begin
    input = make_meerpeil_input()
    mp = get_values(input["meerpeil"])

    # Series present: used (broadcast to all stations), takes precedence over constant
    m = MeerpeilModel(Dict{String, Any}("meerpeil" => 100.0))
    out = predict(m, input)
    @test collect(keys(out)) == ["waterlevel"]
    @test size(get_values(out["waterlevel"])) == (3, 40)
    @test get_values(out["waterlevel"]) ≈ repeat(mp, 3, 1)
    @test get_times(out["waterlevel"]) == get_times(input["waterlevel"])
    @test get_names(out["waterlevel"]) == get_names(input["waterlevel"])

    # No series: constant is used
    input_const = make_meerpeil_input(with_series=false)
    out_const = predict(m, input_const)
    @test all(get_values(out_const["waterlevel"]) .== 100f0)

    # Neither series nor constant
    m_none = MeerpeilModel(Dict{String, Any}())
    err = @test_throws ErrorException predict(m_none, input_const)
    @test occursin("no meerpeil", err.value.msg)

    # Multi-location meerpeil series is rejected
    bad = make_meerpeil_input()
    bad["meerpeil"] = make_volume_ts(randn(Float32, 2, 40), "meerpeil")
    err = @test_throws ErrorException predict(m, bad)
    @test occursin("exactly one location", err.value.msg)
end

@testset "MeerpeilModel output location alignment" begin
    input = make_meerpeil_input(nstations=3)
    m = MeerpeilModel(Dict{String, Any}("out_names" => ["s3", "s1"]))
    out = predict(m, input)
    @test get_names(out["waterlevel"]) == ["s3", "s1"]
    @test size(get_values(out["waterlevel"])) == (2, 40)
end

# ──────────────────────────────────────────────────────────────────────────────
# train_model! — no optimisation loop, fit evaluation only
# ──────────────────────────────────────────────────────────────────────────────

@testset "MeerpeilModel train_model!" begin
    input  = make_meerpeil_input()
    target = make_meerpeil_target(input)
    surge  = expected_surge(input)

    m = MeerpeilModel(Dict{String, Any}())
    train_losses, val_losses = train_model!(m, TrainingSettings(nepochs=5), input, target)

    @test m.settings["out_names"] == get_names(target["waterlevel"])
    @test m.settings["out_quantity"] == "waterlevel"
    @test length(train_losses) == 1          # one evaluation, independent of nepochs
    @test train_losses[1] ≈ sqrt(mean(abs2, surge))   # RMSE of the surge residual
    @test isempty(val_losses)

    # validation_split: last 10 of 40 time steps
    m2 = MeerpeilModel(Dict{String, Any}())
    tl2, val2 = train_model!(m2, TrainingSettings(validation_split=0.25), input, target)
    @test tl2[1]  ≈ sqrt(mean(abs2, surge[:, 1:30]))
    @test val2[1] ≈ sqrt(mean(abs2, surge[:, 31:40]))

    # explicit validation data
    val_input  = make_meerpeil_input()
    val_target = make_meerpeil_target(val_input)
    m3 = MeerpeilModel(Dict{String, Any}())
    _, val3 = train_model!(m3, TrainingSettings(), input, target;
                           val_input=val_input, val_target=val_target)
    @test val3[1] ≈ sqrt(mean(abs2, expected_surge(val_input)))
end

# ──────────────────────────────────────────────────────────────────────────────
# save_params / load_params! and registry
# ──────────────────────────────────────────────────────────────────────────────

@testset "MeerpeilModel save/load params" begin
    m  = MeerpeilModel(Dict{String, Any}("meerpeil" => 0.0))
    fn = joinpath(temp_dir, "meerpeil_params.jld2")
    save_params(m, fn)
    @test isfile(fn)
    @test load_params!(m, fn) === m
end

@testset "MeerpeilModel create_model" begin
    ms = Dict{String, Any}("model_name" => "MeerpeilModel", "meerpeil" => 0.1)
    @test get_model_type(ms) === MeerpeilModel
    @test create_model(ms, Dict{String, TimeSeries}()) isa MeerpeilModel
end

# ──────────────────────────────────────────────────────────────────────────────
# write_outputs — summary without trainable parameters + surge residual
# ──────────────────────────────────────────────────────────────────────────────

@testset "MeerpeilModel write_outputs (surge residual)" begin
    input  = make_meerpeil_input()
    target = make_meerpeil_target(input)
    save_dir = joinpath(temp_dir, "meerpeil_write_outputs")
    mkpath(save_dir)
    m = MeerpeilModel(Dict{String, Any}("model_name" => "MeerpeilModel",
                                        "model_dir" => save_dir,
                                        "out_quantities" => ["waterlevel"]))
    train_model!(m, TrainingSettings(), input, target)

    data = Dict{String, NamedTuple}("training" => (input=input, target=target))
    all_settings = Dict{String, Any}("output_settings" => Dict{String, Any}(
        "outputs" => [Dict{String, Any}("split" => "training", "name" => "lake",
                                        "write_residuals" => true)]))
    write_outputs(m, data, all_settings)

    summary = toml_read(joinpath(save_dir, "summary.toml"))
    @test summary["n_params"] == 0

    # The residual is the surge: waterlevel − meerpeil
    resid = TimeSeries(JLD2TimeSeries(joinpath(save_dir, "residual_lake.jld2"); varname="values"))
    @test get_values(resid) ≈ expected_surge(input)
    @test get_names(resid) == get_names(input["waterlevel"])
end
