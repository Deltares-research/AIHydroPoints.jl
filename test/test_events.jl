using Test
using AIHydroPoints
using Dates
using Statistics: mean

# Tests for outputs on events: `write_outputs` runs the usual per-station helpers once
# per event and pools the summary RMSE.

function ev_make_event(; nstations, ntimes, start, quantity, prefix="s")
    times = collect(start .+ Hour.(0:ntimes-1))
    return TimeSeries(randn(Float32, nstations, ntimes), times,
                      ["$prefix$i" for i in 1:nstations],
                      Float64.(1:nstations), Float64.(51 .+ (1:nstations)),
                      quantity, "test")
end

function ev_surge_event(; ntimes, start=DateTime(2020, 1, 1), nwind=3, nstations=2)
    input = Dict{String,TimeSeries}(
        "stress_x" => ev_make_event(; nstations=nwind, ntimes, start, quantity="stress_x"),
        "stress_y" => ev_make_event(; nstations=nwind, ntimes, start, quantity="stress_y"),
        "pressure" => ev_make_event(; nstations=nwind, ntimes, start, quantity="pressure"))
    target = Dict{String,TimeSeries}(
        "surge" => ev_make_event(; nstations, ntimes, start, quantity="surge"))
    return input, target
end

function ev_surge_model(model_dir; nlags=4)
    return LinearSurgeModel(Dict{String,Any}(
        "model_name" => "LinearSurgeModel", "model_dir" => model_dir,
        "nlocations_output" => 2, "nlocations_input" => 3, "nlags" => nlags,
        "out_names" => ["s1", "s2"], "out_lons" => [1.0, 2.0], "out_lats" => [52.0, 53.0],
        "out_quantity" => "surge", "out_quantities" => ["surge"]))
end

ev_settings(outputs; kwargs...) = Dict{String,Any}(
    "run_info" => Dict{String,Any}("runid" => "ev", "description" => "events"),
    "output_settings" => merge(Dict{String,Any}("outputs" => outputs, "write_summary" => true),
                               Dict{String,Any}(string(k) => v for (k, v) in kwargs)))

@testset "write_outputs on events (LinearSurgeModel)" begin
    model_dir = joinpath(temp_dir, "events_outputs_surge")
    mkpath(model_dir)
    m = ev_surge_model(model_dir)
    pairs = [ev_surge_event(ntimes=40), ev_surge_event(ntimes=25, start=DateTime(2020, 6, 1))]
    ins, tgs = first.(pairs), last.(pairs)
    data = Dict{String,NamedTuple}("testing" => (input=ins, target=tgs,
                                                 event_ids=["storm_a", "storm_b"]))
    entry = Dict{String,Any}("split" => "testing", "plot_timeseries" => true,
                             "write_stats" => true, "write_series" => true,
                             "write_residuals" => true)

    write_outputs(m, data, ev_settings([entry]; series_format="jld2"))

    for id in ("storm_a", "storm_b")
        label = "testing_$id"
        @test !isempty(readdir(joinpath(model_dir, "$(label)_timeseries")))
        @test isfile(joinpath(model_dir, "stats_$(label).csv"))
        @test isfile(joinpath(model_dir, "series_$(label).jld2"))
        @test isfile(joinpath(model_dir, "residual_$(label).jld2"))
    end
    @test !isfile(joinpath(model_dir, "stats_testing.csv"))   # no un-suffixed file

    # summary: per-event RMSE plus the RMSE pooled over all values of all events
    summary = toml_read(joinpath(model_dir, "summary.toml"))
    outs = predict(m, ins)
    errs = [AIHydroPoints._prediction_errors(o, t, nothing) for (o, t) in zip(outs, tgs)]
    @test summary["rmse_testing_storm_a"] ≈ sqrt(mean(abs2, errs[1])) atol=1e-5
    @test summary["rmse_testing_storm_b"] ≈ sqrt(mean(abs2, errs[2])) atol=1e-5
    @test summary["rmse_testing"] ≈ sqrt(sum(e -> sum(abs2, e), errs) / sum(length, errs)) atol=1e-5
    @test haskey(summary, "predict_time_testing_s")
end

@testset "write_outputs on a continuous split is unchanged" begin
    model_dir = joinpath(temp_dir, "events_outputs_continuous")
    mkpath(model_dir)
    m = ev_surge_model(model_dir)
    input, target = ev_surge_event(ntimes=40)
    data = Dict{String,NamedTuple}("testing" => (input=input, target=target))
    entry = Dict{String,Any}("split" => "testing", "plot_timeseries" => true,
                             "write_stats" => true)

    write_outputs(m, data, ev_settings([entry]))

    @test isfile(joinpath(model_dir, "stats_testing.csv"))
    @test !isempty(readdir(joinpath(model_dir, "testing_timeseries")))
    summary = toml_read(joinpath(model_dir, "summary.toml"))
    out = predict(m, input)
    errs = AIHydroPoints._prediction_errors(out, target, nothing)
    @test summary["rmse_testing"] == round(sqrt(mean(abs2, errs)); digits=6)
    @test !any(startswith("rmse_testing_"), keys(summary))   # no per-event keys
end

@testset "write_outputs on events: ids are made safe for file names" begin
    model_dir = joinpath(temp_dir, "events_outputs_ids")
    mkpath(model_dir)
    m = ev_surge_model(model_dir)
    pairs = [ev_surge_event(ntimes=30), ev_surge_event(ntimes=30)]
    data = Dict{String,NamedTuple}("testing" => (
        input=first.(pairs), target=last.(pairs), event_ids=["storm 1/a", "storm 2:b"]))
    entry = Dict{String,Any}("split" => "testing", "write_stats" => true, "name" => "ev")

    write_outputs(m, data, ev_settings([entry]))

    @test isfile(joinpath(model_dir, "stats_ev_storm_1_a.csv"))
    @test isfile(joinpath(model_dir, "stats_ev_storm_2_b.csv"))
end

@testset "write_outputs on events: errors" begin
    model_dir = joinpath(temp_dir, "events_outputs_errors")
    mkpath(model_dir)
    m = ev_surge_model(model_dir)
    pairs = [ev_surge_event(ntimes=30), ev_surge_event(ntimes=30)]
    split_data = (input=first.(pairs), target=last.(pairs), event_ids=["a", "b"])
    data = Dict{String,NamedTuple}("testing" => split_data)

    for extra in (Dict("timerange" => ["2020-01-01", "2020-01-02"]),
                  Dict("write_residuals" => true, "residual_path" => "res.jld2"))
        entry = merge(Dict{String,Any}("split" => "testing", "write_stats" => true), extra)
        @test_throws ErrorException write_outputs(m, data, ev_settings([entry]))
    end

    # an event shorter than nlags cannot be predicted
    in_short, tg_short = ev_surge_event(ntimes=3)
    data_short = Dict{String,NamedTuple}("testing" => (
        input=[pairs[1][1], in_short], target=[pairs[1][2], tg_short], event_ids=["a", "b"]))
    entry = Dict{String,Any}("split" => "testing", "write_stats" => true)
    err = @test_throws ErrorException write_outputs(m, data_short, ev_settings([entry]))
    @test occursin("event 2", err.value.msg)
end

@testset "write_outputs on events (ProductTideModel)" begin
    model_dir = joinpath(temp_dir, "events_outputs_tide")
    mkpath(model_dir)
    freqs = ["M2", "S2", "K1"]
    m = ProductTideModel(Dict{String,Any}(
        "model_name" => "ProductTideModel", "model_dir" => model_dir, "freqs" => freqs,
        "model_pars" => Dict{String,Any}("nfeats" => 8, "nlayers" => 2),
        "out_names" => ["s1", "s2"], "out_lons" => [1.0, 2.0], "out_lats" => [52.0, 53.0],
        "out_quantity" => "waterlevel", "out_quantities" => ["waterlevel"]))
    mk(ntimes, start) = Dict{String,TimeSeries}("waterlevel" =>
        ev_make_event(; nstations=2, ntimes, start, quantity="waterlevel"))
    ins = [mk(40, DateTime(2020, 1, 1)), mk(25, DateTime(2021, 6, 15, 12))]
    tgs = [mk(40, DateTime(2020, 1, 1)), mk(25, DateTime(2021, 6, 15, 12))]
    data = Dict{String,NamedTuple}("testing" => (input=ins, target=tgs,
                                                 event_ids=["first", "second"]))
    entry = Dict{String,Any}("split" => "testing", "plot_timeseries" => true,
                             "write_stats" => true)

    write_outputs(m, data, ev_settings([entry]))

    for id in ("first", "second")
        @test !isempty(readdir(joinpath(model_dir, "testing_$(id)_timeseries")))
        @test isfile(joinpath(model_dir, "stats_testing_$(id).csv"))
    end
    summary = toml_read(joinpath(model_dir, "summary.toml"))
    @test haskey(summary, "rmse_testing") && haskey(summary, "rmse_testing_first")
end
