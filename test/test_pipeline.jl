using Test
using AIHydroPoints

# Paths relative to this file
examples_dir = joinpath(@__DIR__, "..", "examples")
train_toml   = joinpath(examples_dir, "LinearSurgeModel.toml")
predict_toml = joinpath(examples_dir, "predict_LinearSurgeModel.toml")
model_dir    = joinpath(examples_dir, "training_output", "example_LinearSurgeModel")

@testset "train/predict pipeline (LinearSurgeModel)" begin

    @testset "train" begin
        # :overwrite -- this test asserts train() produces a correct fresh
        # output set, and model_dir persists across test runs, so it must
        # not depend on (or trip over) on_existing_run's new :error default.
        train(train_toml; on_existing_run=:overwrite)

        @test isdir(model_dir)
        @test isfile(joinpath(model_dir, "params.jld2"))
        @test isfile(joinpath(model_dir, "model_settings.toml"))
        @test isfile(joinpath(model_dir, "run_settings.toml"))
        @test isfile(joinpath(model_dir, "losses.png"))

        # output_settings defaults are written into run_settings.toml
        saved = toml_read(joinpath(model_dir, "run_settings.toml"))
        @test haskey(saved, "output_settings")
        outputs = saved["output_settings"]["outputs"]
        @test length(outputs) == 1
        @test outputs[1]["split"] == "testing"
        @test outputs[1]["plot_timeseries"] == true

        # timeseries subfolder is created with one PNG per station
        ts_dir = joinpath(model_dir, "testing_timeseries")
        @test isdir(ts_dir)
        @test !isempty(readdir(ts_dir))

        # per-station stats CSV is produced
        @test isfile(joinpath(model_dir, "stats_testing.csv"))

        # summary.toml is produced with expected keys
        summary = toml_read(joinpath(model_dir, "summary.toml"))
        @test haskey(summary, "model_name")
        @test haskey(summary, "out_quantities")
        @test haskey(summary, "n_params")
        @test haskey(summary, "train_time_s")
        @test haskey(summary, "rmse_testing")
        @test haskey(summary, "predict_time_testing_s")
    end

    @testset "predict" begin
        predict(predict_toml)
        predict_dir = joinpath(examples_dir, "predict_output",
                               "example_predict_LinearSurgeModel")
        @test isdir(predict_dir)
        @test isdir(joinpath(predict_dir, "testing_timeseries"))
        @test isfile(joinpath(predict_dir, "stats_testing.csv"))
    end

end

@testset "train pipeline with events (LinearSurgeModel)" begin
    events_toml = joinpath(examples_dir, "LinearSurgeModel_events.toml")
    events_dir  = joinpath(examples_dir, "training_output", "example_events_LinearSurgeModel")

    train(events_toml; on_existing_run=:overwrite)

    @test isfile(joinpath(events_dir, "params.jld2"))
    @test isfile(joinpath(events_dir, "model_settings.toml"))
    @test isfile(joinpath(events_dir, "run_settings.toml"))
    # validation_split holds out the last of the four events, so validation losses exist
    losses = readlines(joinpath(events_dir, "losses.csv"))
    @test occursin("val_rmse", losses[1])
    @test length(losses) > 1
    # the testing split is one continuous series, so its outputs are written
    @test isfile(joinpath(events_dir, "stats_testing.csv"))
    summary = toml_read(joinpath(events_dir, "summary.toml"))
    @test haskey(summary, "rmse_testing")
end

@testset "write_outputs rejects event splits (until supported)" begin
    m = LinearSurgeModel(Dict{String,Any}("nlocations_output" => 1, "nlocations_input" => 1,
                                          "nlags" => 2, "model_dir" => temp_dir))
    data = Dict{String,NamedTuple}("training" => (
        input     = Dict{String,TimeSeries}[],
        target    = Dict{String,TimeSeries}[],
        event_ids = String[]))
    all_settings = Dict{String,Any}("output_settings" => Dict{String,Any}(
        "write_summary" => false, "outputs" => [Dict{String,Any}("split" => "training")]))
    err = @test_throws ErrorException write_outputs(m, data, all_settings)
    @test occursin("holds events", err.value.msg)
end
