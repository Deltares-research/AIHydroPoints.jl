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

@testset "train/predict pipeline with events (LinearSurgeModel)" begin
    events_toml  = joinpath(examples_dir, "LinearSurgeModel_events.toml")
    predict_toml = joinpath(examples_dir, "predict_LinearSurgeModel_events.toml")
    events_dir   = joinpath(examples_dir, "training_output", "example_events_LinearSurgeModel")

    @testset "train" begin
        # start from a clean model_dir: on_existing_run=:overwrite only clears the
        # weights, so outputs of earlier runs would otherwise stay around
        rm(events_dir; force=true, recursive=true)
        train(events_toml; on_existing_run=:overwrite)

        @test isfile(joinpath(events_dir, "params.jld2"))
        @test isfile(joinpath(events_dir, "model_settings.toml"))
        @test isfile(joinpath(events_dir, "run_settings.toml"))
        # validation_split holds out the last of the four events, so validation losses exist
        losses = readlines(joinpath(events_dir, "losses.csv"))
        @test occursin("val_rmse", losses[1])
        @test length(losses) > 1

        # outputs are written per event, the event id is appended to the entry name
        for id in ("test_1", "test_2")
            @test isfile(joinpath(events_dir, "stats_testing_$(id).csv"))
            @test !isempty(readdir(joinpath(events_dir, "testing_$(id)_timeseries")))
        end
        for id in ("event_1", "event_2", "event_3", "event_4")
            @test isfile(joinpath(events_dir, "stats_training_$(id).csv"))
        end
        @test !isfile(joinpath(events_dir, "stats_testing.csv"))

        # summary: pooled RMSE per split plus one per event
        summary = toml_read(joinpath(events_dir, "summary.toml"))
        for key in ("rmse_testing", "rmse_testing_test_1", "rmse_testing_test_2",
                    "rmse_training", "rmse_training_event_1")
            @test haskey(summary, key)
        end
        lo, hi = extrema((summary["rmse_testing_test_1"], summary["rmse_testing_test_2"]))
        @test lo <= summary["rmse_testing"] <= hi
    end

    @testset "predict" begin
        predict(predict_toml)
        predict_dir = joinpath(examples_dir, "predict_output",
                               "example_predict_events_LinearSurgeModel")
        for id in ("storm_1", "storm_2")
            @test isfile(joinpath(predict_dir, "stats_testing_$(id).csv"))
            @test !isempty(readdir(joinpath(predict_dir, "testing_$(id)_timeseries")))
        end
    end
end
