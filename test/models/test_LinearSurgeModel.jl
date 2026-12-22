using Test
using AIHydroPoints
using Dates
using Flux

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

"""Build a minimal TimeSeries for testing (nstations × ntimes)."""
function make_ts(values::Matrix{Float32}, quantity::String)
    nstations, ntimes = size(values)
    times = DateTime(2020, 1, 1) .+ Hour.(0:ntimes-1)
    names = ["s$i" for i in 1:nstations]
    lons  = Float64.(1:nstations)
    lats  = Float64.(51 .+ (1:nstations))
    return TimeSeries(values, times, names, lons, lats, quantity, "test")
end

"""Forcing-only input dict for LinearSurgeModel (stress keys by default)."""
function make_surge_input(; nwind=3, ntimes=30, use_wind_keys=false)
    sx = make_ts(randn(Float32, nwind, ntimes), "stress_x")
    sy = make_ts(randn(Float32, nwind, ntimes), "stress_y")
    pressure = make_ts(ones(Float32, nwind, ntimes) .* 1.0f5, "pressure")
    keys = use_wind_keys ? ("wind_x", "wind_y") : ("stress_x", "stress_y")
    return Dict{String, TimeSeries}(
        keys[1]    => sx,
        keys[2]    => sy,
        "pressure" => pressure,
    )
end

"""Target dict for LinearSurgeModel."""
function make_surge_target(; nstations=2, ntimes=30)
    surge = make_ts(randn(Float32, nstations, ntimes), "surge")
    return Dict{String, TimeSeries}("surge" => surge)
end

"""Settings with output metadata pre-filled (for tests that bypass train_model!)."""
function make_lsm_settings(; nstations=2, nwind=3, nlags=4)
    return Dict{String, Any}(
        "nlocations_output"    => nstations,
        "nlocations_input"        => nwind,
        "nlags"        => nlags,
        "out_names"    => ["s$i" for i in 1:nstations],
        "out_lons"     => Float64.(1:nstations),
        "out_lats"     => Float64.(51 .+ (1:nstations)),
        "out_quantity" => "surge",
    )
end

# ──────────────────────────────────────────────────────────────────────────────
# Construction
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel construction" begin
    settings = Dict{String, Any}("nlocations_output" => 2, "nlocations_input" => 3, "nlags" => 4)
    m = LinearSurgeModel(settings)

    @test m isa AbstractFluxModel
    @test m isa AbstractModel
    @test get_settings(m) === settings
    # Flux model is Chain(only, Dense): `only` unwraps the 1-tuple, Dense maps.
    @test get_flux_model(m) isa Chain
    @test get_flux_model(m)[2] isa Dense

    # Dense layer has correct dimensions: 3*nwind*nlags → nstations
    @test size(get_flux_model(m)[2].weight) == (2, 3*3*4)
end

# ──────────────────────────────────────────────────────────────────────────────
# preprocess — metadata comes from settings, not from input
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel preprocess" begin
    nwind = 3; nstations = 2; ntimes = 30; nlags = 4
    m     = LinearSurgeModel(make_lsm_settings(nstations=nstations, nwind=nwind, nlags=nlags))
    nvalid = ntimes - nlags + 1

    for use_wind_keys in (false, true)
        input = make_surge_input(nwind=nwind, ntimes=ntimes, use_wind_keys=use_wind_keys)
        (x_flat,), output = preprocess(m, input)

        @test size(x_flat) == (3*nwind*nlags, nvalid)
        @test eltype(x_flat) == Float32
        @test haskey(output, "surge")
        @test size(output["surge"].values) == (nstations, nvalid)
        @test all(output["surge"].values .== 0f0)
        @test length(get_times(output["surge"])) == nvalid
        @test get_names(output["surge"]) == m.settings["out_names"]
    end
end

# ──────────────────────────────────────────────────────────────────────────────
# forward
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel forward" begin
    nwind = 3; nstations = 2; nlags = 4; ntimes = 20
    m = LinearSurgeModel(make_lsm_settings(nstations=nstations, nwind=nwind, nlags=nlags))

    x = zeros(Float32, 3*nwind*nlags, ntimes)   # flat Dense input, 1-tuple
    y = forward(m, (x,))

    @test size(y) == (nstations, ntimes)
    @test eltype(y) == Float32
end

# ──────────────────────────────────────────────────────────────────────────────
# train_model! — metadata population + training loop
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel train_model!" begin
    nwind = 3; nstations = 2; ntimes = 50; nlags = 4
    # Start with no output metadata in settings
    settings = Dict{String, Any}("nlocations_output" => nstations, "nlocations_input" => nwind, "nlags" => nlags)
    m        = LinearSurgeModel(settings)
    input    = make_surge_input(nwind=nwind, ntimes=ntimes)
    target   = make_surge_target(nstations=nstations, ntimes=ntimes)

    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3)
    train_losses, val_losses = train_model!(m, ts, input, target)

    # Metadata populated from target
    @test haskey(m.settings, "out_names")
    @test haskey(m.settings, "out_lons")
    @test haskey(m.settings, "out_lats")
    @test haskey(m.settings, "out_quantity")
    @test m.settings["out_names"] == get_names(target["surge"])

    # Returns one loss per epoch; no val split by default
    @test length(train_losses) == ts.nepochs
    @test eltype(train_losses) == Float32
    @test all(train_losses .>= 0f0)
    @test isempty(val_losses)

    # With validation_split
    ts_val = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3, validation_split=0.2)
    m2 = LinearSurgeModel(Dict{String,Any}("nlocations_output" => nstations, "nlocations_input" => nwind, "nlags" => nlags))
    train_losses2, val_losses2 = train_model!(m2, ts_val, input, target)
    @test length(val_losses2) == ts_val.nepochs
    @test eltype(val_losses2) == Float32
    @test all(val_losses2 .>= 0f0)
end

# ──────────────────────────────────────────────────────────────────────────────
# end-to-end predict (after train_model! sets metadata)
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel predict" begin
    nwind = 3; nstations = 2; ntimes = 30; nlags = 4
    m      = LinearSurgeModel(make_lsm_settings(nstations=nstations, nwind=nwind, nlags=nlags))
    input  = make_surge_input(nwind=nwind, ntimes=ntimes)

    output = predict(m, input)
    nvalid = ntimes - nlags + 1

    @test output isa Dict{String, TimeSeries}
    @test haskey(output, "surge")
    @test size(output["surge"].values) == (nstations, nvalid)
    @test eltype(output["surge"].values) == Float32
    @test !all(output["surge"].values .== 0f0)   # Dense has random weights
end

# ──────────────────────────────────────────────────────────────────────────────
# save_params / load_params! round-trip
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel save/load params" begin
    m  = LinearSurgeModel(make_lsm_settings())

    W_orig = copy(get_flux_model(m)[2].weight)   # Dense is layer 2 of Chain(only, Dense)
    b_orig = copy(get_flux_model(m)[2].bias)

    fn = joinpath(temp_dir, "linear_surge_params.jld2")
    save_params(m, fn)
    @test isfile(fn)

    # error if file exists and overwrite=false (default)
    @test_throws ErrorException save_params(m, fn)

    # overwrite=true replaces the file
    save_params(m, fn; overwrite=true)
    @test isfile(fn)

    # error if parent directory does not exist
    bad_path = joinpath(temp_dir, "nonexistent_dir", "params.jld2")
    @test_throws ErrorException save_params(m, bad_path)

    get_flux_model(m)[2].weight .= 0f0
    get_flux_model(m)[2].bias   .= 0f0

    load_params!(m, fn)
    @test get_flux_model(m)[2].weight ≈ W_orig
    @test get_flux_model(m)[2].bias   ≈ b_orig
end

@testset "preprocess location alignment" begin
    settings = make_lsm_settings(; nstations=2, nwind=3, nlags=4)
    settings["in_names"] = ["w1", "w2", "w3"]
    settings["model_dir"] = temp_dir
    m = LinearSurgeModel(settings)

    ntimes = 20
    times  = collect(DateTime(2020,1,1) .+ Hour.(0:ntimes-1))
    make_wind_ts(names) = TimeSeries(
        randn(Float32, length(names), ntimes), times, names,
        Float64.(1:length(names)), Float64.(51 .+ (1:length(names))), "stress", "test")

    # correct order: works
    input_ok = Dict(
        "stress_x" => make_wind_ts(["w1","w2","w3"]),
        "stress_y" => make_wind_ts(["w1","w2","w3"]),
        "pressure" => make_wind_ts(["w1","w2","w3"]))
    @test_nowarn AIHydroPoints.preprocess(m, input_ok)

    # wrong order: reordered automatically, no error
    input_shuffled = Dict(
        "stress_x" => make_wind_ts(["w3","w1","w2"]),
        "stress_y" => make_wind_ts(["w3","w1","w2"]),
        "pressure" => make_wind_ts(["w3","w1","w2"]))
    @test_nowarn AIHydroPoints.preprocess(m, input_shuffled)

    # extra locations: silently dropped
    input_extra = Dict(
        "stress_x" => make_wind_ts(["w1","w2","w3","w4"]),
        "stress_y" => make_wind_ts(["w1","w2","w3","w4"]),
        "pressure" => make_wind_ts(["w1","w2","w3","w4"]))
    @test_nowarn AIHydroPoints.preprocess(m, input_extra)

    # missing location: readable error
    input_missing = Dict(
        "stress_x" => make_wind_ts(["w1","w2"]),
        "stress_y" => make_wind_ts(["w1","w2"]),
        "pressure" => make_wind_ts(["w1","w2"]))
    err = @test_throws ErrorException AIHydroPoints.preprocess(m, input_missing)
    @test occursin("missing", err.value.msg)
    @test occursin("w3", err.value.msg)
end

# ──────────────────────────────────────────────────────────────────────────────
# events — Vector{Dict{String,TimeSeries}}
# ──────────────────────────────────────────────────────────────────────────────

@testset "LinearSurgeModel events preprocess" begin
    nwind = 3; nstations = 2; nlags = 4
    m = LinearSurgeModel(make_lsm_settings(nstations=nstations, nwind=nwind, nlags=nlags))
    n1 = 30; n2 = 18   # events of different length
    in1  = make_surge_input(nwind=nwind, ntimes=n1)
    in2  = make_surge_input(nwind=nwind, ntimes=n2)
    tg1  = make_surge_target(nstations=nstations, ntimes=n1)
    tg2  = make_surge_target(nstations=nstations, ntimes=n2)
    nv1  = n1 - nlags + 1
    nv2  = n2 - nlags + 1

    x1, y1 = preprocess(m, in1, tg1)
    x2, y2 = preprocess(m, in2, tg2)

    @testset "one event equals the Dict path" begin
        x, y = preprocess(m, [in1], [tg1])
        @test x == x1
        @test y == y1
    end

    @testset "two events are the concatenation of the single events" begin
        x, y = preprocess(m, [in1, in2], [tg1, tg2])
        @test x isa Tuple && length(x) == 1
        @test size(x[1]) == (3 * nwind * nlags, nv1 + nv2)
        @test size(y) == (nstations, nv1 + nv2)
        @test x[1] == hcat(x1[1], x2[1])
        @test y == hcat(y1, y2)
    end

    @testset "no window crosses an event boundary" begin
        # event 2 forcing is huge, so any window leaking into event 1 would show it
        big(q) = make_ts(fill(1000f0, nwind, n2), q)
        in_big = Dict{String, TimeSeries}("stress_x" => big("stress_x"),
                                          "stress_y" => big("stress_y"),
                                          "pressure" => make_ts(fill(1f5, nwind, n2), "pressure"))
        x, _ = preprocess(m, [in1, in_big], [tg1, tg2])
        @test all(abs.(x[1][:, 1:nv1]) .< 100)
        @test all(maximum(abs, x[1][:, nv1+1:end]; dims=1) .== 1000)
    end

    @testset "short event is skipped with a warning" begin
        in_short = make_surge_input(nwind=nwind, ntimes=nlags - 1)
        tg_short = make_surge_target(nstations=nstations, ntimes=nlags - 1)
        local x, y
        @test_logs (:warn, r"skipping event 2") begin
            x, y = preprocess(m, [in1, in_short], [tg1, tg_short])
        end
        @test x == x1
        @test y == y1
        @test_logs (:warn, r"skipping event 1") @test_throws ErrorException preprocess(m, [in_short], [tg_short])
    end

    @testset "errors" begin
        @test_throws ErrorException preprocess(m, [in1, in2], [tg1])
        @test_throws ErrorException preprocess(m, typeof(in1)[], typeof(tg1)[])

        # events with the same stations in another order, or at other coordinates
        ts = tg2["surge"]
        reordered = Dict{String, TimeSeries}("surge" => TimeSeries(
            get_values(ts), get_times(ts), reverse(get_names(ts)), reverse(get_longitudes(ts)),
            reverse(get_latitudes(ts)), get_quantity(ts), get_source(ts)))
        err = @test_throws ErrorException preprocess(m, [in1, in2], [tg1, reordered])
        @test occursin("different order", err.value.msg)
        @test occursin("event 2", err.value.msg)
        moved = Dict{String, TimeSeries}("surge" => TimeSeries(
            get_values(ts), get_times(ts), get_names(ts), get_longitudes(ts) .+ 1.0,
            get_latitudes(ts), get_quantity(ts), get_source(ts)))
        err = @test_throws ErrorException preprocess(m, [in1, in2], [tg1, moved])
        @test occursin("other coordinates", err.value.msg)
    end
end

@testset "LinearSurgeModel events predict" begin
    nwind = 3; nstations = 2; nlags = 4
    m   = LinearSurgeModel(make_lsm_settings(nstations=nstations, nwind=nwind, nlags=nlags))
    in1 = make_surge_input(nwind=nwind, ntimes=30)
    in2 = make_surge_input(nwind=nwind, ntimes=18)

    outputs = predict(m, [in1, in2])

    @test outputs isa Vector{Dict{String, TimeSeries}}
    @test length(outputs) == 2
    @test size(outputs[1]["surge"].values, 2) == 30 - nlags + 1
    @test size(outputs[2]["surge"].values, 2) == 18 - nlags + 1
    @test outputs[1]["surge"].values == predict(m, in1)["surge"].values
    @test outputs[2]["surge"].values == predict(m, in2)["surge"].values

    # a too-short event is an error: the result must stay aligned with the events
    in_short = make_surge_input(nwind=nwind, ntimes=nlags - 1)
    err = @test_throws ErrorException predict(m, [in1, in_short])
    @test occursin("event 2", err.value.msg)
end

@testset "LinearSurgeModel events train_model!" begin
    nwind = 3; nstations = 2; nlags = 4
    settings = Dict{String, Any}("nlocations_output" => nstations,
                                 "nlocations_input" => nwind, "nlags" => nlags)
    m  = LinearSurgeModel(settings)
    ins = [make_surge_input(nwind=nwind, ntimes=n) for n in (50, 40, 30)]
    tgs = [make_surge_target(nstations=nstations, ntimes=n) for n in (50, 40, 30)]

    # without validation
    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3)
    train_losses, val_losses = train_model!(m, ts, ins, tgs)
    @test length(train_losses) == 3
    @test all(isfinite, train_losses)
    @test isempty(val_losses)
    @test m.settings["out_names"] == get_names(tgs[1]["surge"])

    # validation_split holds out whole events (last of three -> one event)
    m2 = LinearSurgeModel(Dict{String, Any}("nlocations_output" => nstations,
                                            "nlocations_input" => nwind, "nlags" => nlags))
    ts_val = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3, validation_split=0.3)
    train_losses, val_losses = train_model!(m2, ts_val, ins, tgs)
    @test length(train_losses) == 3
    @test length(val_losses) == 3
    @test all(isfinite, val_losses)

    # a trained model predicts every event
    outputs = predict(m2, ins)
    @test length(outputs) == 3
    @test size(outputs[3]["surge"].values, 2) == 30 - nlags + 1
end
