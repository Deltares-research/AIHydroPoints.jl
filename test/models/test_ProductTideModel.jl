using Test
using AIHydroPoints
using Dates
using Flux

# ──────────────────────────────────────────────────────────────────────────────
# Helpers (shared with test_DeepONetTideModel.jl naming convention)
# ──────────────────────────────────────────────────────────────────────────────

function prod_make_ts(values::Matrix{Float32}, quantity::String;
                      lons=nothing, lats=nothing)
    nstations, ntimes = size(values)
    times = DateTime(2020, 1, 1) .+ Hour.(0:ntimes-1)
    names = ["p$i" for i in 1:nstations]
    lons  = isnothing(lons) ? Float64.(3.0 .+ (1:nstations)) : lons
    lats  = isnothing(lats) ? Float64.(51.0 .+ (1:nstations)) : lats
    return TimeSeries(values, times, names, lons, lats, quantity, "test")
end

function prod_make_input(; nstations=3, ntimes=50,
                          lons=[3.5, 4.1, 5.2], lats=[51.4, 51.9, 52.3])
    ts = prod_make_ts(randn(Float32, nstations, ntimes), "waterlevel"; lons, lats)
    return Dict{String, TimeSeries}("waterlevel" => ts)
end

function prod_make_settings(; nstations=3, freqs=["M2","S2","K1"],
                              lons=[3.5, 4.1, 5.2], lats=[51.4, 51.9, 52.3])
    return Dict{String, Any}(
        "freqs"        => freqs,
        "model_pars"   => Dict{String, Any}("nfeats" => 8, "nlayers" => 2),
        "out_names"    => ["p$i" for i in 1:nstations],
        "out_lons"     => lons,
        "out_lats"     => lats,
        "out_quantity" => "waterlevel",
    )
end

# ──────────────────────────────────────────────────────────────────────────────
# Construction
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel construction" begin
    settings = prod_make_settings()
    m        = ProductTideModel(settings)

    @test m isa AbstractTideModel
    @test m isa AbstractFluxModel
    @test m isa AbstractModel
    @test get_settings(m) === settings
    @test get_flux_model(m) isa ProductTideFlux

    # Default model_pars (nfeats=64, nlayers=3)
    s2 = Dict{String, Any}("freqs" => ["M2","S2"])
    m2 = ProductTideModel(s2)
    @test m2 isa ProductTideModel
end

# ──────────────────────────────────────────────────────────────────────────────
# preprocess — inherited from AbstractTideModel
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel preprocess" begin
    nstations = 3; ntimes = 50; freqs = ["M2","S2","K1"]; nfreqs = length(freqs)
    m     = ProductTideModel(prod_make_settings(nstations=nstations, freqs=freqs))
    input = prod_make_input(nstations=nstations, ntimes=ntimes)

    (x_station, x_doodson), output = preprocess(m, input)

    @test size(x_station) == (4, nstations, ntimes)
    @test size(x_doodson) == (2 * nfreqs, ntimes)
    @test eltype(x_station) == Float32
    @test eltype(x_doodson) == Float32
    @test haskey(output, "waterlevel")
    @test size(output["waterlevel"].values) == (nstations, ntimes)
    @test all(output["waterlevel"].values .== 0f0)
end

# ──────────────────────────────────────────────────────────────────────────────
# forward
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel forward" begin
    nstations = 3; ntimes = 20; freqs = ["M2","S2","K1"]; nfreqs = length(freqs)
    m = ProductTideModel(prod_make_settings(nstations=nstations, freqs=freqs))

    x_station = randn(Float32, 4, nstations, ntimes)
    x_doodson = randn(Float32, 2 * nfreqs, ntimes)
    y = forward(m, (x_station, x_doodson))

    @test size(y) == (nstations, ntimes)
    @test eltype(y) == Float32
end

# ──────────────────────────────────────────────────────────────────────────────
# train_model! — inherited from AbstractTideModel
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel train_model!" begin
    nstations = 3; ntimes = 60; freqs = ["M2","S2","K1"]
    settings = Dict{String, Any}(
        "freqs"      => freqs,
        "model_pars" => Dict{String, Any}("nfeats" => 8, "nlayers" => 2),
    )
    m      = ProductTideModel(settings)
    input  = prod_make_input(nstations=nstations, ntimes=ntimes)
    target = prod_make_input(nstations=nstations, ntimes=ntimes)

    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3)
    train_losses, val_losses = train_model!(m, ts, input, target)

    @test haskey(m.settings, "out_names")
    @test haskey(m.settings, "out_lons")
    @test haskey(m.settings, "out_lats")
    @test haskey(m.settings, "out_quantity")
    @test length(train_losses) == ts.nepochs
    @test eltype(train_losses) == Float32
    @test all(train_losses .>= 0f0)
    @test isempty(val_losses)

    # With validation split
    ts_val = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3, validation_split=0.2)
    m2 = ProductTideModel(Dict{String, Any}(
        "freqs" => freqs,
        "model_pars" => Dict{String, Any}("nfeats" => 8, "nlayers" => 2),
    ))
    _, val_losses2 = train_model!(m2, ts_val, input, target)
    @test length(val_losses2) == ts_val.nepochs
    @test all(val_losses2 .>= 0f0)
end

# ──────────────────────────────────────────────────────────────────────────────
# predict
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel predict" begin
    nstations = 3; ntimes = 50; freqs = ["M2","S2","K1"]
    m     = ProductTideModel(prod_make_settings(nstations=nstations, freqs=freqs))
    input = prod_make_input(nstations=nstations, ntimes=ntimes)

    output = predict(m, input)

    @test output isa Dict{String, TimeSeries}
    @test haskey(output, "waterlevel")
    @test size(output["waterlevel"].values) == (nstations, ntimes)
    @test eltype(output["waterlevel"].values) == Float32
    @test !all(output["waterlevel"].values .== 0f0)
end

# ──────────────────────────────────────────────────────────────────────────────
# save_params / load_params! round-trip
# ──────────────────────────────────────────────────────────────────────────────

@testset "ProductTideModel save/load params" begin
    m  = ProductTideModel(prod_make_settings())
    fn = joinpath(temp_dir, "product_tide_params.jld2")

    save_params(m, fn)
    @test isfile(fn)
    @test_throws ErrorException save_params(m, fn)
    save_params(m, fn; overwrite=true)

    bad_path = joinpath(temp_dir, "nonexistent_dir", "params.jld2")
    @test_throws ErrorException save_params(m, bad_path)

    m2 = ProductTideModel(prod_make_settings())
    load_params!(m2, fn)
    @test Flux.state(get_flux_model(m2)) == Flux.state(get_flux_model(m))
end

# ──────────────────────────────────────────────────────────────────────────────
# events — Vector{Dict{String,TimeSeries}}
# ──────────────────────────────────────────────────────────────────────────────

"""Waterlevel event starting at `start` (events need not be adjacent in time)."""
function prod_make_event(; ntimes, start, nstations=3,
                          lons=[3.5, 4.1, 5.2], lats=[51.4, 51.9, 52.3])
    times = collect(start .+ Hour.(0:ntimes-1))
    ts = TimeSeries(randn(Float32, nstations, ntimes), times, ["p$i" for i in 1:nstations],
                    lons, lats, "waterlevel", "test")
    return Dict{String, TimeSeries}("waterlevel" => ts)
end

@testset "ProductTideModel events preprocess" begin
    nstations = 3; freqs = ["M2","S2","K1"]; nfreqs = length(freqs)
    m  = ProductTideModel(prod_make_settings(nstations=nstations, freqs=freqs))
    n1 = 40; n2 = 25   # events of different length, months apart
    ev1 = prod_make_event(ntimes=n1, start=DateTime(2020, 1, 1))
    ev2 = prod_make_event(ntimes=n2, start=DateTime(2021, 6, 15, 12))
    tg1 = prod_make_event(ntimes=n1, start=DateTime(2020, 1, 1))
    tg2 = prod_make_event(ntimes=n2, start=DateTime(2021, 6, 15, 12))

    x1, y1 = preprocess(m, ev1, tg1)
    x2, y2 = preprocess(m, ev2, tg2)

    @testset "one event equals the Dict path" begin
        x, y = preprocess(m, [ev1], [tg1])
        @test x == x1
        @test y == y1
    end

    @testset "two events are the concatenation of the single events" begin
        x, y = preprocess(m, [ev1, ev2], [tg1, tg2])
        x_station, x_doodson = x
        @test size(x_station) == (4, nstations, n1 + n2)
        @test size(x_doodson) == (2 * nfreqs, n1 + n2)
        @test size(y) == (nstations, n1 + n2)
        @test x_station == cat(x1[1], x2[1]; dims=3)
        @test x_doodson == hcat(x1[2], x2[2])
        @test y == hcat(y1, y2)
    end

    @testset "Doodson phases follow the absolute time of each event" begin
        x, _      = preprocess(m, [ev1, ev2], [tg1, tg2])
        x_cont, _ = preprocess(m, prod_make_event(ntimes=n1 + n2, start=DateTime(2020, 1, 1)))
        # event 1 starts where the contiguous series starts, so its phases agree;
        # event 2 starts 1.5 years later, so its phases must not continue event 1
        @test x[2][:, 1:n1] ≈ x_cont[2][:, 1:n1]
        @test !(x[2][:, n1+1:end] ≈ x_cont[2][:, n1+1:end])
    end

    @testset "errors" begin
        @test_throws ErrorException preprocess(m, [ev1, ev2], [tg1])
    end
end

@testset "ProductTideModel events predict" begin
    nstations = 3
    m   = ProductTideModel(prod_make_settings(nstations=nstations))
    ev1 = prod_make_event(ntimes=40, start=DateTime(2020, 1, 1))
    ev2 = prod_make_event(ntimes=25, start=DateTime(2021, 6, 15, 12))

    outputs = predict(m, [ev1, ev2])

    @test outputs isa Vector{Dict{String, TimeSeries}}
    @test length(outputs) == 2
    @test size(outputs[1]["waterlevel"].values) == (nstations, 40)
    @test size(outputs[2]["waterlevel"].values) == (nstations, 25)
    @test get_times(outputs[2]["waterlevel"]) == get_times(ev2["waterlevel"])
    @test outputs[1]["waterlevel"].values == predict(m, ev1)["waterlevel"].values
    @test outputs[2]["waterlevel"].values == predict(m, ev2)["waterlevel"].values
end

@testset "ProductTideModel events train_model!" begin
    nstations = 3; freqs = ["M2","S2","K1"]
    starts = (DateTime(2020, 1, 1), DateTime(2020, 6, 1), DateTime(2021, 2, 1))
    ntimes = (60, 40, 50)
    evs = [prod_make_event(ntimes=n, start=s) for (n, s) in zip(ntimes, starts)]
    tgs = [prod_make_event(ntimes=n, start=s) for (n, s) in zip(ntimes, starts)]
    new_model() = ProductTideModel(Dict{String, Any}(
        "freqs" => freqs, "model_pars" => Dict{String, Any}("nfeats" => 8, "nlayers" => 2)))

    # without validation
    m = new_model()
    ts = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3)
    train_losses, val_losses = train_model!(m, ts, evs, tgs)
    @test length(train_losses) == 3
    @test all(isfinite, train_losses)
    @test isempty(val_losses)
    @test m.settings["out_names"] == get_names(tgs[1]["waterlevel"])

    # validation_split holds out whole events (0.3 * 3 -> one event)
    m2 = new_model()
    ts_val = TrainingSettings(nepochs=3, batch_size=16, learning_rate=1e-3, validation_split=0.3)
    train_losses, val_losses = train_model!(m2, ts_val, evs, tgs)
    @test length(val_losses) == 3
    @test all(isfinite, val_losses)

    outputs = predict(m2, evs)
    @test [size(o["waterlevel"].values, 2) for o in outputs] == collect(ntimes)
end
