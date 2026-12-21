using Test
using AIHydroPoints
using Dates
using NCDatasets

const DATA_DIR = joinpath(@__DIR__, "..", "test_data")

@testset "load_data" begin

    @testset "netcdf + jld2 (surge splits)" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "training",
                     "variables" => ["surge"]),
                Dict("path"      => joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2"),
                     "format"    => "jld2",
                     "split"     => "training",
                     "variables" => ["stress_x", "stress_y", "pressure"]),
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2012.nc"),
                     "format"    => "netcdf",
                     "split"     => "testing",
                     "variables" => ["surge"]),
                Dict("path"      => joinpath(DATA_DIR, "era5_wind_stress_2012_validation.jld2"),
                     "format"    => "jld2",
                     "split"     => "testing",
                     "variables" => ["stress_x", "stress_y", "pressure"]),
            ],
            "model_io" => Dict("input" => ["stress_x", "stress_y", "pressure"],
                               "target" => ["surge"]),
        )

        data = load_data(data_settings)

        @test haskey(data, "training")
        @test haskey(data, "testing")

        for split in ("training", "testing")
            d = data[split]
            @test haskey(d.input, "stress_x")
            @test haskey(d.input, "stress_y")
            @test haskey(d.input, "pressure")
            @test haskey(d.target, "surge")

            # All series in a split share the same time axis (intersect applied)
            ntimes_input  = size(get_values(d.input["stress_x"]), 2)
            ntimes_target = size(get_values(d.target["surge"]), 2)
            @test ntimes_input == ntimes_target
            @test ntimes_input > 0

            t_in  = get_times(d.input["stress_x"])
            t_out = get_times(d.target["surge"])
            @test t_in[1]   == t_out[1]
            @test t_in[end] == t_out[end]
        end
    end

    @testset "location filtering" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "training",
                     "variables" => ["surge"],
                     "locations" => ["VLISSGN"]),
            ],
            "model_io" => Dict("input" => String[], "target" => ["surge"]),
        )

        data = load_data(data_settings)
        ts = data["training"].target["surge"]
        @test length(get_names(ts)) == 1
        @test get_names(ts)[1] == "VLISSGN"
    end

    @testset "variable aliasing" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2"),
                     "format"    => "jld2",
                     "split"     => "training",
                     "variables" => [Dict("name" => "stress_x", "as" => "wind_x")]),
            ],
            "model_io" => Dict("input" => ["wind_x"], "target" => String[]),
        )

        data = load_data(data_settings)
        @test haskey(data["training"].input, "wind_x")
        @test !haskey(data["training"].input, "stress_x")
    end

    @testset "timerange split from single file" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "first_half",
                     "timerange" => ["2011-01-01", "2011-06-30"],
                     "variables" => ["surge"]),
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "second_half",
                     "timerange" => ["2011-07-01", "2011-12-31"],
                     "variables" => ["surge"]),
            ],
            "model_io" => Dict("input" => String[], "target" => ["surge"]),
        )

        data = load_data(data_settings)
        t1 = get_times(data["first_half"].target["surge"])
        t2 = get_times(data["second_half"].target["surge"])
        @test t1[end] < t2[1]
        @test t1[1]  >= DateTime(2011, 1, 1)
        @test t2[end] <= DateTime(2011, 12, 31, 23, 59, 59)
    end

    @testset "noos collection (wave splits)" begin
        wave_dir = joinpath(DATA_DIR, "waves_2021")

        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => wave_dir,
                     "format"    => "noos",
                     "source"    => "knmi_harmonie40_wind",
                     "split"     => "training",
                     "timerange" => ["2021-01-01", "2021-09-30T23:00:00"],
                     "variables" => ["wind_speed"]),
                Dict("path"      => wave_dir,
                     "format"    => "noos",
                     "source"    => "swan_dcsm_harmonie",
                     "split"     => "training",
                     "timerange" => ["2021-01-01", "2021-09-30T23:00:00"],
                     "variables" => ["wave_height"]),
                Dict("path"      => wave_dir,
                     "format"    => "noos",
                     "source"    => "knmi_harmonie40_wind",
                     "split"     => "testing",
                     "timerange" => ["2021-10-01", "2021-12-31T23:00:00"],
                     "variables" => ["wind_speed"]),
                Dict("path"      => wave_dir,
                     "format"    => "noos",
                     "source"    => "swan_dcsm_harmonie",
                     "split"     => "testing",
                     "timerange" => ["2021-10-01", "2021-12-31T23:00:00"],
                     "variables" => ["wave_height"]),
            ],
            "model_io" => Dict("input"  => ["wind_speed"],
                               "target" => ["wave_height"]),
        )

        data = load_data(data_settings)

        for split in ("training", "testing")
            d = data[split]
            @test haskey(d.input,  "wind_speed")
            @test haskey(d.target, "wave_height")

            nstations_wind = size(get_values(d.input["wind_speed"]), 1)
            nstations_wave = size(get_values(d.target["wave_height"]), 1)
            @test nstations_wind == 3
            @test nstations_wave == 3

            t_in  = get_times(d.input["wind_speed"])
            t_out = get_times(d.target["wave_height"])
            @test t_in[1]   == t_out[1]
            @test t_in[end] == t_out[end]
        end

        # Training window ends before testing window starts
        @test get_times(data["training"].input["wind_speed"])[end] <
              get_times(data["testing"].input["wind_speed"])[1]
    end

    @testset "error: declared variable not provided by any file" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "training",
                     "variables" => ["surge"]),
            ],
            # "stress_x" is declared but no file provides it
            "model_io" => Dict("input" => ["stress_x"], "target" => ["surge"]),
        )
        @test_throws ErrorException load_data(data_settings)
    end

    @testset "error: files with no overlapping time window" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "training",
                     "variables" => ["surge"],
                     "timerange" => ["2011-01-01", "2011-03-01"]),
                Dict("path"      => joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2"),
                     "format"    => "jld2",
                     "split"     => "training",
                     "variables" => ["stress_x"],
                     "timerange" => ["2011-06-01", "2011-09-01"]),
            ],
            "model_io" => Dict("input" => ["stress_x"], "target" => ["surge"]),
        )
        @test_throws ErrorException load_data(data_settings)
    end

    @testset "error: file entry missing required key" begin
        data_settings = Dict{String,Any}(
            "files" => [
                # no "format"
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "split"     => "training",
                     "variables" => ["surge"]),
            ],
            "model_io" => Dict("input" => String[], "target" => ["surge"]),
        )
        @test_throws ErrorException load_data(data_settings)
    end

    @testset "error: file entry with unknown key" begin
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path"      => joinpath(DATA_DIR, "surge_schureman_2011.nc"),
                     "format"    => "netcdf",
                     "split"     => "training",
                     "variables" => ["surge"],
                     "bogus"     => true),
            ],
            "model_io" => Dict("input" => String[], "target" => ["surge"]),
        )
        @test_throws ErrorException load_data(data_settings)
    end

    @testset "events (two events from one year, shared split)" begin
        surge = joinpath(DATA_DIR, "surge_schureman_2011.nc")
        wind  = joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2")
        ranges = Dict("storm_a" => ["2011-01-05", "2011-01-12"],
                      "storm_b" => ["2011-03-01", "2011-03-04"])
        files = Dict{String,Any}[]
        for id in ("storm_a", "storm_b")
            push!(files, Dict("path" => surge, "format" => "netcdf", "split" => "training",
                              "event" => id, "timerange" => ranges[id],
                              "variables" => ["surge"]))
            push!(files, Dict("path" => wind, "format" => "jld2", "split" => "training",
                              "event" => id, "timerange" => ranges[id],
                              "variables" => ["stress_x", "stress_y", "pressure"]))
        end
        # A split without events can coexist with an event split
        push!(files, Dict("path" => surge, "format" => "netcdf", "split" => "testing",
                          "variables" => ["surge"]))
        push!(files, Dict("path" => wind, "format" => "jld2", "split" => "testing",
                          "variables" => ["stress_x", "stress_y", "pressure"]))
        data_settings = Dict{String,Any}(
            "files"    => files,
            "model_io" => Dict("input" => ["stress_x", "stress_y", "pressure"],
                               "target" => ["surge"]),
        )

        data = load_data(data_settings)

        d = data["training"]
        @test d.event_ids == ["storm_a", "storm_b"]
        @test d.input  isa Vector{Dict{String,TimeSeries}}
        @test d.target isa Vector{Dict{String,TimeSeries}}
        @test length(d.input) == 2
        @test length(d.target) == 2
        for (i, id) in enumerate(d.event_ids)
            t_in  = get_times(d.input[i]["stress_x"])
            t_out = get_times(d.target[i]["surge"])
            @test t_in == t_out
            @test t_in[1]   >= DateTime(ranges[id][1])
            @test t_in[end] <= DateTime(ranges[id][2]) + Day(1)
        end
        # Events have different lengths and do not overlap
        @test length(get_times(d.target[1]["surge"])) != length(get_times(d.target[2]["surge"]))
        @test get_times(d.target[1]["surge"])[end] < get_times(d.target[2]["surge"])[1]
        # Same variable name ("surge") in both events, no collision
        @test get_names(d.target[1]["surge"]) == get_names(d.target[2]["surge"])

        # Legacy split keeps the Dict shape
        @test data["testing"].input  isa Dict{String,TimeSeries}
        @test !hasproperty(data["testing"], :event_ids)
    end

    @testset "events: first-appearance order and per-event time intersection" begin
        surge = joinpath(DATA_DIR, "surge_schureman_2011.nc")
        wind  = joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2")
        data_settings = Dict{String,Any}(
            "files" => [
                Dict("path" => surge, "format" => "netcdf", "split" => "training",
                     "event" => "late", "timerange" => ["2011-06-01", "2011-06-10"],
                     "variables" => ["surge"]),
                Dict("path" => wind, "format" => "jld2", "split" => "training",
                     "event" => "late", "timerange" => ["2011-06-03", "2011-06-08"],
                     "variables" => ["stress_x"]),
                Dict("path" => surge, "format" => "netcdf", "split" => "training",
                     "event" => "early", "timerange" => ["2011-02-01", "2011-02-05"],
                     "variables" => ["surge"]),
                Dict("path" => wind, "format" => "jld2", "split" => "training",
                     "event" => "early", "timerange" => ["2011-02-01", "2011-02-05"],
                     "variables" => ["stress_x"]),
            ],
            "model_io" => Dict("input" => ["stress_x"], "target" => ["surge"]),
        )
        d = load_data(data_settings)["training"]
        @test d.event_ids == ["late", "early"]
        # "late": the two files overlap only partly, so the event is the intersection
        @test get_times(d.input[1]["stress_x"]) == get_times(d.target[1]["surge"])
        @test get_times(d.target[1]["surge"])[1] >= DateTime(2011, 6, 3)
        @test get_times(d.target[1]["surge"])[end] <= DateTime(2011, 6, 8, 23, 59, 59)
    end

    @testset "error: events" begin
        surge = joinpath(DATA_DIR, "surge_schureman_2011.nc")
        wind  = joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2")
        io = Dict("input" => ["stress_x"], "target" => ["surge"])
        entry(path, fmt, split, vars; kwargs...) =
            merge(Dict{String,Any}("path" => path, "format" => fmt, "split" => split,
                                   "variables" => vars),
                  Dict{String,Any}(string(k) => v for (k, v) in kwargs))

        # duplicate variable within one event
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a"),
                        entry(surge, "netcdf", "training", ["surge"]; event="a"),
                        entry(wind, "jld2", "training", ["stress_x"]; event="a")],
            "model_io" => io))
        # duplicate variable in a split without events (previously a silent overwrite)
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]),
                        entry(surge, "netcdf", "training", ["surge"]),
                        entry(wind, "jld2", "training", ["stress_x"])],
            "model_io" => io))
        # entries with and without event in the same split
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a"),
                        entry(wind, "jld2", "training", ["stress_x"])],
            "model_io" => io))
        # same event id in two splits
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a"),
                        entry(wind, "jld2", "training", ["stress_x"]; event="a"),
                        entry(surge, "netcdf", "testing", ["surge"]; event="a"),
                        entry(wind, "jld2", "testing", ["stress_x"]; event="a")],
            "model_io" => io))
        # empty / non-string event id
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="")],
            "model_io" => io))
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event=1)],
            "model_io" => io))
        # variable missing in one event only
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a"),
                        entry(wind, "jld2", "training", ["stress_x"]; event="a"),
                        entry(surge, "netcdf", "training", ["surge"]; event="b")],
            "model_io" => io))
        # different locations between events
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a",
                              locations=["VLISSGN", "HOEKVHLD"]),
                        entry(wind, "jld2", "training", ["stress_x"]; event="a"),
                        entry(surge, "netcdf", "training", ["surge"]; event="b",
                              locations=["VLISSGN"]),
                        entry(wind, "jld2", "training", ["stress_x"]; event="b")],
            "model_io" => io))
        # no overlapping time window within one event
        @test_throws ErrorException load_data(Dict{String,Any}(
            "files" => [entry(surge, "netcdf", "training", ["surge"]; event="a",
                              timerange=["2011-01-01", "2011-03-01"]),
                        entry(wind, "jld2", "training", ["stress_x"]; event="a",
                              timerange=["2011-06-01", "2011-09-01"])],
            "model_io" => io))
    end

    @testset "drop_missing_locations (netcdf with fill values)" begin
        dir = joinpath(@isdefined(temp_dir) ? temp_dir : mktempdir(), "drop_missing")
        mkpath(dir)
        src = joinpath(DATA_DIR, "surge_schureman_2011.nc")
        # stations 2 and 4 are missing at every time, station 3 only at the first times
        full_missing = joinpath(dir, "surge_two_dead_stations.nc")
        partly       = joinpath(dir, "surge_partly_missing.nc")
        for path in (full_missing, partly)
            cp(src, path; force=true)
            chmod(path, 0o666)
        end
        NCDataset(full_missing, "a") do ds
            n = size(ds["surge"], 2)
            for r in (2, 4)
                ds["surge"][r, :] = fill(missing, n)
            end
        end
        NCDataset(partly, "a") do ds
            ds["surge"][3, 1:10] = fill(missing, 10)
        end
        orig_ts = load_data(Dict{String,Any}(
            "files" => [Dict("path" => src, "format" => "netcdf", "split" => "t",
                             "variables" => ["surge"])],
            "model_io" => Dict("input" => String[], "target" => ["surge"])))["t"].target["surge"]

        entry(path; kwargs...) = merge(
            Dict{String,Any}("path" => path, "format" => "netcdf", "split" => "t",
                             "variables" => ["surge"]),
            Dict{String,Any}(string(k) => v for (k, v) in kwargs))
        io = Dict("input" => String[], "target" => ["surge"])
        load(e...) = load_data(Dict{String,Any}("files" => collect(e), "model_io" => io))["t"]

        # without the key the fill values make the conversion fail (as before)
        @test_throws Exception load(entry(full_missing))

        # with the key the all-missing stations are left out, the rest is unchanged
        ts = load(entry(full_missing; drop_missing_locations=true)).target["surge"]
        keep = [1, 3, 5]
        @test get_names(ts) == get_names(orig_ts)[keep]
        @test get_longitudes(ts) == get_longitudes(orig_ts)[keep]
        @test get_latitudes(ts) == get_latitudes(orig_ts)[keep]
        @test get_times(ts) == get_times(orig_ts)
        @test get_values(ts) == get_values(orig_ts)[keep, :]
        @test !any(isnan, get_values(ts))

        # works together with the other filters, and with events
        ts = load(entry(full_missing; drop_missing_locations=true,
                        timerange=["2011-02-01", "2011-02-10"],
                        locations=["HARLGN", "VLISSGN"])).target["surge"]
        @test get_names(ts) == ["HARLGN", "VLISSGN"]
        @test get_times(ts)[1] >= DateTime(2011, 2, 1)
        d = load_data(Dict{String,Any}(
            "files" => [entry(full_missing; drop_missing_locations=true, event="a",
                              timerange=["2011-02-01", "2011-02-10"]),
                        entry(full_missing; drop_missing_locations=true, event="b",
                              timerange=["2011-05-01", "2011-05-04"])],
            "model_io" => io))["t"]
        @test d.event_ids == ["a", "b"]
        @test all(get_names(e["surge"]) == get_names(orig_ts)[keep] for e in d.target)

        # a station that is only partly missing is an error, not silently dropped
        err = @test_throws ErrorException load(entry(partly; drop_missing_locations=true))
        @test occursin("partly missing", err.value.msg)

        # key validation: must be a Bool, and only for netcdf
        @test_throws ErrorException load(entry(full_missing; drop_missing_locations="yes"))
        @test_throws ErrorException load(
            entry(joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2");
                  format="jld2", variables=["stress_x"], drop_missing_locations=true))
        # false behaves like no key
        @test get_names(load(entry(src; drop_missing_locations=false)).target["surge"]) ==
              get_names(orig_ts)
    end

    @testset "events: stations must match across events" begin
        surge = joinpath(DATA_DIR, "surge_schureman_2011.nc")
        wind  = joinpath(DATA_DIR, "era5_wind_stress_2011_testing.jld2")
        io = Dict("input" => ["stress_x"], "target" => ["surge"])
        entry(path, fmt, vars, id; kwargs...) = merge(
            Dict{String,Any}("path" => path, "format" => fmt, "split" => "training",
                             "variables" => vars, "event" => id),
            Dict{String,Any}(string(k) => v for (k, v) in kwargs))
        message(files) = try
            load_data(Dict{String,Any}("files" => files, "model_io" => io)); "NO ERROR"
        catch err
            err isa ErrorException ? err.msg : rethrow()
        end

        # same stations, other order
        msg = message([entry(surge, "netcdf", ["surge"], "a"; locations=["VLISSGN", "HOEKVHLD"]),
                       entry(wind, "jld2", ["stress_x"], "a"),
                       entry(surge, "netcdf", ["surge"], "b"; locations=["HOEKVHLD", "VLISSGN"]),
                       entry(wind, "jld2", ["stress_x"], "b")])
        @test occursin("different order", msg)
        @test occursin("position 1", msg) && occursin("HOEKVHLD", msg)
        @test occursin("event \"b\"", msg)
        @test occursin("surge_schureman_2011.nc", msg)       # names the offending file
        @test occursin("`locations = [...]`", msg)           # says how to fix it

        # a station missing from the second event
        msg = message([entry(surge, "netcdf", ["surge"], "a"; locations=["VLISSGN", "HOEKVHLD"]),
                       entry(wind, "jld2", ["stress_x"], "a"),
                       entry(surge, "netcdf", ["surge"], "b"; locations=["VLISSGN"]),
                       entry(wind, "jld2", ["stress_x"], "b")])
        @test occursin("1 locations instead of 2", msg)
        @test occursin("missing: \"HOEKVHLD\"", msg)

        # an extra station in the second event
        msg = message([entry(surge, "netcdf", ["surge"], "a"; locations=["VLISSGN"]),
                       entry(wind, "jld2", ["stress_x"], "a"),
                       entry(surge, "netcdf", ["surge"], "b"; locations=["VLISSGN", "HOEKVHLD"]),
                       entry(wind, "jld2", ["stress_x"], "b")])
        @test occursin("not in the first event: \"HOEKVHLD\"", msg)

        # fails as soon as the mismatching event is loaded: the third event's file does
        # not exist, but the error is about event "b"
        msg = message([entry(surge, "netcdf", ["surge"], "a"; locations=["VLISSGN", "HOEKVHLD"]),
                       entry(wind, "jld2", ["stress_x"], "a"),
                       entry(surge, "netcdf", ["surge"], "b"; locations=["HOEKVHLD", "VLISSGN"]),
                       entry(wind, "jld2", ["stress_x"], "b"),
                       entry(joinpath(DATA_DIR, "does_not_exist.nc"), "netcdf", ["surge"], "c")])
        @test occursin("event \"b\"", msg) && occursin("different order", msg)
        @test !occursin("does not exist", msg)

        # same names at other coordinates (a station that moved in the second file)
        dir = joinpath(@isdefined(temp_dir) ? temp_dir : mktempdir(), "moved_station")
        mkpath(dir)
        moved = joinpath(dir, "surge_moved_station.nc")
        cp(surge, moved; force=true)
        chmod(moved, 0o666)
        NCDataset(moved, "a") do ds
            ds["station_x_coordinate"][2] = ds["station_x_coordinate"][2] + 1.0
        end
        msg = message([entry(surge, "netcdf", ["surge"], "a"),
                       entry(wind, "jld2", ["stress_x"], "a"),
                       entry(moved, "netcdf", ["surge"], "b"),
                       entry(wind, "jld2", ["stress_x"], "b")])
        @test occursin("other coordinates", msg) && occursin("1 of the 5", msg)
        @test occursin("HOEKVHLD", msg)
        # identical files are accepted
        @test message([entry(surge, "netcdf", ["surge"], "a"), entry(wind, "jld2", ["stress_x"], "a"),
                       entry(surge, "netcdf", ["surge"], "b"), entry(wind, "jld2", ["stress_x"], "b")]) == "NO ERROR"
    end

    @testset "_location_mismatch: concise for thousands of stations" begin
        mismatch = AIHydroPoints._location_mismatch
        mk(names; lon=Float64.(1:length(names))) = TimeSeries(
            zeros(Float32, length(names), 2), [DateTime(2020), DateTime(2020, 1, 2)],
            names, lon, zeros(length(names)), "q", "s")
        names = ["id_coast_glob_$(10000 + i)" for i in 1:1500]
        ref = mk(names)
        @test isnothing(mismatch(ref, ref))
        # coordinates within the tolerance are the same station
        @test isnothing(mismatch(mk(names; lon=Float64.(1:1500) .+ 1e-6), ref))
        # 300 stations missing and 5 extra: the message stays short and shows a few names
        other = mk(vcat(names[1:1200], ["extra_$i" for i in 1:5]))
        msg = mismatch(other, ref)
        @test occursin("1205 locations instead of 1500", msg)
        @test occursin("(and 297 more)", msg) && occursin("(and 2 more)", msg)
        @test length(msg) < 400
        # reversed order
        msg = mismatch(mk(reverse(names)), ref)
        @test occursin("different order", msg) && length(msg) < 300
        # moved stations
        msg = mismatch(mk(names; lon=Float64.(1:1500) .+ (1:1500 .<= 10)), ref)
        @test occursin("10 of the 1500", msg)
    end

    @testset "padded station names are trimmed (netcdf)" begin
        trim = AIHydroPoints._trim_location_names
        padded = TimeSeries(randn(Float32, 2, 3), DateTime(2020, 1, 1) .+ Hour.(0:2),
                            ["id_1" * " "^20, "id_2" * " "^20], [1.0, 2.0], [51.0, 52.0],
                            "waterlevel", "test")
        t = trim(padded)
        @test get_names(t) == ["id_1", "id_2"]
        @test get_values(t) == get_values(padded)
        @test get_longitudes(t) == get_longitudes(padded)
        # clean names: the very same object comes back
        @test trim(t) === t
    end

end
