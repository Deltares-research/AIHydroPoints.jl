using Dates
using TOML

# An event is an ordinary `Dict{String, TimeSeries}`; a dataset of events is a
# `Vector` of them. `load_data` returns such vectors for splits whose file entries
# have an `event` key.
const _EventData = Vector{<:Dict{String, TimeSeries}}

"""
    load_data(data_settings::Dict{String,Any}; base_dir::String=".")
        -> Dict{String, NamedTuple}

Load time series from files described by `data_settings` and return a dict
mapping each split label to a `NamedTuple`.

A split whose file entries have no `event` key is one continuous series:
`(input=Dict{String,TimeSeries}, target=Dict{String,TimeSeries})`.

A split whose file entries all have an `event` key holds several events. Entries
sharing an `event` id are merged into one event (one `Dict{String,TimeSeries}` with
its own time intersection), and the split returns
`(input=Vector{Dict{String,TimeSeries}}, target=Vector{Dict{String,TimeSeries}},
event_ids=Vector{String})`, ordered by first appearance in the file entries. Every
event must provide the same variables and the same location names (in the same
order). Mixing entries with and without `event` inside one split is an error, as is
an event id used in more than one split.

With `data_settings["common_locations"] = true` every variable is restricted, in all
splits and events together, to the locations that every event has (in the order of the
first one), see `_restrict_to_common_locations`. This is how locations that are dropped
per file, e.g. by `drop_constant_locations`, are made the same across events.

`base_dir` is the directory against which relative paths in the settings are
resolved (typically `dirname` of the TOML file).
"""
function load_data(data_settings::Dict{String,Any}; base_dir::String=".")
    haskey(data_settings, "files")    || error("load_data: data_settings missing \"files\".")
    haskey(data_settings, "model_io") || error("load_data: data_settings missing \"model_io\".")
    file_entries = data_settings["files"]
    model_io     = data_settings["model_io"]
    haskey(model_io, "input")  || error("load_data: model_io missing \"input\".")
    haskey(model_io, "target") || error("load_data: model_io missing \"target\".")
    input_vars   = model_io["input"]
    target_vars  = model_io["target"]
    common = get(data_settings, "common_locations", false)
    common isa Bool || error("load_data: \"common_locations\" must be true or false.")

    for (i, entry) in enumerate(file_entries)
        _validate_file_entry(entry, i)
    end

    _check_event_entries(file_entries)

    splits = unique(entry["split"] for entry in file_entries)

    result = Dict{String, NamedTuple}()
    for split in splits
        entries = filter(e -> e["split"] == split, file_entries)
        if haskey(first(entries), "event")
            result[split] = _load_event_split(entries, split, input_vars, target_vars, base_dir;
                                              check_locations = !common)
        else
            flat = Dict{String, TimeSeries}()
            for entry in entries
                _load_entry!(flat, entry, base_dir, "split \"$split\"")
            end
            flat = _intersect_times(flat, "split \"$split\"")
            input, target = _select_model_io(flat, input_vars, target_vars, "split \"$split\"")
            result[split] = (input=input, target=target)
        end
    end
    common && _restrict_to_common_locations!(result, splits)
    return result
end

# Keys permitted in a `[[data_settings.files]]` entry.
const _FILE_ENTRY_KEYS = Set(["path", "format", "split", "variables",
                              "locations", "timerange", "source", "event",
                              "drop_missing_locations", "drop_constant_locations",
                              "missing_value"])

function _validate_file_entry(entry::AbstractDict, i::Integer)
    for req in ("path", "format", "split", "variables")
        haskey(entry, req) ||
            error("load_data: file entry #$i is missing required key \"$req\".")
    end
    unknown = setdiff(Set(String(k) for k in keys(entry)), _FILE_ENTRY_KEYS)
    isempty(unknown) || error(
        "load_data: file entry #$i has unknown key(s): " *
        join(sort!(collect(unknown)), ", ") *
        ". Allowed: " * join(sort!(collect(_FILE_ENTRY_KEYS)), ", ") * ".")
    if haskey(entry, "event")
        (entry["event"] isa AbstractString && !isempty(entry["event"])) || error(
            "load_data: file entry #$i has an invalid \"event\"; " *
            "it must be a non-empty string.")
    end
    if haskey(entry, "drop_missing_locations")
        entry["drop_missing_locations"] isa Bool || error(
            "load_data: file entry #$i has an invalid \"drop_missing_locations\"; " *
            "it must be true or false.")
        entry["drop_missing_locations"] && entry["format"] != "netcdf" && error(
            "load_data: file entry #$i sets \"drop_missing_locations\", which is only " *
            "supported for format = \"netcdf\" (got \"$(entry["format"])\").")
    end
    if haskey(entry, "drop_constant_locations")
        entry["drop_constant_locations"] isa Bool || error(
            "load_data: file entry #$i has an invalid \"drop_constant_locations\"; " *
            "it must be true or false.")
    end
    if haskey(entry, "missing_value")
        (entry["missing_value"] isa Real && !(entry["missing_value"] isa Bool)) || error(
            "load_data: file entry #$i has an invalid \"missing_value\"; it must be a number.")
        get(entry, "drop_missing_locations", false) === true || error(
            "load_data: file entry #$i sets \"missing_value\", which only works together " *
            "with \"drop_missing_locations = true\".")
    end
    return nothing
end

# A split is either all-events or no-events, and an event id belongs to one split.
function _check_event_entries(file_entries)
    event_split = Dict{String,String}()
    for split in unique(e["split"] for e in file_entries)
        entries = filter(e -> e["split"] == split, file_entries)
        has_event = [haskey(e, "event") for e in entries]
        any(has_event) && !all(has_event) && error(
            "load_data: split \"$split\" mixes file entries with and without an " *
            "\"event\" key. Give every entry of the split an \"event\", or none.")
        all(has_event) || continue
        for e in entries
            prev = get!(event_split, e["event"], split)
            prev == split || error(
                "load_data: event \"$(e["event"])\" is used in more than one split " *
                "(\"$prev\" and \"$split\").")
        end
    end
    return nothing
end

"""
    load_data(toml_path::String) -> Dict{String, NamedTuple}

Convenience method: parse TOML from `toml_path` and call `load_data` with
`base_dir = dirname(toml_path)`.
"""
function load_data(toml_path::String)
    settings = TOML.parsefile(toml_path)
    load_data(settings["data_settings"]; base_dir=dirname(abspath(toml_path)))
end

# ── Internal helpers ──────────────────────────────────────────────────────────

function _load_entry!(flat::Dict{String,TimeSeries}, entry::Dict{String,Any}, base_dir::String,
                      context::AbstractString="")
    format    = entry["format"]
    raw_path  = entry["path"]
    path      = isabspath(raw_path) ? raw_path : joinpath(base_dir, raw_path)
    variables = _parse_variables(entry["variables"])

    if format == "noos"
        source     = entry["source"]
        collection = NoosTimeSeriesCollection(path)
        for (name, as) in variables
            ts = get_series_from_collection(collection, source, name)
            _set_variable!(flat, as, _prepare_series(ts, entry), context)
        end
    else
        drop_missing = get(entry, "drop_missing_locations", false)
        missing_value = get(entry, "missing_value", nothing)
        for (name, as) in variables
            ts = _load_variable(format, path, name; drop_missing_locations=drop_missing,
                                missing_value=missing_value)
            _set_variable!(flat, as, _prepare_series(ts, entry), context)
        end
    end
end

# Convert to a `TimeSeries`, drop constant locations if asked, then apply the
# `timerange` / `locations` filters of the entry.
function _prepare_series(ts, entry::Dict{String,Any})
    ts = ts isa TimeSeries ? ts : TimeSeries(ts)
    get(entry, "drop_constant_locations", false) && (ts = _drop_constant_locations(ts))
    return _apply_filters(ts, entry)
end

# Leave out the locations whose value is exactly the same at every time, e.g. model
# output points that only hold a fill value or a bed level. Returns `ts` itself when
# there are none (or fewer than two times, where everything is constant).
function _drop_constant_locations(ts::TimeSeries)
    vals = get_values(ts)
    size(vals, 2) < 2 && return ts
    constant = vec(all(vals .== vals[:, 1:1]; dims=2))
    any(constant) || return ts
    all(constant) && error(
        "load_data: \"drop_constant_locations\" would drop every location of " *
        "\"$(get_quantity(ts))\": all values are constant over time.")
    keep = findall(.!constant)
    return TimeSeries(vals[keep, :], get_times(ts), get_names(ts)[keep],
                      get_longitudes(ts)[keep], get_latitudes(ts)[keep],
                      get_quantity(ts), get_source(ts))
end

# A variable provided twice within one split/event would silently overwrite the first.
function _set_variable!(flat::Dict{String,TimeSeries}, as::AbstractString, ts::TimeSeries,
                        context::AbstractString)
    haskey(flat, as) && error(
        "load_data: variable \"$as\" is provided by more than one file entry in $context. " *
        "Use \"as\" to give each variable a distinct name.")
    flat[as] = ts
    return nothing
end

# Pick the model_io variables out of `flat`; `context` names the split/event in errors.
function _select_model_io(flat::Dict{String,TimeSeries}, input_vars, target_vars,
                          context::AbstractString)
    for (role, vars) in (("input", input_vars), ("target", target_vars))
        for k in vars
            haskey(flat, k) || error(
                "load_data: variable \"$k\" declared in model_io.$role is not " *
                "provided by any file in $context.")
        end
    end
    input  = Dict{String, TimeSeries}(k => flat[k] for k in input_vars)
    target = Dict{String, TimeSeries}(k => flat[k] for k in target_vars)
    return input, target
end

# Load every event of one split. Entries sharing an "event" id form one event.
# Each event is checked against the first one right after it is loaded, so a mismatch
# is reported before the remaining (possibly large) files are read. With
# `check_locations = false` the check is left to `_restrict_to_common_locations!`.
function _load_event_split(entries, split::AbstractString, input_vars, target_vars,
                           base_dir::String; check_locations::Bool=true)
    event_ids = unique(String(e["event"]) for e in entries)
    inputs  = Vector{Dict{String,TimeSeries}}()
    targets = Vector{Dict{String,TimeSeries}}()
    for id in event_ids
        context = "event \"$id\" of split \"$split\""
        event_entries = filter(e -> e["event"] == id, entries)
        flat = Dict{String, TimeSeries}()
        for entry in event_entries
            _load_entry!(flat, entry, base_dir, context)
        end
        flat = _intersect_times(flat, context)
        input, target = _select_model_io(flat, input_vars, target_vars, context)
        if check_locations && !isempty(inputs)
            files = join(("\"$(e["path"])\"" for e in event_entries), ", ")
            loc = "$context (file$(length(event_entries) > 1 ? "s" : ""): $files)"
            for (role, ref, new) in (("input", first(inputs), input),
                                     ("target", first(targets), target))
                for (k, ts) in new
                    problem = _location_mismatch(ts, ref[k])
                    isnothing(problem) || error(
                        "load_data: $role variable \"$k\" in $loc has different " *
                        "locations than in event \"$(first(event_ids))\": $problem. " *
                        _EVENT_LOCATIONS_HINT)
                end
            end
        end
        push!(inputs, input)
        push!(targets, target)
    end
    return (input=inputs, target=targets, event_ids=event_ids)
end

const _EVENT_LOCATIONS_HINT =
    "All events must have the same locations (names and coordinates) in the same order; " *
    "select a common set in a fixed order with `locations = [...]` on every file entry, " *
    "or set `common_locations = true` in [data_settings] to use the locations that all " *
    "events have."

"""
    _restrict_to_common_locations!(result, splits)

For every variable, keep only the locations that are present in **all** events of all
splits (a continuous split counts as one event), in the order of the first one, and
check afterwards that the events of a split agree (names, order, coordinates).  Works per
variable, so inputs and targets may still have different locations.  Errors when a
variable has no location in common.  Modifies `result` (the dict returned by
`load_data`) in place.
"""
function _restrict_to_common_locations!(result::Dict{String,NamedTuple}, splits)
    dicts(nt, role) = getfield(nt, role) isa Dict ? [getfield(nt, role)] : getfield(nt, role)
    # per (role, variable): the locations every event has, in the order of the first event
    common = Dict{Tuple{Symbol,String},Vector{String}}()
    for role in (:input, :target)
        for k in keys(first(dicts(result[first(splits)], role)))
            lists = [get_names(d[k]) for s in splits for d in dicts(result[s], role)]
            names = copy(first(lists))
            for l in lists[2:end]
                names = filter(in(Set(l)), names)
            end
            isempty(names) && error(
                "load_data: with \"common_locations\" the $role variable \"$k\" has no " *
                "location that every event has.")
            common[(role, k)] = names
        end
    end
    for s in splits
        nt = result[s]
        restricted = map((:input, :target)) do role
            map(dicts(nt, role)) do d
                Dict{String,TimeSeries}(k => (get_names(ts) == common[(role, k)] ? ts :
                                              select_locations_by_names(ts, common[(role, k)]))
                                        for (k, ts) in d)
            end
        end
        input, target = nt.input isa Dict ? (only(restricted[1]), only(restricted[2])) :
                                            (restricted[1], restricted[2])
        result[s] = merge(nt, (input=input, target=target))
        if input isa Vector
            ids = nt.event_ids
            for (role, evs) in (("input", input), ("target", target)), i in 2:length(evs), k in keys(evs[i])
                problem = _location_mismatch(evs[i][k], evs[1][k])
                isnothing(problem) || error(
                    "load_data: $role variable \"$k\" in event \"$(ids[i])\" of split " *
                    "\"$s\" has different locations than in event \"$(ids[1])\" even " *
                    "after \"common_locations\": $problem.")
            end
        end
    end
    return result
end

# First few elements of `v` for an error message, e.g. `"a", "b", "c" (and 12 more)`.
function _preview(v::AbstractVector, n::Integer=3)
    shown = join(("\"$x\"" for x in first(v, n)), ", ")
    return length(v) > n ? "$shown (and $(length(v) - n) more)" : shown
end

"""
    _location_mismatch(ts::TimeSeries, ref::TimeSeries) -> Union{Nothing,String}

Describe, in a short sentence, how the locations of `ts` differ from those of `ref`
(different count, missing or extra names, the same names in another order, or the same
names at other coordinates), or `nothing` when they are the same locations in the same
order.  Never lists more than a few names, so it stays readable for thousands of
stations.  Coordinates are compared to within `1e-4` degrees.
"""
function _location_mismatch(ts::TimeSeries, ref::TimeSeries)
    names, ref_names = get_names(ts), get_names(ref)
    if names != ref_names
        missing_names = setdiff(ref_names, names)
        extra_names   = setdiff(names, ref_names)
        if isempty(missing_names) && isempty(extra_names) && length(names) == length(ref_names)
            i = findfirst(names .!= ref_names)
            return "the same $(length(names)) locations in a different order (first " *
                   "difference at position $i: \"$(names[i])\" vs \"$(ref_names[i])\")"
        end
        problem = "$(length(names)) locations instead of $(length(ref_names))"
        isempty(missing_names) || (problem *= "; missing: " * _preview(missing_names))
        isempty(extra_names)   || (problem *= "; not in the first event: " * _preview(extra_names))
        return problem
    end
    moved = findall(.!(isapprox.(get_longitudes(ts), get_longitudes(ref); atol=1e-4) .&
                       isapprox.(get_latitudes(ts),  get_latitudes(ref);  atol=1e-4)))
    isempty(moved) && return nothing
    i = first(moved)
    return "$(length(moved)) of the $(length(names)) locations have other coordinates, " *
           "e.g. \"$(names[i])\" at ($(get_longitudes(ts)[i]), $(get_latitudes(ts)[i])) " *
           "instead of ($(get_longitudes(ref)[i]), $(get_latitudes(ref)[i]))"
end

function _apply_filters(ts, entry::Dict{String,Any})
    if haskey(entry, "timerange")
        tr = entry["timerange"]
        ts = select_timespan(ts, DateTime(tr[1]), DateTime(tr[2]))
    end
    if haskey(entry, "locations")
        ts = select_locations_by_names(ts, entry["locations"])
    end
    return ts
end

function _parse_variables(variables::Vector)
    map(variables) do v
        if v isa String
            (v, v)
        else
            (v["name"], get(v, "as", v["name"]))
        end
    end
end

function _load_variable(format::String, path::String, varname::String;
                        drop_missing_locations::Bool=false, missing_value=nothing)
    if format == "netcdf"
        ts = drop_missing_locations ?
             _load_netcdf_dropping_missing(path, varname; missing_value=missing_value) :
             TimeSeries(NetCDFTimeSeries(path, varname))
        return _trim_location_names(ts)
    elseif format == "jld2"
        return JLD2TimeSeries(path, varname=varname)
    else
        error("Unknown format: \"$format\". Supported: \"netcdf\", \"jld2\", \"noos\"")
    end
end

# Fixed-width station names in NetCDF files can be padded with trailing whitespace
# (e.g. 256 characters), which ends up in output file names. Returns `ts` itself when
# no name needs trimming.
function _trim_location_names(ts::TimeSeries)
    names = get_names(ts)
    trimmed = String.(rstrip.(names))
    trimmed == names && return ts
    return TimeSeries(get_values(ts), get_times(ts), trimmed, get_longitudes(ts),
                      get_latitudes(ts), get_quantity(ts), get_source(ts))
end

# Read a NetCDF variable, leaving out the locations whose values are missing at every
# time (equal to the file's fill value), which `TimeSeries(NetCDFTimeSeries(...))`
# refuses to convert. `missing_value` additionally counts that number as missing, for
# variables whose file has no fill-value attribute (e.g. a literal -999). A location
# that is only partly missing is an error.
function _load_netcdf_dropping_missing(path::String, varname::String; missing_value=nothing)
    nts = NetCDFTimeSeries(path, varname)
    try
        raw      = nts.nc[nts.quantity][:, :]          # (locations, times), may hold `missing`
        gap      = isnothing(missing_value) ? ismissing.(raw) :
                   map(x -> ismissing(x) || x == missing_value, raw)
        all_miss = vec(all(gap; dims=2))
        partial  = vec(any(gap; dims=2)) .& .!all_miss
        names    = get_names(nts)
        any(partial) && error(
            "load_data: variable \"$varname\" in $path has locations that are only partly " *
            "missing, e.g. \"$(names[findfirst(partial)])\" ($(count(partial)) in total). " *
            "\"drop_missing_locations\" only drops locations missing at every time.")
        keep = findall(.!all_miss)
        isempty(keep) && error(
            "load_data: variable \"$varname\" in $path is missing at every location.")
        return TimeSeries(Float32.(raw[keep, :]), get_times(nts), names[keep],
                          get_longitudes(nts)[keep], get_latitudes(nts)[keep],
                          get_quantity(nts), get_source(nts))
    finally
        close(nts.nc)
    end
end

function _intersect_times(flat::Dict{String,TimeSeries}, context::AbstractString="")
    isempty(flat) && return flat
    t_start = maximum(get_times(ts)[1]   for ts in values(flat))
    t_end   = minimum(get_times(ts)[end] for ts in values(flat))
    if t_start > t_end
        loc = isempty(context) ? "" : " in $context"
        error("load_data: files$loc have no overlapping time window " *
              "(latest start $t_start is after earliest end $t_end).")
    end
    return Dict(k => select_timespan(ts, t_start, t_end) for (k, ts) in flat)
end
