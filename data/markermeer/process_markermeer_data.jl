cd(@__DIR__)

# activate the environment
using Pkg
Pkg.activate("../..")
# Load required packages
using MultiTimeSeries.NCDatasets
using NCDatasets.CommonDataModel: @select

# %%

fn = "p:\\11212785-aiwam\\markermeer\\test_full_period_v2b_his.nc"

out_forcing_fn = "./markermeer_forcing.nc"
out_waterlevel_fn = "./markermeer_waterlevel.nc"

station_names = ["MM_LMW-H_Edam", 
                "YR_LMW_Schellingwouderbrug",
                "MM_LMW-H_Houtrib-Zuid",
                "check_Nijkerk_mod",
                "check_Krabbersgat_Zuid",
                "YR_LMW-H_Hollandse-Brug"]

var_names = ["waterlevel", "tausx", "tausy", "windx", "windy", "patm"]

naming_dict = Dict("waterlevel" => "surge",
                   "tausx" => "stress_x",
                   "tausy" => "stress_y",
                   "windx" => "wind_x",
                   "windy" => "wind_y",
                   "patm" => "pressure")

# %%

ds = NCDataset(fn)

# %%

idx = findall(x -> x in station_names, replace.(String.(eachcol(ds["station_name"])), "\0" => ""))

# %%

ds_forcing = NCDataset(out_forcing_fn, "c", attrib = ds.attrib)

defDim(ds_forcing, "time", length(ds["time"]))
defDim(ds_forcing, "station", length(station_names))

defVar(ds_forcing, "time", ds["time"][:], ("time",), attrib=ds["time"].attrib)
defVar(ds_forcing, "station_name", station_names, ("station",), attrib=ds["station_name"].attrib)

defVar(ds_forcing, "station_x_coordinate", ds["station_x_coordinate"][idx], ("station",), attrib=ds["station_x_coordinate"].attrib)
defVar(ds_forcing, "station_y_coordinate", ds["station_y_coordinate"][idx], ("station",), attrib=ds["station_y_coordinate"].attrib)

for var in var_names
    if var == "waterlevel"
        continue
    end
    defVar(ds_forcing, naming_dict[var], ds[var][idx, :], ("station", "time"), attrib=ds[var].attrib)
end

close(ds_forcing)

# %%

ds_waterlevel = NCDataset(out_waterlevel_fn, "c", attrib = ds.attrib)

defDim(ds_waterlevel, "time", length(ds["time"]))
defDim(ds_waterlevel, "station", length(station_names))

defVar(ds_waterlevel, "time", ds["time"][:], ("time",), attrib=ds["time"].attrib)
defVar(ds_waterlevel, "station_name", station_names, ("station",), attrib=ds["station_name"].attrib)

defVar(ds_waterlevel, "station_x_coordinate", ds["station_x_coordinate"][idx], ("station",), attrib=ds["station_x_coordinate"].attrib)
defVar(ds_waterlevel, "station_y_coordinate", ds["station_y_coordinate"][idx], ("station",), attrib=ds["station_y_coordinate"].attrib)

defVar(ds_waterlevel, naming_dict["waterlevel"], ds["waterlevel"][idx, :], ("station", "time"), attrib=ds["waterlevel"].attrib)

close(ds_waterlevel)
# %% Apply meerpeil correction to data

fn_meerpeil = "averaged_waterlevel_4locations.txt"
fn_waterlevel = "./markermeer_waterlevel.nc"

ds_waterlevel = NCDataset(fn_waterlevel)

meerpeil = parse.(Float32, readlines(fn_meerpeil))

# %%
using NCDatasets
ds = NCDataset("markermeer_waterlevel_meerpeilcorr.nc","c", attrib = Dict(
    "institution"               => "Deltares",
    "references"                => "https://www.deltares.nl",
    "source"                    => "1.2.184.16121e1c11da6767019cb454759df52aec1670fe, model",
    "history"                   => "Created on 2026-06-29T12:13:15+0200, D-Flow FM",
    "date_created"              => "2026-06-29T12:13:15+0200",
    "date_modified"             => "2026-06-29T12:13:15+0200",
    "Conventions"               => "CF-1.5 Deltares-0.1 ACDD-1.3",
    "uuid"                      => "3bbe4d95-d591-48fc-8868-9edd148564c2",
    "time_coverage_start"       => "2019-12-01T00:00:00+00:00",
    "time_coverage_end"         => "2024-04-30T23:00:00+00:00",
    "time_coverage_duration"    => "P1612DT23H0M0S",
    "time_coverage_resolution"  => "P0000-00-00T00:10:00",
))

# Dimensions

ds.dim["time"] = 232267
ds.dim["station"] = 6

# Declare variables

nctime = defVar(ds,"time", Float64, ("time",), attrib = Dict(
    "units"                     => "seconds since 2017-11-15 00:00:00 +00:00",
    "_FillValue"                => -999.0,
    "standard_name"             => "time",
    "bounds"                    => "time_bds",
))

ncstation_name = defVar(ds,"station_name", String, ("station",), attrib = Dict(
    "cf_role"                   => "timeseries_id",
    "long_name"                 => "name of observation station",
))

ncstation_x_coordinate = defVar(ds,"station_x_coordinate", Float64, ("station",), attrib = Dict(
    "long_name"                 => "x-coordinate",
    "_FillValue"                => -999.0,
    "units"                     => "m",
    "standard_name"             => "projection_x_coordinate",
))

ncstation_y_coordinate = defVar(ds,"station_y_coordinate", Float64, ("station",), attrib = Dict(
    "long_name"                 => "y-coordinate",
    "_FillValue"                => -999.0,
    "units"                     => "m",
    "standard_name"             => "projection_y_coordinate",
))

ncsurge = defVar(ds,"surge", Float64, ("station", "time"), attrib = Dict(
    "coordinates"               => "station_x_coordinate station_y_coordinate station_name",
    "long_name"                 => "water level",
    "units"                     => "m",
    "grid_mapping"              => "projected_coordinate_system",
    "_FillValue"                => -999.0,
    "geometry"                  => "station_geom",
    "standard_name"             => "sea_surface_height",
    "cell_methods"              => "time: point",
))


# Define variables

nctime[:] = ds_waterlevel["time"]
ncstation_name[:] = ds_waterlevel["station_name"]
ncstation_x_coordinate[:] = ds_waterlevel["station_x_coordinate"]
ncstation_y_coordinate[:] = ds_waterlevel["station_y_coordinate"]
ncsurge[:,:] = ds_waterlevel["surge"] .- reshape(meerpeil,1,:)

close(ds)

 # %%

ds_meerpeil = NCDataset("markermeer_meerpeil.nc","c", attrib = Dict(
    "institution"               => "Deltares",
    "references"                => "https://www.deltares.nl",
    "source"                    => "1.2.184.16121e1c11da6767019cb454759df52aec1670fe, model",
    "history"                   => "Created on 2026-06-29T12:13:15+0200, D-Flow FM",
    "date_created"              => "2026-06-29T12:13:15+0200",
    "date_modified"             => "2026-06-29T12:13:15+0200",
    "Conventions"               => "CF-1.5 Deltares-0.1 ACDD-1.3",
    "time_coverage_start"       => "2019-12-01T00:00:00+00:00",
    "time_coverage_end"         => "2024-04-30T23:00:00+00:00",
    "time_coverage_duration"    => "P1612DT23H0M0S",
    "time_coverage_resolution"  => "P0000-00-00T00:10:00",
))

ds_meerpeil.dim["time"] = 232267
ds_meerpeil.dim["station"] = 1   # single "station" so NetCDFTimeSeries can read it


nctime_meerpeil = defVar(ds_meerpeil,"time", Float64, ("time",), attrib = Dict(
    "units"                     => "seconds since 2017-11-15 00:00:00 +00:00",
    "_FillValue"                => -999.0,
    "standard_name"             => "time",
    "bounds"                    => "time_bds",
))

ncstation_name_meerpeil = defVar(ds_meerpeil,"station_name", String, ("station",), attrib = Dict(
    "cf_role"                   => "timeseries_id",
    "long_name"                 => "name of observation station",
))

ncstation_x_meerpeil = defVar(ds_meerpeil,"station_x_coordinate", Float64, ("station",), attrib = Dict(
    "long_name"                 => "x-coordinate",
    "_FillValue"                => -999.0,
    "units"                     => "m",
    "standard_name"             => "projection_x_coordinate",
))

ncstation_y_meerpeil = defVar(ds_meerpeil,"station_y_coordinate", Float64, ("station",), attrib = Dict(
    "long_name"                 => "y-coordinate",
    "_FillValue"                => -999.0,
    "units"                     => "m",
    "standard_name"             => "projection_y_coordinate",
))

ncmeerpeil = defVar(ds_meerpeil,"surge", Float64, ("station", "time"), attrib = Dict(
    "coordinates"               => "station_x_coordinate station_y_coordinate station_name",
    "long_name"                 => "average lake level",
    "units"                     => "m",
    "grid_mapping"              => "projected_coordinate_system",
    "_FillValue"                => -999.0,
    "geometry"                  => "station_geom",
    "standard_name"             => "water_level",
    "cell_methods"              => "time: point",
))

nctime_meerpeil[:] = ds_waterlevel["time"]
ncstation_name_meerpeil[:] = ["meerpeil"]
# Location of the lake average: mean of the station coordinates
ncstation_x_meerpeil[:] = [sum(ds_waterlevel["station_x_coordinate"][:]) / length(ds_waterlevel["station_x_coordinate"][:])]
ncstation_y_meerpeil[:] = [sum(ds_waterlevel["station_y_coordinate"][:]) / length(ds_waterlevel["station_y_coordinate"][:])]
ncmeerpeil[:,:] = reshape(meerpeil, 1, :)

close(ds_meerpeil)