cd(@__DIR__)

# activate the environment
using Pkg
Pkg.activate("../..")
# Load required packages
using Dates
using MultiTimeSeries.NCDatasets
using NCDatasets.CommonDataModel: @select

# %%

fn_waterlevel = "markermeer_waterlevel.nc"
fn_meerpeil = "markermeer_meerpeil.nc"
fn_meerpeilcorr = "markermeer_waterlevel_meerpeilcorr.nc"
fn_forcing = "markermeer_forcing.nc"

out_dir = joinpath("..", "..", "test_data")

tstart = DateTime("2020-01-01T00:00:00")
tend = DateTime("2021-01-01T00:00:00")

# %%

function select_timerange(ds, fn_new, tstart, tend)
    idx = findall(tstart .<= ds["time"][:] .<= tend)

    ds_out = Dataset(fn_new, "c", attrib=ds.attrib)

    for (dimname, dim) in ds.dim
        if dimname == "time"
            defDim(ds_out, dimname, length(idx))
        else
            defDim(ds_out, dimname, dim)
        end
    end

    for (varname, var) in ds
        println("Processing variable: ", varname)
        dims = dimnames(var)

        if "time" in dims
            timedim = findfirst(isequal("time"), dims)
            inds = ntuple(i -> i == timedim ? idx : Colon(), length(dims)) |> collect


            defVar(ds_out, varname, ds[varname][inds...], dims, attrib=var.attrib)
        else
            defVar(ds_out, varname, ds[varname], dims, attrib=var.attrib)
        end
        
    end
    
    return ds_out

end

# %%

ds_waterlevel = NCDataset(fn_waterlevel)
ds_meerpeil = NCDataset(fn_meerpeil)
ds_meerpeilcorr = NCDataset(fn_meerpeilcorr)
ds_forcing = NCDataset(fn_forcing)

# %%

ds_waterlevel_crop = select_timerange(ds_waterlevel, joinpath(out_dir, "markermeer_waterlevel_2020.nc"), tstart, tend)
ds_meerpeil_crop = select_timerange(ds_meerpeil, joinpath(out_dir, "markermeer_meerpeil_2020.nc"), tstart, tend)
ds_meerpeilcorr_crop = select_timerange(ds_meerpeilcorr, joinpath(out_dir, "markermeer_waterlevel_meerpeilcorr_2020.nc"), tstart, tend)
ds_forcing_crop = select_timerange(ds_forcing, joinpath(out_dir, "markermeer_forcing_2020.nc"), tstart, tend)

close(ds_waterlevel)
close(ds_meerpeil)
close(ds_meerpeilcorr)
close(ds_forcing)
close(ds_waterlevel_crop)
close(ds_meerpeil_crop)
close(ds_meerpeilcorr_crop)
close(ds_forcing_crop)