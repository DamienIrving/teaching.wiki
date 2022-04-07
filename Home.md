
```text
attributes.py
-------------

lat_dim = {
    "standard_name": "latitude",
    "long_name" : "Latitude",
    "units": "degrees_north",
    "axis": "Y",
}
    
lon_dim = {
    "standard_name": "longitude",
    "long_name" : "Longitude",
    "units": "degrees_east",
    "axis": "X",
}

time_dim = {
    "standard_name": "time",
    "long_name" : "time",
    "units": "days",
    "Calendar":"standard"
    "axis:" "T",
}

data_month_dim = {
    "standard_name": "time",
    "long_name" : "time",
    "units": "days",
    "cell methods":"mean",
}

global = {
#    "author:"
#    "version:"
#    "Owner:"
#    "funding source:"
#    "License:"
#    "UUID:"
#    "Citation data:"
#    "Citation paper:"
#    "Creation date:"
#    "Peer review:"
#    "Repository URL:"
#    "Author organisation:"
#    "author_organisation_email:"
#    "Description:"
    "Conventions": "CF-1.7",
    "title": "Quantile-Quantile scaling",
    "institution": "CSIRO",
    "contact": "raktima.dey@csiro.au",
}



run_qqscale.py
--------------

# argparse

## historical data
/g/data/rr3/CMIP5/output1/CSIRO-BOM/ACCESS1-3/historical/day/atmos/day/r1i1p1/latest/tasmax/tasmax_day_ACCESS1-3_historical_r1i1p1_20000101-20051231.nc

## future data
/g/data/rr3/CMIP5/output1/CSIRO-BOM/ACCESS1-3/rcp45/day/atmos/day/r1i1p1/latest/tasmax/tasmax_day_ACCESS1-3_rcp45_r1i1p1_20060101-20301231.nc

## obs
/g/data/zv2/agcd/v1/tmax/mean/r005/01day/agcd_v1_tmax_mean_r005_daily_'{i}'.nc  # 1981-2000

## time bounds
start_year_hist='1975-01-01'
end_year_hist='2005-12-31'
start_year_fut='2021-01-01'
end_year_fut='2040-12-31'
start_year_obs='1981-01-01'
end_year_obs='1985-12-31'

## month
#month_of_year_to_process = [1,2,3,4,5,6,7,8,9,10,11,12]
month_of_year_to_process = [1]

## bias correction
bias_correction_method = 'additive'
#bias_correction_method = 'multiplicative'

## outfile
output_dir+"/monthly_bias_adjusted_values"+str(this_month)+".nc"


# main

ds_obs=xr.open_mfdataset(input_obs_dir+'*.nc')
ds_obs=ds_obs.rename({'tmax':'tasmax'})
start_year_obs='1981-01-01'
end_year_obs='1985-12-31'
ds_obs_period=ds_obs.sel(time=slice(start_year_obs, end_year_obs)).load()#, lat=slice(-25, -15), lon=slice(110,120)).load()

ds_mod=xr.open_mfdataset(input_mod_dir+'tasmax_day_ACCESS1-3_historical*.nc',chunks={"lat":20,"lon":20})
#ds_mod_hist=ds_mod.sel(time=slice(start_year_hist, end_year_hist),lat=slice(ds_obs_period.lat.min('lat'), ds_obs_period.lat.max('lat')), lon=slice(ds_obs_period.lon.min('lon'), ds_obs_period.lon.max('lon'))).load()
#ds_mod_fut=xr.open_mfdataset(input_mod_dir+'tasmax_day_ACCESS1-3_rcp45*.nc',chunks={"lat":20,"lon":20}).sel(time=slice(start_year_fut, end_year_fut),lat=slice(ds_obs_period.lat.min('lat'), ds_obs_period.lat.max('lat')), lon=slice(ds_obs_period.lon.min('lon'), ds_obs_period.lon.max('lon'))).load()
ds_mod_hist=ds_mod.sel(time=slice(start_year_hist, end_year_hist)).load()
ds_mod_fut=xr.open_mfdataset(input_mod_dir+'tasmax_day_ACCESS1-3_rcp45*.nc',chunks={"lat":20,"lon":20}).sel(time=slice(start_year_fut, end_year_fut)).load()

for this_month in month_of_year_to_process:
    ds_qqscale=qqscale_calculation(ds_mod_hist,ds_mod_fut,ds_obs_period,this_month)
    output_file = output_dir+"/monthly_bias_adjusted_values"+str(this_month)+".nc"
    #ds_qqscale.to_netcdf(outfile) 



def calc_percentiles(ds, percentiles):
    """Calculate percentiles"""
    
    ds = ds.chunk(chunks={"lat": 10, "lon": 10, "time": -1})
    ds_perc = ds.quantile(
        percentiles,
        dim="time",
        interpolation="linear",
        keep_attrs=True,
        skipna=True
    ).compute()
    
    return ds_prec


def bias_correction(
    ds_obs_month,
    ds_obs_month_perc,
    ds_hist_month_perc_interp,
    ds_fut_month_perc_interp,
    method
):
    """Bias correction"""
    
    if method == "additive":
        op = operator.sub
    elif method == "multiplicative":
        op = operator.truediv
    else:
        raise ValueError(f"Unrecognised bias removal method: {method}")
    change_month = op(ds_fut_month_perc_interp, ds_hist_month_perc_interp)
    change_month_stack = change_month.stack(z={"lat", "lon"})

    ds_obs_month_ranked = ds_obs_month.load().rank(dim="time", pct=True, keep_attrs=True) * 100
    ds_obs_month_loc = ds_obs_month_ranked.round()
    ds_obs_month_perc_stack = ds_obs_month_perc.stack(z={"lat", "lon"})
    ds_obs_month_loc_stack = ds_obs_month_loc.stack(z={"lat", "lon"})
    ds_obs_month_stack = ds_obs_month['tasmax'].stack(z={"lat", "lon"})

    temp_var = np.zeros(np.shape(ds_obs_month_loc_stack))
    temp_var = xr.DataArray(data=temp_var, dims=["time", "z"], coords=ds_obs_month_loc_stack.coords)
    
    logging.info("Applying the change factor ...')
    for tt in range(ds_obs_month_stack.time.size):
        if (tt+1) % 10 == 0:
            print("{0} of {1}".format(tt+1, len(ds_obs_month_stack.time)))
        temp_var1 = ds_obs_month_loc_stack[tt,:].astype(int).drop("z")
        temp_var2 = temp_var1.where(temp_var1 < 100, 99)
        temp_var3 = change_month_stack.drop('z')[temp_var1, :]
        change_factor = (ds_obs_month_stack[tt,:] - ds_obs_month_perc_stack[temp_var2, :])
            / (ds_obs_month_perc_stack[temp_var2+1, :] - ds_mon_obs_month_perc_stack[temp_var2, :])
        change_factor_updated = (1 - change_factor) * temp_var3 + change_factor * change_month_stack[temp_var2+1, :]
        change_factor_updated = change_factor_updated.fillna(0)
        temp_var4 = ds_obs_month_stack[tt,:] + change_factor_updated
        temp_var[tt,:] = temp_var4.drop({'z'})       
    ds_obs_month_adjusted = temp_var.unstack()
        
    ratio1 = ds_obs_month_adjusted.mean('time') - ds_obs_month.mean('time')
    ratio2 = ds_fut_month_mean_interp - ds_hist_month_mean_interp
    bias_factor = ratio2 - ratio1
    MO_corrected = ds_obs_month_adjusted + bias_factor
    time_axis = temp_var.unstack()['time']

    return MO_corrected, change_month, time_axis 


def qqscale_calculation(model_hist_data, model_fut_data, obs_data, this_month, variable, bias_method, mode=None):
    """Quantile-quantile scaling.
    
    Parameters
    ----------
    Data arrays with just the variable of interest.
    
    """
    
    time_start = time.perf_counter()
    lats = ds_obs_period.lat.values
    lons = ds_obs_period.lon.values
    percentiles = xr.DataArray(np.linspace(0, 1, num=101))
    
    logging.info('Processing historical model data ...')
    hist_mon_selection = model_hist_data.time.dt.month.isin([this_month])
    ds_hist_month = model_hist_data.sel(time=hist_mon_selection)
    ds_hist_month_mean = ds_hist_month.mean('time')
    ds_hist_month_mean_interp = ds_hist_month_mean.interp(lat=lats, lon=lons, kwargs={"fill_value": "extrapolate"}) 
    ds_hist_month_perc = calc_percentiles(ds_hist_month, percentiles)
    ds_hist_month_perc_interp = ds_hist_month_perc.interp(lat=lats, lon=lons, kwargs={"fill_value": "extrapolate"})
    
    logging.info('Processing future model data ...')
    fut_mon_selection = model_fut_data.time.dt.month.isin([this_month])
    ds_fut_month = model_fut_data.sel(time=fut_mon_selection)
    ds_fut_month_mean = ds_fut_month.mean('time')
    ds_fut_month_mean_interp = ds_fut_month_mean.interp(lat=lats, lon=lons, kwargs={"fill_value": "extrapolate"}) 
    ds_fut_month_perc = calc_percentiles(ds_fut_month, percentiles)
    ds_fut_month_perc_interp = ds_fut_month_perc.interp(lat=lats, lon=lons, kwargs={"fill_value": "extrapolate"})

    logging.info('Processing observational data ...')
    obs_mon_selection = obs_data.time.dt.month.isin([this_month])
    ds_obs_month = obs_data.sel(time=obs_mon_selection)
    ds_obs_month_perc = calc_percentiles(ds_obs_month, percentiles)
    
    logging.info('Performing bias correction...')
    MO_corrected, change_month, time_axis = bias_correction(
        ds_obs_month,
        ds_obs_month_perc,
        ds_hist_month_perc_interp,
        ds_fut_month_perc_interp,
        method
    )
    
    ds_qqscale = xr.Dataset()
    ds_qqscale["lat"] = ds_obs_period['lat']
    ds_qqscale["lon"] = ds_obs_period['lon']
    ds_qqscale["time"] =  temp_var.unstack()['time']
    ds_qqscale["data_month"] = MO_corrected
    ds_qqscale["hist_percentile"] = ds_hist_month_perc
    ds_qqscale["fut_percentile"] = ds_fut_month_perc
    ds_qqscale["hist_percentile_interp"] = ds_hist_month_perc_interp
    ds_qqscale["fut_percentile_interp"]  = ds_fut_month_perc_interp
    ds_qqscale["change_factor"]  = change_month
    
    qqscale.attrs.update(attributes.global)
    ds_qqscale.lat.attrs = attributes.lat_dim
    ds_qqscale.lon.attrs = attributes.lon_dim
    ds_qqscale.time.attrs = attributes.time_dim
    ds_qqscale.data_month = attributes.data_month_dim
    
    time_end = time.perf_counter()
    logging.info('Duration = {0} minutes'.format((time_end-time_start)/60.0) )
    
    return ds_qqscale
```

