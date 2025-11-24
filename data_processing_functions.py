# --- Standard library ---
import copy
import datetime as dtmod
import glob
import math
import os
import shutil
import warnings
from pathlib import Path

# Silence warnings (keep near the top so it applies early)
warnings.filterwarnings("ignore")

# --- Third-party ---
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pds
import scipy
from scipy.ndimage import uniform_filter1d
from scipy.signal import detrend
from scipy.stats import (
    fisher_exact,
    linregress,
    mode,
    pearsonr,
    ttest_ind,
    ttest_ind_from_stats,
    zscore,
)
from shapely.geometry import mapping
import xarray as xr
import xskillscore as xs
from numpy.lib.stride_tricks import sliding_window_view

# --- Optional / heavy dependencies ---
# import rasterio as rs
# import rioxarray

def do_padding(varin):
    padding=np.nan*np.ones(shape=(varin.shape[0]*10,varin.shape[1],varin.shape[2]))
    if varin.shape[0] < 160:
        varin_out=np.append(varin,padding,axis=0)
    else:
        varin_out=varin
    varin_out=varin_out[0:160,:,:]
    return varin_out

def make_ts_file(startdate,enddate,varname,fileout,model_list,lon_min,lon_max,lat_min,lat_max,startyear,endyear,scenario='ssp585',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',extra_filename='mrsol'):
    for z in np.arange(0,len(model_list)):

        model_name=model_list.iloc[z,0]
        print(model_name)
        seas_dataset=xr.open_dataset(data_dir+'pr/pr_'+model_name+'_'+scenario+'_global_seasonality.nc').sel(lon=slice(lon_min,lon_max),lat=slice(lat_min,lat_max))
        filein=data_dir+str(varname)+'/'+str(varname)+str('_'+str(model_name)+str('_')+str(scenario)+'_global.nc')
        pentad_dataset=interpolate_pentads(varname,startyear,endyear,dataset=filein).sel(lon=slice(lon_min,lon_max),lat=slice(lat_min,lat_max))
        
        pentad_ts=pentad_dataset[varname].values
        pentad_ts_reshape=np.reshape(pentad_ts,newshape=(int(pentad_ts.shape[0]/72),72,pentad_ts.shape[1],pentad_ts.shape[2]))
        pentad_ts_twoyears=np.append(pentad_ts_reshape[0:-1,:,:,:],pentad_ts_reshape[1:,:,:,:],axis=1)
        
        
        
        start_wet=(seas_dataset['start11'].values).astype(int)
        end_wet=(seas_dataset['end11'].values).astype(int)
        
        start_dry=(seas_dataset['end11'].values).astype(int)
        end_dry=(seas_dataset['start11'].values).astype(int)
        
        for i in np.arange(0,start_wet.shape[0]):
            for j in np.arange(0,start_wet.shape[1]):
                for k in np.arange(0,start_wet.shape[2]):
                    
                    if start_wet[i,j,k] >= 72:
                        start_wet[i,j,k] = start_wet[i,j,k] - 72
                    if end_wet[i,j,k] >= 72:
                        end_wet[i,j,k] = end_wet[i,j,k] - 72
                    if start_dry[i,j,k] >= 72:
                        start_dry[i,j,k] = start_dry[i,j,k] - 72
                    if end_dry[i,j,k] >= 72:
                        end_dry[i,j,k] = end_dry[i,j,k] - 72
        start_wet=(start_wet+72).astype(int)
        end_wet=(end_wet+72).astype(int)
        
        start_dry=(start_dry).astype(int)
        end_dry=(end_dry).astype(int)

        
        
        for i in np.arange(0,start_wet.shape[0]):
            for j in np.arange(0,start_wet.shape[1]):
                for k in np.arange(0,start_wet.shape[2]):
                    
                    if end_wet[i,j,k] < start_wet[i,j,k]:
                        start_wet[i,j,k] = start_wet[i,j,k] - 72
                    if end_dry[i,j,k] < start_dry[i,j,k]:
                        end_dry[i,j,k] = end_dry[i,j,k] + 72
        
        var_wet=np.nan*np.ones(shape=start_wet.shape)
        var_dry=np.nan*np.ones(shape=start_wet.shape)
        var_ann=np.nan*np.ones(shape=start_wet.shape)
        var_startwet=np.nan*np.ones(shape=start_wet.shape)
        var_startdry=np.nan*np.ones(shape=start_wet.shape)
        var_endwet=np.nan*np.ones(shape=start_wet.shape)
        var_enddry=np.nan*np.ones(shape=start_wet.shape)

        
        for i in np.arange(0,start_wet.shape[0]):
            for j in np.arange(0,start_wet.shape[1]):
                for k in np.arange(0,start_wet.shape[2]):
                    if np.isnan(start_wet[i,j,k]) == False:
                        var_wet[i,j,k]=np.nanmean(pentad_ts_twoyears[i,start_wet[i,j,k]:end_wet[i,j,k],j,k])
                        var_dry[i,j,k]=np.nanmean(pentad_ts_twoyears[i,start_dry[i,j,k]:end_dry[i,j,k],j,k])
                        var_ann[i,j,k]=np.nanmean(pentad_ts_twoyears[i,0:72,j,k])
                        var_startwet[i,j,k]=pentad_ts_twoyears[i,start_wet[i,j,k],j,k]
                        var_endwet[i,j,k]=pentad_ts_twoyears[i,end_wet[i,j,k],j,k]
                        var_startdry[i,j,k]=pentad_ts_twoyears[i,start_dry[i,j,k],j,k]
                        var_enddry[i,j,k]=pentad_ts_twoyears[i,end_dry[i,j,k],j,k]
                        
     
        
        
        #var_wet,var_dry,var_ann=var_seas_ann_interp(varname,startdate,enddate,pentad_dataset,seas_dataset)
        var_wet=np.expand_dims(do_padding(var_wet),0)
        var_dry=np.expand_dims(do_padding(var_dry),0)
        var_ann=np.expand_dims(do_padding(var_ann),0)
        var_startwet=np.expand_dims(do_padding(var_startwet),0)
        var_startdry=np.expand_dims(do_padding(var_startdry),0)
        var_endwet=np.expand_dims(do_padding(var_endwet),0)
        var_enddry=np.expand_dims(do_padding(var_enddry),0)
        start_wet=np.expand_dims(do_padding(start_wet),0)
        start_dry=np.expand_dims(do_padding(start_dry),0)
        end_wet=np.expand_dims(do_padding(end_wet),0)
        end_dry=np.expand_dims(do_padding(end_dry),0)



        if z == 0:
            var_wet_all=var_wet
            var_dry_all=var_dry
            var_ann_all=var_ann
            var_startwet_all=var_startwet
            var_startdry_all=var_startdry
            var_endwet_all=var_endwet
            var_enddry_all=var_enddry
            start_wet_all=start_wet
            start_dry_all=start_dry
            end_wet_all=end_wet
            end_dry_all=end_dry


        else:
            var_wet_all=np.append(var_wet_all,var_wet,axis=0)
            var_dry_all=np.append(var_dry_all,var_dry,axis=0)
            var_ann_all=np.append(var_ann_all,var_ann,axis=0)
            var_startwet_all=np.append(var_startwet_all,var_startwet,axis=0)
            var_startdry_all=np.append(var_startdry_all,var_startdry,axis=0)
            var_endwet_all=np.append(var_endwet_all,var_endwet,axis=0)
            var_enddry_all=np.append(var_enddry_all,var_enddry,axis=0)
            start_wet_all=np.append(start_wet_all,start_wet,axis=0)
            end_wet_all=np.append(end_wet_all,end_wet,axis=0)
            start_dry_all=np.append(start_dry_all,start_dry,axis=0)
            end_dry_all=np.append(end_dry_all,end_dry,axis=0)
            

            

    timeax=np.arange(startyear,endyear) #Year is the start of the dry season
    modelax=np.arange(1,len(model_list)+1)

    
    ds_ts=xr.Dataset(data_vars=dict(
        var_wet=(['model','time','lat','lon'],var_wet_all),
        var_dry=(['model','time','lat','lon'],var_dry_all),
        var_ann=(['model','time','lat','lon'],var_ann_all),
        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
    ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
    )
    
        

    ds_ts.to_netcdf(fileout,engine='scipy')
    
    if varname in ("mrso", "mrsol"):
        ds_ts=xr.Dataset(data_vars=dict(
        var_wetstart=(['model','time','lat','lon'],var_startwet_all),
        var_drystart=(['model','time','lat','lon'],var_startdry_all),
        var_wetend=(['model','time','lat','lon'],var_endwet_all),
        var_dryend=(['model','time','lat','lon'],var_enddry_all),

        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
        ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
        )
    
        

        ds_ts.to_netcdf(f'{data_dir}/multi_model/{varname}_startend_{extra_filename}files_ts_{scenario}.nc',engine='scipy')
        
        ds_ts=xr.Dataset(data_vars=dict(
        start_wet=(['model','time','lat','lon'],start_wet_all),
        end_wet=(['model','time','lat','lon'],end_wet_all),
        start_dry=(['model','time','lat','lon'],start_dry_all),
        end_dry=(['model','time','lat','lon'],end_dry_all),
        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
        ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
        )
    
        

        ds_ts.to_netcdf(f'startend_ts_{scenario}.nc',engine='scipy')
 
        
    


def extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset):
    if start_month > end_month:
        end_month=12+start_month-1
    start_month=start_month-1
    #print(start_month,end_month)
    datain=xr.open_dataset(dataset)
    datain=datain.sel(time=slice(dtmod.datetime(startyear,1,1),dtmod.datetime(endyear,12,31)))
    #print(datain)
    
    tmp=datain[varname].values[:,:,:]
    
    
    tmp_reshape=np.reshape(tmp,newshape=(int(tmp.shape[0]/12),12,tmp.shape[1],tmp.shape[2]))
    tmp_twoyears=np.append(tmp_reshape[0:-1,:,:,:],tmp_reshape[1:,:,:,:],axis=1)
    dataout=np.nanmean(tmp_twoyears[:,start_month:end_month,:,:],axis=1)
    dataout_start=tmp_twoyears[:,start_month,:,:]
    dataout_end=tmp_twoyears[:,end_month,:,:]
    return dataout,dataout_start,dataout_end

def extract_nh_winter_summer_cmip(varname,startyear,endyear,dataset):

    start_month=5
    end_month=9
    dataout_summer,dataout_summerstart,dataout_summerend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    

    start_month=10
    end_month=4
    dataout_winter,dataout_winterstart,dataout_winterend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)

    start_month=1
    end_month=12
    dataout_ann,dataout_annstart,dataout_annend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)

    
    
    return dataout_summer, dataout_winter, dataout_summerstart, dataout_summerend, dataout_winterstart, dataout_winterend, dataout_ann
    


    
    
def make_ts_wintersummer_file(startdate,enddate,varname,fileout,model_list,startyear,endyear,scenario='ssp585',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'):
    for z in np.arange(0,len(model_list)):

        model=model_list.iloc[z,0]
        print(model)
        seas_dataset=xr.open_dataset(data_dir+'pr/pr_'+model+'_'+scenario+'_global_seasonality.nc')
        dataset=data_dir+str(varname)+'/'+str(varname)+str('_'+str(model)+str('_')+str(scenario)+'_global.nc')
        
        var_summer,var_winter,var_summerstart,var_summerend,var_winterstart,var_winterend,var_ann=extract_nh_winter_summer_cmip(varname,startyear,endyear,dataset)
        
        var_summer=np.expand_dims(do_padding(var_summer),0)
        var_summerstart=np.expand_dims(do_padding(var_summerstart),0)
        var_summerend=np.expand_dims(do_padding(var_summerend),0)
        var_winter=np.expand_dims(do_padding(var_winter),0)
        var_winterstart=np.expand_dims(do_padding(var_winterstart),0)
        var_winterend=np.expand_dims(do_padding(var_winterend),0)
        var_ann=np.expand_dims(do_padding(var_ann),0)
        
        

        if z == 0:
            var_summer_all=var_summer
            var_summerstart_all=var_summerstart
            var_summerend_all=var_summerend
            var_winter_all=var_winter
            var_winterstart_all=var_winterstart
            var_winterend_all=var_winterend
            var_ann_all=var_ann

            
            
        else:
            var_summer_all=np.append(var_summer_all,var_summer,axis=0)
            var_summerstart_all=np.append(var_summerstart_all,var_summerstart,axis=0)
            var_summerend_all=np.append(var_summerend_all,var_summerend,axis=0)
            var_winter_all=np.append(var_winter_all,var_winter,axis=0)
            var_winterstart_all=np.append(var_winterstart_all,var_winterstart,axis=0)
            var_winterend_all=np.append(var_winterend_all,var_winterend,axis=0)
            var_ann_all=np.append(var_ann_all,var_ann,axis=0)


            

    timeax=np.arange(startyear,endyear)
    modelax=np.arange(1,len(model_list)+1)

    ds_ts=xr.Dataset(data_vars=dict(
        var_summer=(['model','time','lat','lon'],var_summer_all),
        var_summerstart=(['model','time','lat','lon'],var_summerstart_all),
        var_summerend=(['model','time','lat','lon'],var_summerend_all),
        var_winter=(['model','time','lat','lon'],var_winter_all),
        var_winterstart=(['model','time','lat','lon'],var_winterstart_all),
        var_winterend=(['model','time','lat','lon'],var_winterend_all),
        var_ann=(['model','time','lat','lon'],var_ann_all),

        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
    ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
    )

    ds_ts.to_netcdf(fileout,engine='scipy')

def interpolate_pentads(varname,startyear,endyear,dataset='/Users/emily/Documents/new_documents/drought_paper_2/analysis/data/era5/era5_19402023.nc'):
    #tmp=xr.open_dataset('/Users/emily/Documents/new_documents/drought_paper_2/analysis/data/era5/era5_19402023.nc')
    
    tmp=xr.open_dataset(dataset)
    
    years=np.arange(startyear,endyear+1)
    months=np.arange(1,13)
    pentads_dates=np.nan*np.ones(72)
    days=np.array([1,6,11,16,21,26])
    

    pentad_list=[]
    for i in np.arange(0,len(years)):
        for j in np.arange(0,12):
            for k in np.arange(len(days)):
                pentad_list.append(dtmod.datetime(years[i],months[j],days[k]))

    tmp_interp=tmp[varname].interp(time=pentad_list)
    tmp_interp_xr=tmp_interp.to_dataset()
    
    if len(np.shape(tmp_interp_xr[varname])) == 4:
        tmp_interp_xr[varname]=(['time', 'lat', 'lon'],tmp_interp_xr[varname].values[:,:,:,0])
    return tmp_interp_xr

def make_ts_all_calseas_file(startdate,enddate,varname,fileout,model_list,startyear,endyear,scenario='ssp585',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'):
    for z in np.arange(0,len(model_list)):

        model=model_list.iloc[z,0]
        print(model)
        seas_dataset=xr.open_dataset(data_dir+'pr/pr_'+model+'_'+scenario+'_global_seasonality.nc')
        dataset=data_dir+str(varname)+'/'+str(varname)+str('_'+str(model)+str('_')+str(scenario)+'_global.nc')
        
        var_mam,var_jja,var_son,var_djf,var_calann=extract_standard_seasons_cmip(varname,startyear,endyear,dataset)
        
        var_jja=np.expand_dims(do_padding(var_jja),0)
        var_mam=np.expand_dims(do_padding(var_mam),0)
        var_son=np.expand_dims(do_padding(var_son),0)
        var_djf=np.expand_dims(do_padding(var_djf),0)
        
        var_ann=np.expand_dims(do_padding(var_calann),0)
        

        if z == 0:
            var_jja_all=var_jja
            var_mam_all=var_mam
            var_son_all=var_son
            var_djf_all=var_djf
            var_ann_all=var_ann
            
        else:
            var_jja_all=np.append(var_jja_all,var_jja,axis=0)
            var_mam_all=np.append(var_mam_all,var_mam,axis=0)
            var_son_all=np.append(var_son_all,var_son,axis=0)
            var_djf_all=np.append(var_djf_all,var_djf,axis=0)
            
            var_ann_all=np.append(var_ann_all,var_ann,axis=0)

    timeax=np.arange(startyear,endyear)
    modelax=np.arange(1,len(model_list)+1)

    ds_ts=xr.Dataset(data_vars=dict(
        var_jja=(['model','time','lat','lon'],var_jja_all),
        var_mam=(['model','time','lat','lon'],var_mam_all),
        var_son=(['model','time','lat','lon'],var_son_all),
        var_djf=(['model','time','lat','lon'],var_djf_all),
        
        var_ann=(['model','time','lat','lon'],var_ann_all),
        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
    ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
    )

    ds_ts.to_netcdf(fileout,engine='scipy')
def extract_standard_seasons_cmip(varname,startyear,endyear,dataset):
    start_month=3
    end_month=5
    dataout_mam=extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset)

    start_month=5
    end_month=9
    dataout_jja=extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset)

    start_month=9
    end_month=11
    dataout_son=extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset)

    start_month=12
    end_month=2
    dataout_djf=extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    
    start_month=1
    end_month=12
    dataout_ann=extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    return dataout_mam, dataout_jja, dataout_son,dataout_djf, dataout_ann
def extract_season_cmip(varname,startyear,endyear,start_month,end_month,dataset):
    if start_month > end_month:
        end_month=12+end_month
    start_month=start_month-1
    end_month=end_month-1
    #print(start_month,end_month)
    datain=xr.open_dataset(dataset)
    datain=datain.sel(time=slice(dtmod.datetime(startyear,1,1),dtmod.datetime(endyear,12,31)))
    #print(datain)
    
    tmp=datain[varname].values[:,:,:]
    
    
    tmp_reshape=np.reshape(tmp,newshape=(int(tmp.shape[0]/12),12,tmp.shape[1],tmp.shape[2]))
    tmp_twoyears=np.append(tmp_reshape[0:-1,:,:,:],tmp_reshape[1:,:,:,:],axis=1)
    dataout=np.nanmean(tmp_twoyears[:,start_month:end_month,:,:],axis=1)
    return dataout
def extract_nh_cal_cumulation_cmip(varname,startyear,endyear,dataset):

    start_month=12
    end_month=2
    dataout_djf,dataout_djfstart,dataout_djfend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    dataout_djfcum=dataout_djfend - dataout_djfstart


    
    start_month=3
    end_month=5
    dataout_mam,dataout_mamstart,dataout_mamend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    dataout_mamcum=dataout_mamend - dataout_mamstart
    
    start_month=6
    end_month=8
    dataout_jja,dataout_jjastart,dataout_jjaend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    dataout_jjacum=dataout_jjaend - dataout_jjastart
    
    start_month=9
    end_month=11
    dataout_son,dataout_sonstart,dataout_sonend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    dataout_soncum=dataout_sonend - dataout_sonstart
    
    start_month=3
    end_month=2
    dataout_ann,dataout_annstart,dataout_annend=extract_season_startend_cmip(varname,startyear,endyear,start_month,end_month,dataset)
    dataout_anncum=dataout_annend - dataout_annstart
   
    
    
    return dataout_djfcum, dataout_mamcum, dataout_jjacum, dataout_soncum, dataout_anncum

def make_ts_cal_cumulation_file(startdate,enddate,varname,fileout,model_list,startyear,endyear,scenario='ssp585',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'):
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'
    for z in np.arange(0,len(model_list)):

        model=model_list.iloc[z,0]
        print(model)
        seas_dataset=xr.open_dataset(data_dir+'pr/pr_'+model+'_'+scenario+'_global_seasonality.nc')
        dataset=data_dir+str(varname)+'/'+str(varname)+str('_'+str(model)+str('_')+str(scenario)+'_global.nc')
        
        dataout_djfcum, dataout_mamcum, dataout_jjacum, dataout_soncum, dataout_anncum=extract_nh_cal_cumulation_cmip(varname,startyear,endyear,dataset)
        
        
        dataout_djfcum=np.expand_dims(do_padding(dataout_djfcum),0)
        dataout_mamcum=np.expand_dims(do_padding(dataout_mamcum),0)
        dataout_jjacum=np.expand_dims(do_padding(dataout_jjacum),0)
        dataout_soncum=np.expand_dims(do_padding(dataout_soncum),0)
        dataout_anncum=np.expand_dims(do_padding(dataout_anncum),0)
        
        

        if z == 0:
            dataout_djfcum_all=dataout_djfcum
            dataout_mamcum_all=dataout_mamcum
            dataout_jjacum_all=dataout_jjacum
            dataout_soncum_all=dataout_soncum
            dataout_anncum_all=dataout_anncum
            
            
        else:
            dataout_djfcum_all=np.append(dataout_djfcum_all,dataout_djfcum,axis=0)
            dataout_mamcum_all=np.append(dataout_mamcum_all,dataout_mamcum,axis=0)
            dataout_jjacum_all=np.append(dataout_jjacum_all,dataout_jjacum,axis=0)
            dataout_soncum_all=np.append(dataout_soncum_all,dataout_soncum,axis=0)
            dataout_anncum_all=np.append(dataout_anncum_all,dataout_anncum,axis=0)
            


            

    timeax=np.arange(startyear,endyear)
    modelax=np.arange(1,len(model_list)+1)

    ds_ts=xr.Dataset(data_vars=dict(
        var_djf=(['model','time','lat','lon'],dataout_djfcum_all),
        var_mam=(['model','time','lat','lon'],dataout_mamcum_all),
        var_jja=(['model','time','lat','lon'],dataout_jjacum_all),
        var_son=(['model','time','lat','lon'],dataout_soncum_all),
        var_ann=(['model','time','lat','lon'],dataout_anncum_all),
        
        

        land_sea=(['lat','lon'],seas_dataset['land_sea'].values)
    ),
        coords=dict(
        time=timeax,
        model=modelax,
        lat=seas_dataset['lat'].values,
        lon=seas_dataset['lon'].values
        )
    )

    ds_ts.to_netcdf(fileout,engine='scipy')



def mrsol_to_1m_cmip(ds, var="mrsol", depth_name="depth", bounds_name="depth_bnds",
                      target_depth=1.0, rho_w=1000.0):
    mr = ds[var]
    depth = ds[depth_name]
    bnds = ds[bounds_name]  # (depth, bnds=2)

    # Ensure top < bottom per layer
    z_top = xr.apply_ufunc(np.minimum, bnds.isel(bnds=0), bnds.isel(bnds=1))
    z_bot = xr.apply_ufunc(np.maximum, bnds.isel(bnds=0), bnds.isel(bnds=1))

    # --- PATCH: robust sort without DataArray.argsort(dim=...)
    # Only sort if not already monotonic increasing
    if (z_top.diff(depth_name) < 0).any():
        order = np.argsort(z_top.values)  # shape (depth,)
        z_top = z_top.isel({depth_name: order})
        z_bot = z_bot.isel({depth_name: order})
        mr    = mr.isel({depth_name: order})

    dz = (z_bot - z_top)  # layer thickness [m]

    # Convert mrsol (kg m-2 per layer) -> volumetric water content θ (m3 m-3)
    theta = mr / (rho_w * dz)

    # Integrate over 0–target_depth
    z0, z1 = 0.0, float(target_depth)
    overlap = xr.apply_ufunc(
        lambda a,b: np.maximum(0.0, np.minimum(b, z1) - np.maximum(a, z0)),
        z_top, z_bot
    )

    integral_theta_dz = (theta * overlap).sum(dim=depth_name)

    mrsol_0_1m = (rho_w * integral_theta_dz).assign_attrs(
        units="kg m-2", long_name="0-1 m soil water storage"
    )
    theta_mean_0_1m = (integral_theta_dz / z1).assign_attrs(
        units="m3 m-3", long_name="Depth-mean volumetric water content (0-1 m)"
    )

    # θ at exactly 1.0 m (linear interp in depth)
    z_mid = 0.5 * (z_top + z_bot)
    theta_mid = theta.assign_coords({depth_name: z_mid})
    theta_at_1m = theta_mid.interp({depth_name: z1}, kwargs={"fill_value": "extrapolate"})

    # Mask if column bottom < 1 m to avoid extrapolation
    bottom = z_bot.max(dim=depth_name)
    theta_at_1m = theta_at_1m.where(bottom >= z1).assign_attrs(
        units="m3 m-3", long_name="Volumetric water content at 1.0 m"
    )

    return xr.Dataset(
        {
            "mrsol_0_1m": mrsol_0_1m,
        }
    )


import numpy as np
import xarray as xr
import pandas as pds

import numpy as np
import xarray as xr
import pandas as pds

import numpy as np
import xarray as xr
import pandas as pds

import numpy as np
import xarray as xr
import pandas as pds

def make_wetseason_min_pentad_z(
    startdate, enddate,
    varname,
    model_list,                   # pandas DataFrame (1 column of model names)
    lon_min, lon_max, lat_min, lat_max,
    startyear, endyear,           # what you pass to interpolate_pentads
    scenario='ssp585',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    extra_filename='mrsol',
    baseline_start=1980,
    baseline_end=2000,             # end exclusive -> 1980–1999
    standardised_flag = 0
):
    """
    Build annual time series of the MIN pentadal standardized anomaly (z) during the wet season,
    using per-year wet-season bounds from the *_startend_* multi-model file.
    Avoids two-year concatenation by explicitly handling wrap-around.

    Output:
      {data_dir}/multi_model/{varname}_westseasmin_{extra_filename}files_ts_{scenario}.nc
    """

    # Read the authoritative per-year season bounds
    se_path = f"{data_dir}/multi_model/startend_{extra_filename}files_ts_{scenario}.nc"
    se_all = xr.open_dataset(se_path)

    var_wet_all = None
    land_sea_ref = lats_ref = lons_ref = None
    time_out = None

    for m_idx in range(len(model_list)):
        model_name = model_list.iloc[m_idx, 0]
        print(f"[wet-min] {model_name}")

        # Start/end for this model, spatial window
        se = se_all.sel(model=(m_idx+1)).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max)
        )

        # Authoritative years (Ny)
        se_time = np.asarray(se['time'].values)   # shape (Ny,)
        Ny = se_time.size

        # Per-year start/end (Ny, Y, X)
        sw = se['start_wet'].sel(time=se_time).values.astype(float)
        ew = se['end_wet'  ].sel(time=se_time).values.astype(float)

        # Grab coords and land/sea once
        if land_sea_ref is None:
            land_sea_ref = se['land_sea'].values
            lats_ref = se['lat'].values
            lons_ref = se['lon'].values

        # Variable → pentads (may have Ny_p != Ny; we will truncate)
        vpath = f"{data_dir}{varname}/{varname}_{model_name}_{scenario}_global.nc"
        penta = interpolate_pentads(varname, startyear, endyear, dataset=vpath).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max),
            time=slice(dtmod.datetime(1940,1,1),dtmod.datetime(2099,12,31))
        )
        pentad_flat = np.asarray(penta[varname].values)   # (Ny_p*72, Y, X)
        Y, X = pentad_flat.shape[1], pentad_flat.shape[2]
        Ny_p = pentad_flat.shape[0] // 72
        pentad_ts_yr = pentad_flat.reshape(Ny_p, 72, Y, X)

        # Align to start/end years
        if Ny_p < Ny:
            raise ValueError(f"Pentad series shorter ({Ny_p}) than start/end years ({Ny}) for {model_name}.")
        pentad_ts_yr = pentad_ts_yr[:Ny, :, :, :]   # shape (Ny,72,Y,X)

        # Normalize indices to 0..71 (keep NaNs)
        sw = np.where(np.isfinite(sw), sw % 72, np.nan)
        ew = np.where(np.isfinite(ew), ew % 72, np.nan)

        # --- Standardization vs baseline within se_time ---
        base_mask = (se_time >= baseline_start) & (se_time < baseline_end)
        if base_mask.sum() < 2:
            raise ValueError(
                f"Baseline {baseline_start}-{baseline_end} not within season years "
                f"{se_time.min()}–{se_time.max()} for {model_name}."
            )
        base = pentad_ts_yr[base_mask, :, :, :]     # (Nbase,72,Y,X)
        mu = np.nanmean(base, axis=0)               # (72,Y,X)
        sd = np.nanstd(base, axis=0, ddof=1)
        sd_safe = np.where((np.isfinite(sd)) & (sd > 1e-12), sd, np.nan)

        if standardised_flag == 1:
            zscores = (pentad_ts_yr - mu[None, ...]) / sd_safe[None, ...]  # (Ny,72,Y,X)
        else:
            zscores = pentad_ts_yr

        # Wet-season minimum z, wrap-safe, for years 0..Ny-2
        out = np.full((Ny-1, Y, X), np.nan, dtype=float)
        for y in range(Ny-1):
            for j in range(Y):
                for i in range(X):
                    s_val = sw[y, j, i]
                    e_val = ew[y, j, i]
                    if not (np.isfinite(s_val) and np.isfinite(e_val)):
                        continue
                    s = int(s_val); e = int(e_val)

                    if e >= s:
                        vals = zscores[y, s:e, j, i]
                        out[y, j, i] = np.nanmin(vals) if np.isfinite(vals).any() else np.nan
                    else:
                        vals1 = zscores[y,   s:72, j, i]
                        vals2 = zscores[y+1, 0:e,  j, i]
                        if np.isfinite(vals1).any() or np.isfinite(vals2).any():
                            out[y, j, i] = np.nanmin(
                                np.concatenate([vals1[np.isfinite(vals1)], vals2[np.isfinite(vals2)]])
                            )
                        else:
                            out[y, j, i] = np.nan
        pad=np.expand_dims(np.nan*np.ones(shape=(out.shape[1],out.shape[2])),axis=0)
        out=np.append(out,pad,axis=0)
        #T_cur = out_pad.shape[1]

        if m_idx == 0:
            var_wet_all = np.expand_dims(out,axis=0)
            time_out = se_time              # length T_cur
        else:
            var_wet_all = np.append(var_wet_all, np.expand_dims(out,axis=0), axis=0)


    # Write output
    modelax = np.arange(1, len(model_list) + 1)
    #timeax=[]
    #for i in np.arange(0,var_wet_all.shape[0]):
    #    timeax.append(1940+i)
    
    ds_out = xr.Dataset(
        data_vars=dict(
            var_wet=(['model', 'time', 'lat', 'lon'], var_wet_all),
            land_sea=(['lat', 'lon'], land_sea_ref)
        ),
        coords=dict(
            time=time_out,
            model=modelax,
            lat=lats_ref,
            lon=lons_ref
        ),
        attrs=dict(
            note=("var_wet = MIN pentadal standardized anomaly (z) during the wet season; "
                  "z computed per pentad vs baseline within the start/end years; "
                  "wrap handled without two-year concatenation; time is the first year of (y,y+1).")
        )
    )
    out_path = f'{data_dir}/multi_model/{varname}min_{extra_filename}files_ts_{scenario}.nc'
    ds_out.to_netcdf(out_path, engine='scipy')
    print(f"Wrote {out_path}")
    
    return var_wet_all,land_sea_ref,time_out,modelax,lats_ref,lons_ref


def make_summer_min_pentad(
    startdate, enddate,
    varname,
    model_list,                   # pandas DataFrame with one column of model names
    startyear, endyear,           # endyear exclusive
    scenario='ssp585',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    extra_filename='mrsol',
    baseline_start=1980,          # for z-standardization
    baseline_end=2000,            # end-exclusive → 1980–1999
    standardised_flag=1,          # 1 = z-scores, 0 = raw units
    lon_min=-180, lon_max=180,
    lat_min=-90,  lat_max=90
):
    """
    Build annual time series of the **minimum** pentadal value during NH summer (May–Sep).
    - If standardised_flag==1: standardize each pentad to z-scores vs 1980–1999 (end-exclusive).
    - If standardised_flag==0: use raw values.

    Output:
      {data_dir}/multi_model/{varname}_summermin_{extra_filename}files_ts_{scenario}.nc

    Assumptions:
      - 72 pentads / year (5-day bins). Summer ≈ pentads 24..54 inclusive (slice [24:55]).
      - Input series already span **160 years** uniformly; no padding needed.
      - Summer does **not** cross the year boundary.
    """
    # Fixed summer pentad window (0-based; end-exclusive slice)
    SUMMER_START = 24   # ~ May 1
    SUMMER_END   = 55   # ~ Sep 30  (includes 24..54)

    # Holders
    var_summer_all = None
    land_sea_ref = lats_ref = lons_ref = None

    # Year vector for masks / coords
    years = np.arange(startyear, endyear)           # length should be 160 per your setup
    Ny = years.size

    for m_idx in range(len(model_list)):
        model_name = model_list.iloc[m_idx, 0]
        print(f"[summer-min] {model_name}")

        # Land/sea + coords (reusing PR seasonality file for grid/mask)
        seas_path = f"{data_dir}pr/pr_{model_name}_{scenario}_global_seasonality.nc"
        seas = xr.open_dataset(seas_path).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max)
        )
        if land_sea_ref is None:
            land_sea_ref = seas['land_sea'].values
            lats_ref = seas['lat'].values
            lons_ref = seas['lon'].values

        # Variable → pentads on same window
        vpath = f"{data_dir}{varname}/{varname}_{model_name}_{scenario}_global.nc"
        penta = xr.open_dataset(vpath)
        penta = interpolate_pentads(varname, startyear, endyear, dataset=vpath).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max),
            time=slice(dtmod.datetime(1940,1,1),dtmod.datetime(2099,12,31))
        )
        
        #Ny=penta.shape[0] // 72
        #print(Ny)
        # Reshape to (Ny,72,Y,X)
        arr = np.asarray(penta[varname].values)          # (Ny*72, Y, X)
        Y, X = arr.shape[1], arr.shape[2]
        arr = arr.reshape(Ny, 72, Y, X)                  # assumes consistent 160y*72

        # Standardize per pentad vs baseline, if requested
        if standardised_flag == 1:
            base_mask = (years >= baseline_start) & (years < baseline_end)
            base = arr[base_mask, :, :, :]               # (Nbase,72,Y,X)
            mu = np.nanmean(base, axis=0)                # (72,Y,X)
            sd = np.nanstd(base, axis=0, ddof=1)
            sd_safe = np.where((np.isfinite(sd)) & (sd > 1e-12), sd, np.nan)
            data_yr = (arr - mu[None, ...]) / sd_safe[None, ...]
        else:
            data_yr = arr

        # Min over fixed summer pentads per year → (Ny, Y, X)
        summer_min = np.nanmin(data_yr[:, SUMMER_START:SUMMER_END, :, :], axis=1)

        # Stack across models
        summer_min = np.expand_dims(summer_min, axis=0)  # (1,Ny,Y,X)
        if m_idx == 0:
            var_summer_all = summer_min
        else:
            var_summer_all = np.append(var_summer_all, summer_min, axis=0)

    # Coords
    modelax = np.arange(1, len(model_list) + 1)

    # Write out: only var_summer + land_sea
    ds_out = xr.Dataset(
        data_vars=dict(
            var_summer=(['model', 'time', 'lat', 'lon'], var_summer_all),
            land_sea=(['lat', 'lon'], land_sea_ref)
        ),
        coords=dict(
            time=years,
            model=modelax,
            lat=lats_ref,
            lon=lons_ref
        ),
        attrs=dict(
            note=("var_summer = MIN pentadal value during NH summer (May–Sep). "
                  + ("Standardized per pentad to z-scores vs baseline "
                     f"{baseline_start}-{baseline_end-1}." if standardised_flag==1 else "Raw values."))
        )
    )

    out_path = f'{data_dir}/multi_model/{varname}min_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    ds_out.to_netcdf(out_path, engine='scipy')
    print(f"Wrote {out_path}")
    return var_summer_all, land_sea_ref, years, modelax, lats_ref, lons_ref



import numpy as np
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view

def make_summer_min_and_dryspell(
    startdate, enddate,
    varname,
    model_list,                   # pandas DataFrame with one column of model names
    startyear, endyear,           # endyear exclusive (e.g., 1940..2100 -> 160 years)
    scenario='ssp585',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    extra_filename='mrsol',
    baseline_start=1980,          # for z-standardization
    baseline_end=2000,            # end-exclusive → 1980–1999
    standardised_flag=1,          # 1 = z-scores, 0 = raw units
    lon_min=-180, lon_max=180,
    lat_min=-90,  lat_max=90,
    dry_threshold=-0.75,          # threshold for a "dry pentad" (z if standardized)
    min_run=6                     # minimum continuous length (pentads) to count
):
    """
    Build annual time series over NH summer (May–Sep; pentads 24..54):
      (1) var_summer = MIN pentadal value (z or raw) within summer (intensity)
      (2) var_summer = COUNT of pentads in runs of dry pentads (<= dry_threshold)
          of length >= min_run within summer (dry-spell extent)

    Writes two files:
      {data_dir}/multi_model/{varname}_summermin_{extra_filename}files_ts_{scenario}.nc
      {data_dir}/multi_model/{varname}_summerdryspell_{extra_filename}files_ts_{scenario}.nc
    """
    SUMMER_START = 24
    SUMMER_END   = 55   # slice end → covers pentads 24..54
    years = np.arange(startyear, endyear)
    Ny = years.size

    var_summer_min_all = None
    var_summer_dry_all = None
    land_sea_ref = lats_ref = lons_ref = None

    for m_idx in range(len(model_list)):
        model_name = model_list.iloc[m_idx, 0]
        print(f"[summer] {model_name}")

        # Grid / mask for coords (stick to lat,lon order)
        seas_path = f"{data_dir}pr/pr_{model_name}_{scenario}_global_seasonality.nc"
        seas = xr.open_dataset(seas_path).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max)
        )
        if land_sea_ref is None:
            land_sea_ref = seas['land_sea'].values
            lats_ref = seas['lat'].values
            lons_ref = seas['lon'].values

        # Pentads for var -> ensure (time, lat, lon) ordering before .values
        vpath = f"{data_dir}{varname}/{varname}_{model_name}_{scenario}_global.nc"
        penta = interpolate_pentads(varname, startyear, endyear, dataset=vpath).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max),
            time=slice(dtmod.datetime(1940,1,1),dtmod.datetime(2099,12,31))
        )
        da = penta[varname]
        # Force canonical order so Y=lat, X=lon
        if set(('time','lat','lon')).issubset(da.dims):
            da = da.transpose('time', 'lat', 'lon')
        else:
            # Try best-effort: ensure time first, then lat, then lon if present
            dims = list(da.dims)
            for need in ['time','lat','lon']:
                if need not in dims:
                    raise ValueError(f"{varname} data missing expected dim '{need}', dims={dims}")
            da = da.transpose('time', 'lat', 'lon')

        T = da.sizes['time']
        Y = da.sizes['lat']
        X = da.sizes['lon']
        if T % 72 != 0:
            raise ValueError(f"Time length {T} not divisible by 72 pentads.")
        Ny_here = T // 72
        if Ny_here != Ny:
            raise ValueError(f"Expected Ny={Ny} years from {startyear}..{endyear-1}, "
                             f"but pentads imply Ny={Ny_here} for {model_name}.")

        arr = da.values.reshape(Ny, 72, Y, X)  # (Ny,72,lat,lon)

        # Standardize per pentad vs baseline, if requested
        if standardised_flag == 1:
            base_mask = (years >= baseline_start) & (years < baseline_end)
            base = arr[base_mask, :, :, :]          # (Nbase,72,Y,X)
            mu = np.nanmean(base, axis=0)           # (72,Y,X)
            sd = np.nanstd(base, axis=0, ddof=1)
            sd_safe = np.where((np.isfinite(sd)) & (sd > 1e-12), sd, np.nan)
            data_yr = (arr - mu[None, ...]) / sd_safe[None, ...]
        else:
            data_yr = arr

        # Slice summer window: (Ny, L, Y, X)
        summer = data_yr[:, SUMMER_START:SUMMER_END, :, :]
        L = summer.shape[1]
        if L != (SUMMER_END - SUMMER_START):
            raise RuntimeError("Unexpected summer slice length.")

        # Metric 1: min over summer
        summer_min = np.nanmin(summer, axis=1)                 # (Ny, Y, X)
        
        summer_mean = np.nanmean(summer, axis=1)

        # Metric 2: count pentads in dry runs (>= min_run)
        dry_mask = (summer <= dry_threshold)                    # (Ny, L, Y, X)
        if min_run < 1 or min_run > L:
            raise ValueError(f"min_run must be in [1, {L}], got {min_run}")

        # Sliding windows along pentad axis
        win = sliding_window_view(dry_mask, window_shape=min_run, axis=1)   # (Ny, W, min_run, Y, X)
        full_runs = (win.sum(axis=-1) == min_run)                        # (Ny, W, Y, X)
        W = full_runs.shape[1]

        # Occupancy mask of pentads that belong to any qualifying run
        occ = np.zeros((Ny, L, Y, X), dtype=bool)
        for k in range(W):
            mask_k = full_runs[:, k, :, :]          # (Ny, Y, X) with axes (year, lat, lon)
            if not np.any(mask_k):
                continue
            occ[:, k:k+min_run, :, :] |= mask_k[:, None, :, :]   # broadcast over run length

        summer_dry_count = np.sum(occ, axis=1).astype(np.float32)  # (Ny, Y, X)

        # Stack models
        summer_min        = summer_min[None, ...]        # (1,Ny,Y,X)
        summer_dry_count  = summer_dry_count[None, ...]  # (1,Ny,Y,X)
        summer_mean  = summer_mean[None, ...]  # (1,Ny,Y,X)
        if m_idx == 0:
            var_summer_min_all = summer_min
            var_summer_dry_all = summer_dry_count
            var_summer_mean_all = summer_mean
        else:
            var_summer_min_all = np.concatenate([var_summer_min_all, summer_min], axis=0)
            var_summer_dry_all = np.concatenate([var_summer_dry_all, summer_dry_count], axis=0)
            var_summer_mean_all = np.concatenate([var_summer_mean_all, summer_mean], axis=0)

    # Coords
    modelax = np.arange(1, len(model_list) + 1)

    # File 1: summer MIN
    ds_min = xr.Dataset(
        data_vars=dict(
            var_summer=(['model', 'time', 'lat', 'lon'], var_summer_min_all),
            land_sea=(['lat', 'lon'], land_sea_ref)
        ),
        coords=dict(
            time=years,
            model=modelax,
            lat=lats_ref,
            lon=lons_ref
        ),
        attrs=dict(
            note=("var_summer = MIN pentadal value in NH summer (May–Sep). "
                  + ("Standardized per pentad to z-scores vs baseline "
                     f"{baseline_start}-{baseline_end-1}." if standardised_flag==1 else "Raw units."))
        )
    )
    out_min = f'{data_dir}/multi_model/{varname}min_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    ds_min.to_netcdf(out_min, engine='scipy')
    print(f"Wrote {out_min}")

    # File 2: summer DRYSPELL pentad-count
    ds_dry = xr.Dataset(
        data_vars=dict(
            var_summer=(['model', 'time', 'lat', 'lon'], var_summer_dry_all),
            land_sea=(['lat', 'lon'], land_sea_ref)
        ),
        coords=dict(
            time=years,
            model=modelax,
            lat=lats_ref,
            lon=lons_ref
        ),
        attrs=dict(
            note=(f"var_summer = COUNT of pentads within any continuous dry spell of length ≥ {min_run} "
                  f"in NH summer (May–Sep), where a dry pentad is ≤ {dry_threshold} "
                  + ("(z-score threshold)." if standardised_flag==1 else "(raw-units threshold)."))
        )
    )
    out_dry = f'{data_dir}/multi_model/{varname}spell_thresh{dry_threshold}_run{min_run}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    ds_dry.to_netcdf(out_dry, engine='scipy')
    print(f"Wrote {out_dry}")
    
    # File 3: summer MEAN
    ds_dry = xr.Dataset(
        data_vars=dict(
            var_summer=(['model', 'time', 'lat', 'lon'], var_summer_mean_all),
            land_sea=(['lat', 'lon'], land_sea_ref)
        ),
        coords=dict(
            time=years,
            model=modelax,
            lat=lats_ref,
            lon=lons_ref
        ),
        attrs=dict(
            note=(f"var_summer = COUNT of pentads within any continuous dry spell of length ≥ {min_run} "
                  f"in NH summer (May–Sep), where a dry pentad is ≤ {dry_threshold} "
                  + ("(z-score threshold)." if standardised_flag==1 else "(raw-units threshold)."))
        )
    )
    out_dry = f'{data_dir}/multi_model/{varname}anom_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    ds_dry.to_netcdf(out_dry, engine='scipy')
    print(f"Wrote {out_dry}")


import numpy as np
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view
import datetime as dtmod  # you already used this

def _count_run_occupancy_1d(dry_1d: np.ndarray, min_run: int) -> int:
    L = dry_1d.size
    if min_run <= 1:
        return int(np.sum(dry_1d))
    if L < min_run:
        return 0
    win = sliding_window_view(dry_1d, window_shape=min_run)  # (W, min_run)
    full = np.sum(win, axis=-1) == min_run                  # (W,)
    if not np.any(full):
        return 0
    occ = np.zeros(L, dtype=bool)
    starts = np.nonzero(full)[0]
    for k in starts:
        occ[k:k+min_run] = True
    return int(np.sum(occ))

def make_wetseason_min_and_dryspell_z(
    startdate, enddate,
    varname,
    model_list,
    lon_min, lon_max, lat_min, lat_max,
    startyear, endyear,
    scenario='ssp585',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    extra_filename='mrsol',
    baseline_start=1980,
    baseline_end=2000,
    standardised_flag=1,       # 1 -> z-scores for min & dryspell; 0 -> raw for those
    dry_threshold=-0.75,       # threshold for "dry pentad" (z if standardized)
    min_run=6
):
    """
    Outputs three files:
      1) {varname}min_...      : var_wet = MIN (z if standardised_flag==1 else raw) during wet season
      2) {varname}dryspell_... : var_wet = COUNT of pentads in dry runs (>=min_run) during wet season
      3) {varname}anom_...     : var_wet = MEAN standardized anomaly (z) over the wet season
    """
    se_path = f"{data_dir}/multi_model/startend_{extra_filename}files_ts_{scenario}.nc"
    se_all = xr.open_dataset(se_path)

    var_wet_min_all  = None   # (M, Ny, Y, X)
    var_wet_dry_all  = None   # (M, Ny, Y, X)
    var_wet_mean_all = None   # (M, Ny, Y, X)  <-- NEW
    land_sea_ref = lats_ref = lons_ref = None
    time_out = None

    for m_idx in range(len(model_list)):
        model_name = model_list.iloc[m_idx, 0]
        print(f"[wet-season] {model_name}")

        se = se_all.sel(model=(m_idx+1)).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max)
        )
        se_time = np.asarray(se['time'].values)  # (Ny,)
        Ny = se_time.size

        sw = se['start_wet'].sel(time=se_time).values.astype(float)
        ew = se['end_wet'  ].sel(time=se_time).values.astype(float)

        if land_sea_ref is None:
            land_sea_ref = se['land_sea'].values
            lats_ref = se['lat'].values
            lons_ref = se['lon'].values

        vpath = f"{data_dir}{varname}/{varname}_{model_name}_{scenario}_global.nc"
        penta = interpolate_pentads(varname, startyear, endyear, dataset=vpath).sel(
            lon=slice(lon_min, lon_max),
            lat=slice(lat_min, lat_max),
            time=slice(dtmod.datetime(1940,1,1), dtmod.datetime(2099,12,31))
        )
        da = penta[varname]
        if set(('time','lat','lon')).issubset(da.dims):
            da = da.transpose('time', 'lat', 'lon')
        else:
            raise ValueError(f"{varname} data missing expected dims (time,lat,lon); got {da.dims}")

        T = da.sizes['time']; Y = da.sizes['lat']; X = da.sizes['lon']
        if T % 72 != 0:
            raise ValueError(f"Time length {T} not divisible by 72 pentads for {model_name}.")
        Ny_here = T // 72
        if Ny_here < Ny:
            raise ValueError(f"Pentad years ({Ny_here}) shorter than start/end years ({Ny}) for {model_name}.")
        arr = da.values.reshape(Ny_here, 72, Y, X)[:Ny, :, :, :]   # (Ny,72,Y,X)

        sw = np.where(np.isfinite(sw), sw % 72, np.nan)
        ew = np.where(np.isfinite(ew), ew % 72, np.nan)

        # Baseline stats & both representations:
        base_mask = (se_time >= baseline_start) & (se_time < baseline_end)
        if base_mask.sum() < 2:
            raise ValueError(f"Baseline {baseline_start}-{baseline_end} not within season years "
                             f"{se_time.min()}–{se_time.max()} for {model_name}.")

        base = arr[base_mask, :, :, :]           # (Nbase,72,Y,X)
        mu = np.nanmean(base, axis=0)            # (72,Y,X)
        sd = np.nanstd(base, axis=0, ddof=1)
        sd_safe = np.where((np.isfinite(sd)) & (sd > 1e-12), sd, np.nan)

        z_data_yr = (arr - mu[None, ...]) / sd_safe[None, ...]   # ALWAYS z (for mean)
        data_yr   = z_data_yr if (standardised_flag == 1) else arr  # min/dryspell per your flag

        # Per-year metrics (Ny-1 valid; pad final NaN to Ny)
        out_min  = np.full((Ny-1, Y, X), np.nan, dtype=float)
        out_dry  = np.full((Ny-1, Y, X), np.nan, dtype=float)
        out_mean = np.full((Ny-1, Y, X), np.nan, dtype=float)    # <-- NEW

        for y in range(Ny-1):  # need y+1 if wrap
            a_y_raw   = data_yr[y,   :, :, :]    # (72,Y,X)  -> for min & dryspell (raw or z)
            a_yp1_raw = data_yr[y+1, :, :, :]

            a_y_z     = z_data_yr[y,   :, :, :]  # (72,Y,X)  -> for MEAN (always z)
            a_yp1_z   = z_data_yr[y+1, :, :, :]

            for j in range(Y):
                for i in range(X):
                    s_val = sw[y, j, i]; e_val = ew[y, j, i]
                    if not (np.isfinite(s_val) and np.isfinite(e_val)):
                        continue
                    s = int(s_val); e = int(e_val)

                    # Build wet-season sequences (raw/z as needed), wrap-safe
                    if e >= s:
                        seq_raw = a_y_raw[s:e, j, i]
                        seq_z   = a_y_z[s:e,   j, i]
                    else:
                        seq_raw = np.concatenate([a_y_raw[s:72, j, i], a_yp1_raw[0:e, j, i]])
                        seq_z   = np.concatenate([a_y_z[s:72,   j, i], a_yp1_z[0:e,   j, i]])

                    # 1) MIN (ignore all-NaN)
                    if np.isfinite(seq_raw).any():
                        out_min[y, j, i] = float(np.nanmin(seq_raw))

                    # 2) DRY-SPELL COUNT (runs ≥ min_run)
                    dry_1d = (seq_raw <= dry_threshold)
                    dry_1d = np.where(np.isfinite(seq_raw), dry_1d, False)
                    out_dry[y, j, i] = float(_count_run_occupancy_1d(dry_1d, min_run=min_run))

                    # 3) MEAN standardized anomaly over wet season
                    if np.isfinite(seq_z).any():
                        out_mean[y, j, i] = float(np.nanmean(seq_z))

        # Pad one all-NaN year to reach Ny length
        pad = np.full((1, Y, X), np.nan, dtype=float)
        out_min  = np.concatenate([out_min,  pad], axis=0)  # (Ny,Y,X)
        out_dry  = np.concatenate([out_dry,  pad], axis=0)
        out_mean = np.concatenate([out_mean, pad], axis=0)  # (Ny,Y,X)

        if m_idx == 0:
            var_wet_min_all  = out_min[None, ...]
            var_wet_dry_all  = out_dry[None, ...]
            var_wet_mean_all = out_mean[None, ...]  # <-- NEW
            time_out = se_time
        else:
            var_wet_min_all  = np.concatenate([var_wet_min_all,  out_min[None, ...]], axis=0)
            var_wet_dry_all  = np.concatenate([var_wet_dry_all,  out_dry[None, ...]], axis=0)
            var_wet_mean_all = np.concatenate([var_wet_mean_all, out_mean[None, ...]], axis=0)

    # Write three files
    modelax = np.arange(1, len(model_list) + 1)

    # 1) MIN within wet season (var_wet)
    ds_min = xr.Dataset(
        data_vars=dict(
            var_wet=(['model','time','lat','lon'], var_wet_min_all),
            land_sea=(['lat','lon'], land_sea_ref)
        ),
        coords=dict(time=time_out, model=modelax, lat=lats_ref, lon=lons_ref),
        attrs=dict(
            note=("var_wet = MIN pentadal value during the wet season (per-year bounds). "
                  + ("Standardized (z) vs baseline "
                     f"{baseline_start}-{baseline_end-1}." if standardised_flag==1 else "Raw units."))
        )
    )
    out_min_path = f'{data_dir}/multi_model/{varname}min_{extra_filename}files_ts_{scenario}.nc'
    ds_min.to_netcdf(out_min_path, engine='scipy')
    print(f"Wrote {out_min_path}")

    # 2) DRY-SPELL pentad-count (var_wet)
    ds_dry = xr.Dataset(
        data_vars=dict(
            var_wet=(['model','time','lat','lon'], var_wet_dry_all),
            land_sea=(['lat','lon'], land_sea_ref)
        ),
        coords=dict(time=time_out, model=modelax, lat=lats_ref, lon=lons_ref),
        attrs=dict(
            note=(f"var_wet = COUNT of pentads in runs of length ≥ {min_run} within the wet season, "
                  f"where a pentad is 'dry' if ≤ {dry_threshold} "
                  + ("(z-score threshold)." if standardised_flag==1 else "(raw-units threshold)."))
        )
    )
    out_dry_path = f'{data_dir}/multi_model/{varname}spell_thresh{dry_threshold}_run{min_run}_{extra_filename}files_ts_{scenario}.nc'
    ds_dry.to_netcdf(out_dry_path, engine='scipy')
    print(f"Wrote {out_dry_path}")

    # 3) MEAN standardized anomaly over wet season (var_wet)
    ds_mean = xr.Dataset(
        data_vars=dict(
            var_wet=(['model','time','lat','lon'], var_wet_mean_all),  # mean of z
            land_sea=(['lat','lon'], land_sea_ref)
        ),
        coords=dict(time=time_out, model=modelax, lat=lats_ref, lon=lons_ref),
        attrs=dict(
            note=(f"var_wet = MEAN standardized anomaly (z) over the wet season, "
                  f"baseline {baseline_start}-{baseline_end-1}.")
        )
    )
    out_mean_path = f'{data_dir}/multi_model/{varname}anom_{extra_filename}files_ts_{scenario}.nc'
    ds_mean.to_netcdf(out_mean_path, engine='scipy')
    print(f"Wrote {out_mean_path}")

    return (var_wet_min_all, var_wet_dry_all, var_wet_mean_all,
            land_sea_ref, time_out, modelax, lats_ref, lons_ref)


def wrapper_multi_model_data(scenario,extra_filename,varnames):
    #Set up basic variables
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'
    lon_min=-180
    lon_max=180
    lat_min=-90
    lat_max=90
    startyear=1940
    endyear=2100
    model_list=pds.read_csv(f'{data_dir}/model_list_{extra_filename}_only.csv',header=None)
    startdate=dtmod.datetime(startyear,1,1)
    enddate=dtmod.datetime(endyear-1,12,31)

    #Do Dunning et al. 2016 rainy seasons

    for z in np.arange(0,len(varnames)):
        varname=varnames[z]
        print(varname)
        fileout=f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc'
        if not Path(fileout).exists():
            make_ts_file(startdate,enddate,varname,fileout,model_list,lon_min,lon_max,lat_min,lat_max,startyear,endyear,scenario=scenario,data_dir=data_dir,extra_filename=extra_filename)

    #Make cumulative soil moisture netcdf file

    smvar='mrsol'
    fileout=f'{data_dir}/multi_model/{smvar}cum_{extra_filename}files_ts_{scenario}.nc'
    if not Path(fileout).exists():
        mrso_startend_ts_xr=xr.open_dataset(f'{data_dir}/multi_model/{smvar}_startend_{extra_filename}files_ts_{scenario}.nc')
        tmp=xr.open_dataset(f'{data_dir}/multi_model/{smvar}_{extra_filename}files_ts_{scenario}.nc')
        cum_sm_wet_ts=mrso_startend_ts_xr['var_wetend'].values-mrso_startend_ts_xr['var_wetstart'].values
        cum_sm_dry_ts=mrso_startend_ts_xr['var_dryend'].values-mrso_startend_ts_xr['var_drystart'].values
        tmp['var_wet']=(['model','time','lat','lon'],cum_sm_wet_ts)
        tmp['var_dry']=(['model','time','lat','lon'],cum_sm_dry_ts)
        tmp.to_netcdf(fileout)

    #Do wintersummer time series
    for z in np.arange(0,len(varnames)):
        varname=varnames[z]
        fileout=f'/Volumes/Data3/drought_paper_2_data/cmip/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        print(varname,fileout)
        if not Path(fileout).exists():
            make_ts_wintersummer_file(startdate,enddate,varname,fileout,model_list,startyear,endyear,scenario=scenario,data_dir=data_dir)

    #Calculate the soil moisture cumulated files from the wintersummer startend files and/

    fileout=f'{data_dir}/multi_model/{smvar}cum_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    if not Path(fileout).exists():
        mrso_wintersummer_xr=xr.open_dataset(f'{data_dir}/multi_model/{smvar}_wintersummer_{extra_filename}files_ts_{scenario}.nc')
        cum_sm_summer_ts=mrso_wintersummer_xr['var_summerend'].values-mrso_wintersummer_xr['var_summerstart'].values
        cum_sm_winter_ts=mrso_wintersummer_xr['var_winterend'].values-mrso_wintersummer_xr['var_winterstart'].values
        mrso_wintersummer_xr['var_summer']=(['model','time','lat','lon'],cum_sm_summer_ts)
        mrso_wintersummer_xr['var_winter']=(['model','time','lat','lon'],cum_sm_winter_ts)
        mrso_wintersummer_xr.to_netcdf(fileout)

    #Do calendar season time series:
    for z in np.arange(0,len(varnames)):
        varname=varnames[z]
        print(varname)

        fileout=f'/Volumes/Data3/drought_paper_2_data/cmip/multi_model/{varname}_allcalseas_{extra_filename}files_ts_{scenario}.nc'
        if not Path(fileout).exists():
            make_ts_all_calseas_file(startdate,enddate,varname,fileout,model_list,startyear,endyear,scenario=scenario,data_dir=data_dir)

    #Do calendar season cumulations:
    fileout=f'/Volumes/Data3/drought_paper_2_data/cmip/multi_model/{smvar}cum_allcalseas_{extra_filename}files_ts_{scenario}.nc'
    if not Path(fileout).exists():
        make_ts_cal_cumulation_file(startdate,enddate,smvar,fileout,model_list,startyear,endyear,scenario=scenario,data_dir=data_dir)
