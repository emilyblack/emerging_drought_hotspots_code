import warnings
warnings.filterwarnings("ignore")

import geopandas
import xarray as xr
from shapely.geometry import mapping
import numpy as np
import matplotlib.pyplot as plt
import glob
from scipy.ndimage import uniform_filter1d
from scipy.stats import ttest_ind
import pandas as pds
import os
import shutil
import cartopy
import math
import copy
import matplotlib.gridspec as gridspec
import datetime as dtmod
from scipy.stats import pearsonr
import glob
import sys
import math


working_dir='.'
data_dir='.'

def run_seasonality():
    dataset_list=glob.glob('pr*global.nc')
    
    for z in np.arange(0,len(dataset_list)):
        dataset=dataset_list[int(z)]
        varname='pr'
        number_years=5
        window_start=0
        window_end=72
        land_sea=np.load('land_sea_wrapped.npy')
        fileout=dataset[0:-3]+'_seasonality.nc'
        if os.path.exists(fileout) == False:
            print(dataset)
            year_start=1940
            year_end=int(1850+(len(xr.open_dataset(dataset)['time'].values)/12))-1
            seasonality(dataset,varname,year_start,year_end,number_years,window_start,window_end,land_sea,fileout)
        
def seasonality(dataset,varname,year_start,year_end,number_years,window_start,window_end,land_sea,fileout):
    years=np.arange(year_start,year_end+1)
    yearlist_twoyears=np.arange(year_start,year_end)
    year_length=72
    datain_interp_read_in=interpolate_pentads(varname,year_start,year_end,dataset=dataset)
    yearlist=np.arange(year_start,year_end+1)
    for z in np.arange(number_years,len(yearlist)-number_years):
        yearin=yearlist[z]
        start_pentad=(yearin-year_start)*72-number_years*72
        end_pentad=start_pentad+number_years*72*2-1
        datain_interp_read_in['time']=np.arange(0,len(datain_interp_read_in['time'].values))
        datain_interp=datain_interp_read_in.sel(time=slice(start_pentad,end_pentad))
        start11=np.nan*np.ones((datain_interp[varname].shape[1],datain_interp[varname].shape[2]))
        start22=np.nan*np.ones((datain_interp[varname].shape[1],datain_interp[varname].shape[2]))
        end11=np.nan*np.ones((datain_interp[varname].shape[1],datain_interp[varname].shape[2]))
        end22=np.nan*np.ones((datain_interp[varname].shape[1],datain_interp[varname].shape[2]))

        for j in np.arange(0,len(datain_interp['lon'].values)):
            for i in np.arange(0,len(datain_interp['lat'].values)):
                lonin=datain_interp['lon'].values[j]
                latin=datain_interp['lat'].values[i]
                timeseries=datain_interp.sel(lon=lonin,lat=latin,method='Nearest')
                timeseries=timeseries[varname].values
                alpha = np.mean(timeseries)
                if math.isnan(alpha):
                    start11[i,j],end11[i,j],start22[i,j],end22[i,j]=np.nan,np.nan,np.nan,np.nan
                else:
                    start11[i,j],end11[i,j],start22[i,j],end22[i,j]=find_water_year_pentad(timeseries)
        if z == number_years:
            start11_all=np.expand_dims(start11,axis=0)
            end11_all=np.expand_dims(end11,axis=0)
            start22_all=np.expand_dims(start22,axis=0)
            end22_all=np.expand_dims(end22,axis=0)
        else:
            start11_all=np.append(start11_all,np.expand_dims(start11,axis=0),axis=0)
            end11_all=np.append(end11_all,np.expand_dims(end11,axis=0),axis=0)
            start22_all=np.append(start22_all,np.expand_dims(start22,axis=0),axis=0)
            end22_all=np.append(end22_all,np.expand_dims(end22,axis=0),axis=0)
    start11_start=np.repeat(np.expand_dims(start11_all[0,:,:],axis=0),repeats=number_years,axis=0)
    end11_start=np.repeat(np.expand_dims(end11_all[0,:,:],axis=0),repeats=number_years,axis=0)
    start22_start=np.repeat(np.expand_dims(start22_all[0,:,:],axis=0),repeats=number_years,axis=0)
    end22_start=np.repeat(np.expand_dims(end11_all[0,:,:],axis=0),repeats=number_years,axis=0)
    start11_end=np.repeat(np.expand_dims(start11_all[-1,:,:],axis=0),repeats=number_years,axis=0)
    end11_end=np.repeat(np.expand_dims(end11_all[-1,:,:],axis=0),repeats=number_years,axis=0)
    start22_end=np.repeat(np.expand_dims(start22_all[-1,:,:],axis=0),repeats=number_years,axis=0)
    end22_end=np.repeat(np.expand_dims(end11_all[-1,:,:],axis=0),repeats=number_years,axis=0)
    start11=np.concatenate((start11_start,start11_all,start11_end),axis=0)
    end11=np.concatenate((end11_start,end11_all,end11_end),axis=0)
    start22=np.concatenate((start22_start,start22_all,start22_end),axis=0)
    end22=np.concatenate((end22_start,end22_all,end22_end),axis=0)

    ds=xr.Dataset(data_vars=dict(
        start11=(['year','lat','lon'],start11),
        end11=(['year','lat','lon'],end11),
        start22=(['year','lat','lon'],start22),
        end22=(['year','lat','lon'],end22)),
        coords=dict(
        lon=datain_interp['lon'].values,
        lat=datain_interp['lat'].values,
        year=yearlist)
        )


    precip=datain_interp_read_in[varname].values
    lon=datain_interp_read_in['lon'].values
    lat=datain_interp_read_in['lat'].values
    precip_reshape=np.reshape(precip,newshape=(int(precip.shape[0]/year_length),year_length,precip.shape[1],precip.shape[2]))
    precip_twoyears=np.append(precip_reshape[0:-1,:,:,:],precip_reshape[1:,:,:,:],axis=1)

    for z in np.arange(0,len(yearlist_twoyears)):
        yearin=yearlist_twoyears[z]
        print(yearin)
        ds_oneyear=ds.sel(year=yearin)

        start11=ds_oneyear['start11'].values
        end11=ds_oneyear['end11'].values
        start22=ds_oneyear['start22'].values
        end22=ds_oneyear['end22'].values
        tmp_season_mask=np.nan*np.ones((precip_reshape.shape[1:4]))
        for i in np.arange(0,tmp_season_mask.shape[0]):
            for j in np.arange(0,tmp_season_mask.shape[1]):
                for k in np.arange(0,tmp_season_mask.shape[2]):
                    if end11[j,k] <= 72:
                        if i >= start11[j,k] and i <= end11[j,k]:
                            tmp_season_mask[i,j,k] = 1
                        else:
                            tmp_season_mask[i,j,k] = 0
                    if end11[j,k] > 72:
                        tmp_end11=end11[j,k]-72
                        if i > 0 and i <= tmp_end11:
                            tmp_season_mask[i,j,k] = 1
                        elif i >= start11[j,k] and i <= 72:
                            tmp_season_mask[i,j,k] = 1
                        else:
                            tmp_season_mask[i,j,k] = 0
        if z == 0:
            rainy_season_mask=np.expand_dims(tmp_season_mask,axis=0)
        else:
            rainy_season_mask=np.append(rainy_season_mask,np.expand_dims(tmp_season_mask,axis=0),axis=0)


    rainy_mask_xr=xr.Dataset(data_vars=dict(
        rainy_season_mask=(['year','pentad','lat','lon'],rainy_season_mask)
        ),
        coords=dict(
        lon=datain_interp['lon'].values,
        lat=datain_interp['lat'].values,
        pentad=np.arange(1,73),
        year=yearlist_twoyears
        )
        )
    rainy_mask_xr.to_netcdf('rainy_mask_decade.nc',engine='scipy')
    rainy_season_mask=rainy_mask_xr['rainy_season_mask'].values
    years=ds['year'].values
    ds=ds.isel(year=slice(0,len(years)-1))
    ds['land_sea'] = (['lat','lon'],land_sea)
    ds['rainy_season_mask'] = (['year','pentad','lat','lon'],rainy_season_mask)
    ds.to_netcdf(fileout,engine='scipy')
    
def find_water_year_pentad(timeseries):
    '''
    Identify up to two rainy seasons in a time series of pentad data
    :param: timeseries: numpy array of the time series of data. The data are assumed to start at pentad 1. 
    :returns: a list containing four values representing 
    the start and end of the two rainy seasons: start11, end11, start22, end22. 
    If a second season is not identified start22 and end22 are set to nan
    '''
    times=np.copy(timeseries)
    year_length=72
    length = len(times)
    if length%year_length != 0:
        raise ValueError('The timeseries must be a multiple of year_length long. Please try again')
    alpha = np.mean(timeseries)
    if math.isnan(alpha):
        raise ValueError('The timeseries contains NaNs. Please remove and try again')

    beta = np.zeros(year_length)
    for day in np.arange(year_length):
        beta[day] = np.mean(timeseries[day::year_length])

    # Find beta - alpha
    # This is the climatological daily mean rainfall anomaly
    bma = beta - alpha
    gamma = bma.copy()
    for day in np.arange(year_length):
        gamma[day] = np.sum(bma[0:day+1])


    # Use alternative method for bimodal seasons
    # First use multiple months on each end to ensure seasons over the calendar year end are captured
    # Then take the moving average
    gamma_curve    = np.concatenate((gamma[-10:],gamma, gamma[0:17]))
    smoothed_gamma = MovingAverage(gamma_curve, 6)
    # Use the functions above to identify min and max in the data
    maxs = []
    mins = []
    for point in np.arange(4,len(smoothed_gamma)-4):
        if is_it_max(smoothed_gamma, point) == True:
            maxs.append(point)
        if is_it_min(smoothed_gamma, point) == True:
            mins.append(point)

    pairs = []
    lengths = []
    for m in mins:
        loc = np.where(maxs>m)
        try:
            pairs.append([m, maxs[loc[0][0]]] )
            lengths.append(maxs[loc[0][0]]-m)
        except: # This means there is no max after that min
            continue
    pairs = []
    lengths = []
    for m in mins:
        loc = np.where(maxs>m)
        try:
            pairs.append([m, maxs[loc[0][0]]] )
            lengths.append(maxs[loc[0][0]]-m)
        except: # This means there is no max after that min
            continue
    try:
        dates = np.concatenate((np.arange(year_length-10+3,year_length), np.arange(0,year_length+17-3)))
        longest = np.argsort(lengths)[-1]
        slongest = np.argsort(lengths)[-2]
        start11 = dates[pairs[longest][0]]
        end11 = dates[pairs[longest][1]]
        start22 = dates[pairs[slongest][0]]
        end22 = dates[pairs[slongest][1]]
        # If two seasons have used the same end then try again
        # The longer version is kept and the next is tried
        # If they all have the same end then NaNs are returned
        iterr = 0
        while int(end22)==int(end11) and iterr<len(lengths)-2:
            tlongest = np.argsort(lengths)[-3-iterr]
            start22 = dates[pairs[tlongest][0]]
            end22 = dates[pairs[tlongest][1]]
            iterr+=1
        if int(end22)==int(end11) and iterr == len(lengths)-2:
            start22 = float('nan')
            end22 = float('nan')

    # This means that two seasons were not returned initially and added to pairs
    # All the maxs have year_length added to ensure that all possible pairs have been considered
    # The seasons are then looked for in the same way
    except:
        dates = np.concatenate((np.arange(year_length-10+3,year_length), np.arange(0,200)))
        if len(lengths)==0:
            nmax = []
            for m in maxs:
                nmax.append(m)
                nmax.append(m+year_length)
            maxs = np.sort(nmax)
        for m in mins:
            loc = np.where(maxs>m)
            try:
                pairs.append([m, maxs[loc[0][0]]] )
                lengths.append(maxs[loc[0][0]]-m)
            except:
                continue

        if len(lengths)>1: # More than one season found
            longest = np.argsort(lengths)[-1]
            slongest = np.argsort(lengths)[-2]
            start11 = dates[pairs[longest][0]]
            end11 = dates[pairs[longest][1]]
            start22 = dates[pairs[slongest][0]]
            end22 = dates[pairs[slongest][1]]
            # If two seasons have used the same end then try again
            # The longer version is kept and the next is tried
            # If they all have the same end then NaNs are returned
            iterr = 0
            while (int(end22)==int(end11) or int(end22)==int(end11)+year_length or int(end22)+year_length==int(end11)) and iterr<len(lengths)-2:
                tlongest = np.argsort(lengths)[-3-iterr]
                start22 = dates[pairs[tlongest][0]]
                end22 = dates[pairs[tlongest][1]]
                iterr+=1
            if (int(end22)==int(end11) or int(end22)==int(end11)+year_length or int(end22)+year_length==int(end11)) and iterr == len(lengths)-2:
                start22 = float('nan')
                end22 = float('nan')

        elif len(lengths)==1: # One season found
            longest = np.argsort(lengths)[-1]
            start11 = dates[pairs[longest][0]]
            end11 = dates[pairs[longest][1]]
            start22 = float('nan')
            end22 = float('nan')
        else:
            start22 = float('nan')
            end22 = float('nan')
            start11 = float('nan')
            end11 = float('nan')

    # Add year_length if start is after the end (should not be due to method)
    if start11>end11:
        end11 = end11+year_length
    if start22>end22:
        end22 = end22+year_length
    return start11,end11,start22,end22
    
def interpolate_pentads(varname,startyear,endyear,dataset='/Users/emily/Documents/new_documents/drought_paper_2/analysis/data/era5/era5_19402023.nc'):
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
def is_it_min(listt, index):
    '''
    Utility function to mask a list on whether or not a value in a list is the minimum of the list of values
    :param listt: Input list
    :param index: Input the index of the value in the list
    :returns: Boolean True if the value is the minimum in the list; Boolean False if the value is not the minimum in the list
    '''

    test_value = listt[index]
    test_list = listt[index-4:index+5]
    if np.argmin(test_list) == 4:
        return True
    else:
        return False

def is_it_max(listt, index):
    '''
    Utility function to mask a list on whether or not a value in a list is the maximum of the list of values
    :param: listt: Input list
    :param: index: Input the index of the value in the list
    :returns: Boolean True if the value is the maximum in the list; Boolean False if the value is not the maximum in the list
    '''

    test_value = listt[index]
    test_list = listt[index-4:index+5]
    if np.argmax(test_list) == 4:
        return True
    else:
        return False
def MovingAverage(a, W):
    '''
    Utility function to calculate the running mean over a 1D array
    :param a: Input numpy array
    :param W: Input rolling mean window
    :returns: smoothed array
    '''
    window= np.ones(int(W))/float(W)
    return np.convolve(a,W, 'valid')
if __name__ == '__main__':
    run_seasonality(*sys.argv[1:])

