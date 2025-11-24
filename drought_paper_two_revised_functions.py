# --- Standard library ---
import copy
import datetime as dt
import glob
import math
import os
import shutil
import warnings
warnings.filterwarnings("ignore")

# --- Third-party packages ---
import geopandas as gpd
import numpy as np
import pandas as pd
import pandas as pds #for legacy reasons
import xarray as xr
import xskillscore as xs
from scipy import stats
from scipy.stats import linregress
from pypdf import PdfReader, PdfWriter

# Cartopy / Matplotlib
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib import cm
from matplotlib.colors import ListedColormap, Normalize, BoundaryNorm
import matplotlib.patches as mpatches
import matplotlib.transforms as mtransforms

# Shapely
from shapely.geometry import mapping
from shapely.wkt import loads

# SciPy (specific functions only)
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

def make_regime_colorbar_simple(
    figname,
    width_in=6.88,   # ~17.5 cm: 2 × 3.44" panels
    height_in=1.0,   # ~2.5 cm high; increase if needed
    categories=(1, 2, 3, 4),
    labels=('Water', 'Energy', 'Extraction', 'Undefined'),
    colors=('blue', 'yellow', 'green', 'pink'),
    fontsize=6,
):
    """
    Standalone evaporative-regime colourbar with fixed physical size.

    width_in, height_in are the actual figure size in inches.
    """
    # Ensure inputs are lists in case tuples are passed
    categories = list(categories)
    labels = list(labels)
    colors = list(colors)

    # Colormap and norm consistent with the regime map
    cmap = mcolors.ListedColormap(colors[:len(categories)])
    bounds = np.arange(0.5, len(categories) + 1.5, 1.0)
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    # This sets the physical page size
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    ax.set_axis_off()

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    # Make the bar occupy most of the width
    cbar = fig.colorbar(
        sm,
        ax=ax,
        orientation='horizontal',
        ticks=categories,
        fraction=1,   # portion of axes height used by the bar
        pad=0.3,        # space for labels
        alpha=0.5
    )

    cbar.ax.set_xticklabels(labels)
    cbar.ax.tick_params(labelsize=fontsize)

    # *** CRITICAL PART ***
    # 1) Re-assert figure size (just in case),
    # 2) Explicitly disable tight bbox so figsize is respected.
    fig.set_size_inches(width_in, height_in, forward=True)
    fig.savefig(figname, dpi=300, bbox_inches=None, pad_inches=0.0)
    plt.close(fig)
def make_regime_plot(
    varin,
    yearstart,
    yearend,
    model_ind,
    figname,
    filein_rad,
    filein_sm,
    filein_evap,
    figsize=(5, 5),
    ylim=(-90, 90),
    colorbar_flag=1,
    title='',
    textin='',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    threshold=0,
    figflag=1,
    lon_ticks=None,          # NEW: list/array of longitudes for ticks
    lat_ticks=None,          # NEW: list/array of latitudes for ticks
    show_lon_labels=True,    # NEW: whether to draw longitude ticks+labels
    show_lat_labels=True,    # NEW: whether to draw latitude ticks+labels
    show_outline=True,       # NEW: whether to draw the map outline/border
    panel_label=None,
    panel_label_pos=(-0.08, 1.02)
):

    """
    Create (optionally plot) a single-model evaporative-regime map for a time window.

    The function computes two correlation maps over the selected years:
      (1) shortwave radiation vs. evaporation
      (2) soil moisture vs. evaporation
    Then it classifies each grid cell into an evaporative regime using the
    sign/threshold of those correlations.

    Parameters
    ----------
    varin : str
        Variable name present in the input NetCDF files (used to index each file).
    yearstart : int
        First calendar year (inclusive) for analysis; internally referenced to 1940.
    yearend : int
        Last calendar year (exclusive) for analysis.
    model_ind : int
        Index selecting the model/member along the leading model dimension.
    figname : str
        Output path for the saved figure (used only if `figflag == 1`).
    filein_rad : str
        Path to NetCDF file from which `varin` will be read to represent radiation.
    filein_sm : str
        Path to NetCDF file from which `varin` will be read to represent soil moisture.
    filein_evap : str
        Path to NetCDF file from which `varin` will be read to represent evaporation.
    figsize : tuple of (float, float), optional
        Figure size in inches for the map. Default (5, 5).
    ylim : tuple of (float, float), optional
        Latitude limits for the plot (degrees). Default (-90, 90).
    colorbar_flag : int {0, 1}, optional
        If 1, draw a horizontal colorbar. Default 1.
    title : str, optional
        Matplotlib title for the plot.
    textin : str, optional
        Free text annotated near the lower-left of the map.
    data_dir : str, optional
        Directory used to read reference lon/lat and land-sea mask.
        Expects 'multi_model/mrsos_ts_ssp585.nc' to contain 'lon','lat','land_sea'.
    threshold : float, optional
        Threshold for classifying regimes using correlation values (see notes).
        Passed in the signature but (currently) not used due to an internal assignment.
    figflag : int {0, 1}, optional
        If 1, create and save the figure; if 0, skip plotting. Default 1.

    Returns
    -------
    regime : np.ndarray, shape (lat, lon)
        Integer categorical map of evaporative regimes:
          1 = Water-limited     (cor(SW,EVAP) < 0 and cor(SM,EVAP) > threshold)
          2 = Energy-limited    (cor(SW,EVAP) > 0 and cor(SM,EVAP) < -threshold)
          3 = Extraction-limited(cor(SW,EVAP) < 0 and cor(SM,EVAP) < -threshold)
          4 = Undefined/other

    Side Effects
    ------------
    If `figflag == 1`, saves `figname` with coastlines, ocean background, and
    an optional colorbar. Categories are plotted with a ListedColormap:
        1→blue, 2→yellow, 3→green, 4→pink.

    Notes
    -----
    * Year indexing is done relative to a fixed base year of 1940.
    * The correlation maps are computed by `correlation_map()` with pairwise NaN deletion.
    * The function reads lon/lat/land-sea mask from
      `{data_dir}/multi_model/mrsos_ts_ssp585.nc`.
    """
    yearstart_data = 1940
    lons = xr.open_dataset(data_dir + 'multi_model/mrsos_ts_ssp585.nc')['lon'].values
    lats = xr.open_dataset(data_dir + 'multi_model/mrsos_ts_ssp585.nc')['lat'].values
    land_sea = xr.open_dataset(data_dir + 'multi_model/mrsos_ts_ssp585.nc')['land_sea'].values

    yearstart_ind = yearstart - yearstart_data
    yearend_ind = yearend - yearstart_data

    var1 = xr.open_dataset(filein_rad)[varin].values[model_ind, yearstart_ind:yearend_ind, ...]
    var2 = xr.open_dataset(filein_evap)[varin].values[model_ind, yearstart_ind:yearend_ind, ...]
    correlation_sw_evap = correlation_map(var1, var2, title, 'myplot.png', land_sea, lons, lats, figflag)
    var1 = xr.open_dataset(filein_sm)[varin].values[model_ind, yearstart_ind:yearend_ind, ...]
    var2 = xr.open_dataset(filein_evap)[varin].values[model_ind, yearstart_ind:yearend_ind, ...]
    correlation_sm_evap = correlation_map(var1, var2, title, 'myplot.png', land_sea, lons, lats, figflag)

    correlation_var1 = copy.deepcopy(correlation_sw_evap)
    correlation_var2 = copy.deepcopy(correlation_sm_evap)

    extraction_var1 = copy.deepcopy(correlation_var1)
    extraction_var2 = copy.deepcopy(correlation_var2)

    regime = np.nan * np.ones(correlation_var1.shape)

    for i in np.arange(0, correlation_var1.shape[0]):
        for j in np.arange(0, correlation_var1.shape[1]):
            if (correlation_var1[i, j] < 0) & (correlation_var2[i, j] > threshold):  # Water limitation
                regime[i, j] = 1
            elif (correlation_var1[i, j] > 0) & (correlation_var2[i, j] < -1 * threshold):  # Radiation/Energy limitation
                regime[i, j] = 2
            elif (correlation_var1[i, j] < 0) & (correlation_var2[i, j] < -1 * threshold):  # Extraction limitation
                regime[i, j] = 3
            else:
                regime[i, j] = 4

    # Define categories and colors
    categories = [1, 2, 3, 4]
    colors = ['blue', 'yellow', 'green', 'pink']
    cmap = mcolors.ListedColormap(colors)
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    if figflag == 1:
        fig = plt.figure(tight_layout=True, dpi=300, figsize=figsize)
        
        #plt.rcParams['font.family'] = 'sans-serif'
        #plt.rcParams['font.sans-serif'] = ['Arial']   # or 'Helvetica' if available

        ax = plt.axes(projection=ccrs.PlateCarree())
        ax.tick_params(labelsize=6)

        ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    # --- make the map box (outline) a finer line ---
        if 'geo' in ax.spines:
            ax.spines['geo'].set_linewidth(0.1)   # try 0.3 or 0.25
            # optional: change colour too
            # ax.spines['geo'].set_edgecolor('black')

        pcm = plt.pcolormesh(lons, lats, regime, cmap=cmap, norm=norm, alpha=0.5)

        plt.title(title,fontsize=6)
        plt.ylim(ylim)

        # -------------------------------
        # Axis outline / map border
        # -------------------------------
        #if not show_outline:
            # Hide the cartopy "geo" outline (frame)
        #    ax.outline_patch.set_edgecolor('none')

        # -------------------------------
        # Longitude / latitude ticks
        # -------------------------------
        # If user did not pass ticks, default to 20° grid over data/plot range
        if lon_ticks is None:
            lon_min, lon_max = lons.min(), lons.max()
            lon_start = np.ceil(lon_min / 20.0) * 20.0
            lon_end   = np.floor(lon_max / 20.0) * 20.0
            lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

        if lat_ticks is None:
            lat_min, lat_max = ylim
            lat_start = np.ceil(lat_min / 20.0) * 20.0
            lat_end   = np.floor(lat_max / 20.0) * 20.0
            lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

        # -------- Longitudes --------
        if show_lon_labels:
            ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())

            lon_labels = []
            for lon in lon_ticks:
                # Convert 0–360 → -180–180 for labelling
                lab_lon = ((lon + 180.0) % 360.0) - 180.0
                if lab_lon < 0:
                    lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
                elif lab_lon > 0:
                    lon_labels.append(rf'${int(lab_lon)}^\circ$E')
                else:
                    lon_labels.append(r'$0^\circ$')

            ax.set_xticklabels(lon_labels)
        else:
            ax.set_xticks([])
            ax.set_xticklabels([])

        # -------- Latitudes ---------
        if show_lat_labels:
            ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

            lat_labels = []
            for lat in lat_ticks:
                if lat < 0:
                    lat_labels.append(rf'${abs(int(lat))}^\circ$S')
                elif lat > 0:
                    lat_labels.append(rf'${int(lat)}^\circ$N')
                else:
                    lat_labels.append(r'$0^\circ$')

            ax.set_yticklabels(lat_labels)
        else:
            ax.set_yticks([])
            ax.set_yticklabels([])

        ax.tick_params(labelsize=6, width=0.1)
# ---- NEW: panel letter ----
        if panel_label is not None:
            ax.text(
                panel_label_pos[0],
                panel_label_pos[1],
                panel_label,
                transform=ax.transAxes,
                ha='left',
                va='top',
                fontweight='bold',
                fontsize=6,   # within Nature’s 5–7 pt guidance
                clip_on=False,
            )

        # -------------------------------
        # Existing stuff
        # -------------------------------
        ax.coastlines()
        #print("colorbar_flag inside make_regime_plot:", colorbar_flag)

        if colorbar_flag == 1:
            cbar = plt.colorbar(
                pcm, ax=ax, ticks=categories,
                orientation='horizontal', shrink=0.8, pad=0.1
            )
            cbar.ax.set_xticklabels(['Water', 'Energy', 'Extraction', 'Undefined'])
            cbar.ax.tick_params(labelsize=6)

        # IMPORTANT: remove any global plt.xticks([])/plt.yticks([]) lines
        plt.text(-175, ylim[0] + 5, textin)
        # Make the axes fill most of the figure, but stay inside [0,1]
        ax.set_position([0.12, 0.12, 0.76, 0.76])

        
        #plt.tight_layout()
        plt.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.0)



    return regime

def make_regime_plot_mm(
    varin,
    yearstart,
    yearend,
    filein_sm,
    filein_evap,
    filein_rad,
    figname,
    figsize,
    ylim=(-90, 90),
    colorbar_flag=1,
    title='',
    textin='',
    era_flag=1,
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    lon_ticks=None,          # NEW: list/array of longitudes for ticks
    lat_ticks=None,          # NEW: list/array of latitudes for ticks
    show_lon_labels=True,    # NEW: whether to draw longitude ticks+labels
    show_lat_labels=True,    # NEW: whether to draw latitude ticks+labels
    show_outline=True,       # NEW: whether to draw the map outline/border
    panel_label=None,
    panel_label_pos=(-0.08, 1.02)


):
    """
    Multi-model evaporative regimes: modal map and agreement markers.

    Iterates over models present in `filein_sm`, generates a regime map per model
    (by calling `make_regime_plot` without plotting), stacks them, computes:
      * the modal regime per grid cell, and
      * the count of models that agree with the modal class.
    It then plots the modal regime and marks grid cells with ≥ 67% model agreement.

    Parameters
    ----------
    varin : str
        Variable name used to read from the three input data files.
    yearstart, yearend : int
        Calendar-year bounds (inclusive/exclusive) passed to `make_regime_plot`.
    filein_sm : str
        NetCDF path providing soil moisture `varin` and also containing
        coordinates ('lon', 'lat'), a 'land_sea' mask, and a 'model' dimension.
    filein_evap : str
        NetCDF path providing evaporation `varin`.
    filein_rad : str
        NetCDF path providing radiation `varin`.
    figname : str
        Output path for the saved multi-model modal-regime figure.
    figsize : tuple of (float, float)
        Figure size in inches.
    ylim : tuple of (float, float), optional
        Latitude limits for the plot (degrees). Default (-90, 90).
    colorbar_flag : int {0, 1}, optional
        If 1, draw a horizontal colorbar. Default 1.
    title : str, optional
        Matplotlib title for the multi-model plot.
    textin : str, optional
        Free text annotated near the lower-left of the map.
    era_flag : int {0, 1}, optional
        If 1, start the model loop at index 0; otherwise start at 1 (e.g., to skip ERA).
    data_dir : str, optional
        Passed through to `make_regime_plot` (used there for reference geography).

    Returns
    -------
    regime_all : np.ndarray, shape (n_models_used, lat, lon)
        Stack of per-model regime maps (see `make_regime_plot` for the encoding).

    Side Effects
    ------------
    Saves `figname` showing the modal regime and red 'x' markers where agreement
    count ≥ 67% of model count.

    Notes
    -----
    * Agreement threshold is fixed at 67%.
    * Categories/colors match the single-model map:
        1→blue, 2→yellow, 3→green, 4→pink.
    """
    yearstart_data = 1940
    threshold = 0
    lons = xr.open_dataset(filein_sm)['lon'].values
    lats = xr.open_dataset(filein_sm)['lat'].values
    land_sea = xr.open_dataset(filein_sm)['land_sea'].values
    models = xr.open_dataset(filein_sm)['model']

    yearstart_ind = yearstart - yearstart_data
    yearend_ind = yearend - yearstart_data

    if era_flag == 1:
        start_model_ind = 0
    else:
        start_model_ind = 1

    for i in np.arange(start_model_ind, len(models)):
        model_ind = i
        print(model_ind)

        regime = make_regime_plot(
            varin,
            yearstart,
            yearend,
            model_ind,
            'myplot.png',
            filein_rad,
            filein_sm,
            filein_evap,
            figsize=(5, 5),
            ylim=(-90, -90 + 180),
            colorbar_flag=1,
            title='',
            textin='',
            data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
            figflag=0,
        )
        if i == start_model_ind:
            regime_all = np.expand_dims(regime, axis=0)
        else:
            regime_all = np.append(regime_all, np.expand_dims(regime, axis=0), axis=0)

    mmm_regimes = scipy.stats.mode(regime_all, axis=0)
    mmm_regimes_mode = mmm_regimes[0][0, ...]
    mmm_regimes_count = mmm_regimes[1][0, ...]
    lons_list = []
    lats_list = []
    for i in np.arange(0,mmm_regimes_mode.shape[0],2):
        for j in np.arange(0,mmm_regimes_mode.shape[1],2):
            if mmm_regimes_count[i, j] >= int(0.67 * len(models)):
                lons_list.append(lons[j])
                lats_list.append(lats[i])

    categories = [1, 2, 3, 4]
    colors = ['blue', 'yellow', 'green', 'pink']
    cmap = mcolors.ListedColormap(colors)
    bounds = [0.5, 1.5, 2.5, 3.5, 4.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig = plt.figure(tight_layout=True, dpi=300, figsize=figsize)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.tick_params(labelsize=6)
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    
    # --- make the map box (outline) a finer line ---
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)   # try 0.3 or 0.25
        # optional: change colour too
        # ax.spines['geo'].set_edgecolor('black')

    pcm = plt.pcolormesh(lons, lats, mmm_regimes_mode, cmap=cmap, norm=norm, alpha=0.5)
    plt.scatter(lons_list, lats_list, marker='o', s=1.5, color='black',alpha=0.5)
    plt.title(title,fontsize=6)
    plt.ylim(ylim)
    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    # If user did not pass ticks, default to 20° grid over data/plot range
    
    if lon_ticks is None:
        lon_min, lon_max = lons.min(), lons.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())

        lon_labels = []
        for lon in lon_ticks:
            # Convert 0–360 → -180–180 for labelling
            lab_lon = ((lon + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')

        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])
    ax.tick_params(labelsize=6)
    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

        lat_labels = []
        for lat in lat_ticks:
            if lat < 0:
                lat_labels.append(rf'${abs(int(lat))}^\circ$S')
            elif lat > 0:
                lat_labels.append(rf'${int(lat)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')

        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    ax.tick_params(labelsize=6, width=0.1)
    
# ---- NEW: panel letter ----
    if panel_label is not None:
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,   # within Nature’s 5–7 pt guidance
            clip_on=False,
        )
    ax.coastlines()
    if colorbar_flag == 1:
        cbar = plt.colorbar(pcm, ax=ax, ticks=categories, orientation='horizontal', shrink=0.8, pad=0.1)
        cbar.ax.set_xticklabels(['Water', 'Energy', 'Extraction', 'Undefined'])

            
    ax.set_position([0.12, 0.12, 0.76, 0.76])
    plt.text(-175, ylim[0] + 5, textin)
    plt.tight_layout()
    plt.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.0)

    return regime_all


def correlation_map(
    var1,
    var2,
    title,
    figname,
    land_sea,
    lons,
    lats,
    figflag=0,
    detrend_flag=0,
):
    """
    Grid-cellwise Pearson correlation between two 3-D fields (time × lat × lon).

    For each (lat, lon), computes the Pearson correlation between `var1[:, i, j]`
    and `var2[:, i, j]` after masking time steps where either series is NaN.
    Optionally detrends each 1-D series (linear) before correlation. The output map
    is multiplied elementwise by the provided land-sea mask.

    Parameters
    ----------
    var1, var2 : np.ndarray, shape (time, lat, lon)
        Time–latitude–longitude arrays. Must have the same shape.
    title : str
        Title for the optional figure (used if `figflag != 0`).
    figname : str
        Output path for the optional saved figure (used if `figflag != 0`).
    land_sea : np.ndarray, shape (lat, lon)
        Multiplicative mask (e.g., 1 over land, NaN/0 elsewhere).
    lons, lats : array_like
        1-D longitude and latitude arrays for plotting.
    figflag : int {0, 1}, optional
        If non-zero, render and save a PlateCarree map of correlations. Default 0.
    detrend_flag : int {0, 1}, optional
        If 1, apply `scipy.signal.detrend` to each time series prior to correlation.

    Returns
    -------
    correlation_out : np.ndarray, shape (lat, lon)
        Pearson correlation coefficient in [-1, 1] for each grid cell, after masking
        and multiplication by `land_sea`. Grid cells with <= 10 valid time steps are NaN.

    Notes
    -----
    * Pairwise deletion for NaNs: only common non-NaN time steps are used per grid cell.
    * If `figflag != 0`, the function saves a map using the 'seismic' colormap (vmin=-1, vmax=1).
    """
    correlation_out = np.nan * np.ones((var1.shape[1], var1.shape[2]))
    for i in np.arange(0, var1.shape[1]):
        for j in np.arange(0, var1.shape[2]):
            ts_var1 = var1[:, i, j]
            ts_var2 = var2[:, i, j]
            if np.isnan(np.nansum(ts_var1 * ts_var2)) == False:
                bad = ~np.logical_or(np.isnan(ts_var1), np.isnan(ts_var2))

                ts_var1 = np.compress(bad, ts_var1)
                ts_var2 = np.compress(bad, ts_var2)
                if detrend_flag == 1:
                    ts_var1 = detrend(ts_var1)
                    ts_var2 = detrend(ts_var2)

                if len(ts_var1) > 10:
                    correlation_out[i, j] = pearsonr(ts_var1, ts_var2)[0]
                else:
                    correlation_out[i, j] = np.nan

    correlation_out = correlation_out * land_sea

    if figflag != 0:
        from cartopy import config
        import cartopy.crs as ccrs
        plt.clf()
        fig = plt.figure(figsize=(5, 3), dpi=300)
        ax = plt.axes(projection=ccrs.PlateCarree())
        plt.title(title)
        plt.pcolormesh(lons, lats, correlation_out, cmap='seismic', vmin=-1, vmax=1)
        plt.colorbar(shrink=0.75, orientation='horizontal')
        ax.coastlines()
        plt.savefig(figname)
    return correlation_out



def temp_sm_regimes_revised_figs(
    temp_bins,
    startyear_late,
    endyear_late,
    seas,
    model_ind,
    figname,
    ylim,
    textin,
    legend_flag=0,
    extra_filename='',
    seastype='',
    latmin=-40,
    latmax=40,
    xlim=(0, 10),
    size_legend_counts=(50, 500, 2000),  # <-- examples for the size legend
    scenario='ssp585',
    figsize = (3.44,3.44),
    panel_label='a.',
    panel_label_pos=(-0.2,1.1)
):
    """
    Scatter of SM change vs. binned temperature change by regime, with:
      - line through bin means
      - bubble size proportional to number of points in each bin
      - regime legend (optional via legend_flag)
      - bubble-size legend (manual examples)

    Notes
    -----
    * Bubble sizes use s = count / 5. The size legend uses the same scale.
    """
    # --- Gather data ---
    if model_ind == 'mm':
        for i in np.arange(1, 17):
            model_ind = i
            sm_change_in, tas_change_in, pr_change_in, regime_in = sm_pr_tas_areal_change_v9_figs(
                model_ind, seas, startyear_late, endyear_late, extra_filename, seastype, latmin, latmax,
            scenario=scenario)
            if i == 1:
                sm_change_in_all = sm_change_in.flatten()
                tas_change_in_all = tas_change_in.flatten()
                pr_change_in_all = pr_change_in.flatten()
                regime_in_all = regime_in.flatten()
            else:
                sm_change_in_all = np.append(sm_change_in_all, sm_change_in)
                tas_change_in_all = np.append(tas_change_in_all, tas_change_in)
                pr_change_in_all = np.append(pr_change_in_all, pr_change_in)
                regime_in_all = np.append(regime_in_all, regime_in)
    else:
        sm_change_in_all, tas_change_in_all, pr_change_in_all, regime_in_all = sm_pr_tas_areal_change_v9_figs(
            model_ind, seas, startyear_late, endyear_late, extra_filename, seastype, latmin, latmax,scenario=scenario
        )

    fs = 6

    # --- Helper to compute bin means and counts for a given regime value ---
    def compute_bin_stats(reg_val):
        tmpsm = copy.deepcopy(sm_change_in_all)
        tmptas = copy.deepcopy(tas_change_in_all)
        tmpsm[(regime_in_all != reg_val)] = np.nan
        tmptas[(regime_in_all != reg_val)] = np.nan
        # Digitize the temperature change into bins
        temp_bin_indices = np.digitize(tmptas, temp_bins)
        meandata, numdata = [], []
        for b in range(1, len(temp_bins)):
            bin_mask = (temp_bin_indices == b)
            bin_sm_changes = tmpsm[bin_mask]
            meandata.append(np.nanmean(bin_sm_changes))
            numdata.append(np.sum(~np.isnan(bin_sm_changes)))
        return np.array(meandata), np.array(numdata)

    # Compute for each regime
    meandata_W, num_W = compute_bin_stats(1)  # Water-limited
    meandata_E, num_E = compute_bin_stats(2)  # Energy-limited
    meandata_X, num_X = compute_bin_stats(3)  # Extraction-limited

    # --- Plot ---
    fig, ax = plt.subplots(figsize=figsize, dpi=300)

    # Water-limited
    sc1 = ax.scatter(
        temp_bins[:-1], meandata_W,
        s=num_W / 15.0,
        facecolors='blue',
        edgecolors='black',
        linewidth=0.25,
        alpha=0.7,              # tweak as you like
        label='Water-controlled',
    )
    ax.plot(temp_bins[:-1], meandata_W, lw=0.5, color='blue')

    # Energy-limited
    sc2 = ax.scatter(
        temp_bins[:-1], meandata_E,
        s=num_E / 15.0,
        facecolors='yellow',
        edgecolors='black',
        linewidth=0.25,
        alpha=0.5,
        label='Energy-controlled',
    )
    ax.plot(temp_bins[:-1], meandata_E, lw=0.5, color='orange')

    # Extraction-limited
    sc3 = ax.scatter(
        temp_bins[:-1], meandata_X,
        s=num_X / 15.0,
        facecolors='green',
        edgecolors='black',
        linewidth=0.25,
        alpha=0.25,
        label='Extraction-controlled',
    )
    ax.plot(temp_bins[:-1], meandata_X, lw=0.5, color='green')


    ax.set_ylim(ylim)
    ax.set_xlim(xlim)
    ax.axhline(0, color='black')

    ax.set_xlabel('Temperature change (K)', fontsize=fs)
    ax.set_ylabel('SM change (kg/m2)', fontsize=fs)
    ax.set_title(f"{textin}", fontsize=fs)

    ax.tick_params(axis='x', labelsize=fs, rotation=45)
    ax.tick_params(axis='y', labelsize=fs)

    # Regime legend (colors)
    leg1 = None
    if legend_flag == 1:
        leg1 = ax.legend(handles=[sc1, sc2, sc3], fontsize=fs, loc='upper left')
        if leg1 is not None and leg1.get_title() is not None:
            leg1.get_title().set_fontsize(fs)

    # --- Size legend (manual examples) ---
    # Uses same scale as the scatter: s = count / 5
    size_scale = 1 / 15.0
    size_handles = [
        ax.scatter([], [], s=c * size_scale, facecolor='none', edgecolor='black')
        for c in size_legend_counts
    ]
    size_labels = [f"{c}" for c in size_legend_counts]
    if legend_flag == 1:
        leg2 = ax.legend(size_handles, size_labels, title="Number of data points",
                         loc='lower left', frameon=True, fontsize=fs)
        leg2.get_title().set_fontsize(fs)

    # If we showed the regime legend, add it back so both are visible
    if leg1 is not None:
        ax.add_artist(leg1)
        
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    #plt.tight_layout()
    
    fig.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.0)
    #os.system('mogrify  -trim -border 30x30x30x30 -bordercolor white ' + figname)

    return sm_change_in_all, tas_change_in_all, pr_change_in_all, regime_in_all



def sm_pr_tas_areal_change_v9_figs(model_ind,seas,startyear_late,endyear_late,extra_filename,seastype,latmin,latmax,data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',scenario='ssp585'):
    startyear=1940
    startyear_early=1980
    endyear_early=2000
    #startyear_late=2070
    #endyear_late=2090
    #model_ind='mmm'

    lonmin=-180
    lonmax=180
    #latmin=40
    #latmax=70
    
    #latmin=-40
    #latmax=40

    startyear_earlyind=startyear_early-startyear
    endyear_earlyind=endyear_early-startyear
    startyear_lateind=startyear_late-startyear
    endyear_lateind=endyear_late-startyear
    
    #extra_filename=str(seastype+extra_filename)


    sm=xr.open_dataset(f'{data_dir}/multi_model/mrsolcum{seastype}_{extra_filename}files_ts_{scenario}.nc')
    pr=xr.open_dataset(f'{data_dir}/multi_model/pr{seastype}_{extra_filename}files_ts_{scenario}.nc')
    tas=xr.open_dataset(f'{data_dir}/multi_model/tas{seastype}_{extra_filename}files_ts_{scenario}.nc')

    #regimes=xr.open_dataset(data_dir+'multi_model/regimes_revised_20702090_mrrosfiles_wintersummer_allcalseasons_wetdry.nc')
    regimes=xr.open_dataset(data_dir+'multi_model/regimes_revised_19802000_mrsolfiles_wintersummer_allcalseasons_wetdry_ssp585.nc')

    sm=sm.sel(lon=slice(lonmin,lonmax),lat=slice(latmin,latmax))
    pr=pr.sel(lon=slice(lonmin,lonmax),lat=slice(latmin,latmax))
    tas=tas.sel(lon=slice(lonmin,lonmax),lat=slice(latmin,latmax))
    regimes=regimes.sel(lon=slice(lonmin,lonmax),lat=slice(latmin,latmax))





    #seas='jja'
    sm_change=np.nanmean(sm['var_'+seas][:,startyear_lateind:endyear_lateind,...],axis=1)-np.nanmean(sm['var_'+seas][:,startyear_earlyind:endyear_earlyind,...],axis=1)
    pr_change=90*86400*(np.nanmean(pr['var_'+seas][:,startyear_lateind:endyear_lateind,...],axis=1)-np.nanmean(pr['var_'+seas][:,startyear_earlyind:endyear_earlyind,...],axis=1))
    tas_change=np.nanmean(tas['var_'+seas][:,startyear_lateind:endyear_lateind,...],axis=1)-np.nanmean(tas['var_'+seas][:,startyear_earlyind:endyear_earlyind,...],axis=1)


    regime_seas=regimes['var_'+seas].values
    mmm_regimes=scipy.stats.mode(regime_seas,axis=0)[0][0,:,:]

    if model_ind=='mmm': #mmm is multi-model mean (data are averaged)
        sm_change_in=np.nanmean(sm_change,axis=0)
        pr_change_in=np.nanmean(pr_change,axis=0)
        tas_change_in=np.nanmean(tas_change,axis=0)
        regime_in=mmm_regimes


    elif model_ind=='mm': #mm is multi-model (data not averaged)
        sm_change_reg1=[]
        sm_change_reg2=[]
        sm_change_reg3=[]

        pr_change_reg1=[]
        pr_change_reg2=[]
        pr_change_reg3=[]

        tas_change_reg1=[]
        tas_change_reg2=[]
        tas_change_reg3=[]

        for i in np.arange(1,sm_change_in.shape[0]):
            sm_change_in=sm_change[i,...]
            pr_change_in=pr_change[i,...]
            tas_change_in=tas_change[i,...]
            regime_in=regime_seas[i,...]

            #tmp=copy.deepcopy(sm_change_in)
            #tmp=tmp[(regime_in != 1)] = np.nan
            #sm_change_reg1.append(np.nanmean(tmp))

            tmp = copy.deepcopy(sm_change_in)  # Create a copy of sm_change_in
            tmp[(regime_in != 1)] = np.nan  # Mask values where regime_in is not 1
            sm_change_reg1.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(sm_change_in)  # Create a copy of sm_change_in
            tmp[(regime_in != 2)] = np.nan  # Mask values where regime_in is not 1
            sm_change_reg2.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(sm_change_in)  # Create a copy of sm_change_in
            tmp[(regime_in != 3)] = np.nan  # Mask values where regime_in is not 1
            sm_change_reg3.append(np.nanmean(tmp))  # Calculate and append the mean

            tmp = copy.deepcopy(pr_change_in)  # Create a copy of pr_change_in
            tmp[(regime_in != 1)] = np.nan  # Mask values where regime_in is not 1
            pr_change_reg1.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(pr_change_in)  # Create a copy of pr_change_in
            tmp[(regime_in != 2)] = np.nan  # Mask values where regime_in is not 1
            pr_change_reg2.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(pr_change_in)  # Create a copy of pr_change_in
            tmp[(regime_in != 3)] = np.nan  # Mask values where regime_in is not 1
            pr_change_reg3.append(np.nanmean(tmp))  # Calculate and append the mean

            tmp = copy.deepcopy(tas_change_in)  # Create a copy of tas_change_in
            tmp[(regime_in != 1)] = np.nan  # Mask values where regime_in is not 1
            tas_change_reg1.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(tas_change_in)  # Create a copy of tas_change_in
            tmp[(regime_in != 2)] = np.nan  # Mask values where regime_in is not 1
            tas_change_reg2.append(np.nanmean(tmp))  # Calculate and append the mean
            tmp = copy.deepcopy(tas_change_in)  # Create a copy of tas_change_in
            tmp[(regime_in != 3)] = np.nan  # Mask values where regime_in is not 1
            tas_change_reg3.append(np.nanmean(tmp))  # Calculate and append the mean
    else:
        sm_change_in=sm_change[model_ind,...]
        pr_change_in=pr_change[model_ind,...]
        tas_change_in=tas_change[model_ind,...]
        regime_in=regime_seas[model_ind,...]
    
    return sm_change_in, tas_change_in, pr_change_in, regime_in



def plot_gs(varin,model,scenario,seas,extra_filename,vmin,vmax,cmap,startyear_early,endyear_early,startyear_late,endyear_late,marker_color='Black',model_list_file='/Volumes/Data3/drought_paper_2_data/cmip/model_list_mrros_only.csv',letter_label='',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',colorbar_label='% change',percent_flag=1,threshold=67,title_scenarioflag=0,figsize=(3.44,3.44),panel_label=None,figname='myplot.pdf',colorbar_pad_x=0.45,panel_label_pos=(-0.2,2),just_left_pad=False,cross_size=2):
    
    model_list=pds.read_csv(model_list_file,header=None)
    xlim=(-180,180)
    startyear=1940
    
    startearly=startyear_early-startyear
    endearly=endyear_early-startyear

    startlate=startyear_late-startyear
    endlate=endyear_late-startyear
    lon=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['lon'].values
    lat=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['lat'].values
    land_sea=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['land_sea'].values
    mask=None
    
    var_wet,var_dry,var_ann,var_summer,var_calann,var_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(
        varin, model, model_list, data_dir, extra_filename,scenario=scenario)
    
    
    if seas=='growing':
        var_trop=var_wet
        var_nh=var_summer
    if seas=='non_growing':
        var_trop=var_dry
        var_nh=var_winter
        
    #Tropics
    #Do change calculations: significance
    if seas == 'growing':
        varname='var_wet'
    if seas == 'non_growing':
        varname='var_dry'
    
    if model == 'mmm':
        filein=f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        nochange_coords=calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
    else:
        filein=f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir,model_list_file)
        nochange_coords=None
    
    if percent_flag == 1:
        var_trop_change=100*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))/np.nanmean(var_trop[startearly:endearly,:,:],axis=0)
    else:
        var_trop_change=land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))

    if varin.lower() in {'pr', 'evspsbl'}:
        tmp=xr.open_dataset(f'{data_dir}/multi_model/startend_{extra_filename}files_ts_{scenario}.nc')
        seas_length=5*(tmp['end_wet'].values-tmp['start_wet'].values)
        seas_length_early=np.nanmean(seas_length[1:,startearly:endearly,:,:],axis=(0,1))
        seas_length_late=np.nanmean(seas_length[1:,startlate:endlate,:,:],axis=(0,1))
        if percent_flag == 1:
            var_trop_change=100*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))/np.nanmean(var_trop[startearly:endearly,:,:],axis=0)
        else:
            var_trop_change=86400*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)*seas_length_late-np.nanmean(var_trop[startearly:endearly,:,:],axis=0)*seas_length_early)

    #Tropics
    title=None
    ylim=(-40,40)
    lon_ticks = np.arange(-120, 121, 60)
    lat_ticks = np.arange(-30, 31, 30)

    plot_variable_change(
        var_trop_change, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask,
        sig_coords, nochange_coords, colorbar_label=colorbar_label,   # <- no bar
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp1.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0], 0),
        figsize=figsize,
        just_left_pad=just_left_pad,
        colorbar_pad_x=colorbar_pad_x,
        cross_size=cross_size
    )

    #Extra-tropics
    ylim=(40,70)
    lon_ticks = np.arange(-180, 181, 60)   # e.g. every 60°
    lat_ticks = np.arange(60, 71, 15)      # 40N to 90N every 10°

    #title=f'{letter_label}) {seas} season {varin} change {model}\n {startyear_late}-{endyear_late}'
    SCENARIO_LABELS = {
    "historical": "Historical",
    "ssp126":     "SSP1-2.6",
    "ssp245":     "SSP2-4.5",
    "ssp370":     "SSP3-7.0",
    "ssp585":     "SSP5-8.5",
    }
    scenario_label= label_for(scenario, SCENARIO_LABELS)
    if title_scenarioflag == 0:
        title = format_title(letter_label, seas, varin, model, startyear_late, endyear_late)
    else:
        tmptitle= format_title(letter_label, seas, varin, model, startyear_late, endyear_late)
        title =f'{tmptitle} {scenario_label}'
    colorbar_label=None
    
    if seas == 'growing':
        varname='var_summer'
    if seas == 'non_growing':
        varname='var_winter'
    
    if model == 'mmm':
        filein=f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        nochange_coords=calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
    else:
        filein=f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir,model_list_file)
    
    
    if percent_flag == 1:
        var_nh_change=100*land_sea_nh*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))/np.nanmean(var_nh[startearly:endearly,:,:],axis=0)
    else:
        var_nh_change=land_sea_nh*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))

    if varin.lower() in {'pr', 'evspsbl'}:
        tmp=xr.open_dataset(f'{data_dir}/multi_model/startend_{extra_filename}files_ts_{scenario}.nc')
        if seas == 'growing':
            seas_length=5*5*5 #5 months of 5 pentads May-September
        if seas == 'non_growing':
            seas_length=7*5*5 #7 months of 5 pentads October-April
            
        
        
        if percent_flag == 1:
            var_nh_change=100*land_sea_nh*seas_length*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))/np.nanmean(var_nh[startearly:endearly,:,:],axis=0)
        else:
            var_nh_change=86400*land_sea_nh*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)*seas_length-np.nanmean(var_trop[startearly:endearly,:,:],axis=0)*seas_length)
    plot_variable_change(
        var_nh_change, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask,
        sig_coords, nochange_coords, colorbar_label=None,   # <- bar appears
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp2.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=False,
        panel_label=panel_label,
        panel_label_pos=panel_label_pos,
        figsize=figsize,
        just_left_pad=just_left_pad,
        colorbar_pad_x=colorbar_pad_x,
        cross_size=cross_size
    )
    
    vstack_pdfs(["tmp2.pdf", "tmp1.pdf"], figname, gap_points=0)
    #os.system('mogrify -trim  -border 15x0  -bordercolor white tmp1.png')
    #os.system('mogrify -trim -border 15x0 -bordercolor white tmp2.png')
    #os.system(f'convert -append tmp2.png tmp1.png plot_{letter_label}.png')
    #os.system(f'mogrify -trim -border 15x15x15x15 -bordercolor white plot_{letter_label}.png')
def make_change_colorbar(
    figname,
    vmin,
    vmax,
    cmap,
    label='% change',
    width_in=2.4,     # figure width in inches
    height_in=0.6,    # figure height in inches
    fontsize=6,
    ticks=None,       # optional: list/array of tick positions
    pad_x_in=0.05,    # extra padding (inches) left/right ONLY
    pad_y_in=0.0,     # extra padding (inches) bottom/top
    just_left_pad=False
):
    """
    Create a standalone horizontal colourbar for change maps and save as a PDF.

    Padding behaviour:
      - Tight in both directions by default.
      - pad_x_in adds extra space horizontally (left/right) only.
      - pad_y_in adds extra space vertically (bottom/top) only.
    """

    # Ensure we have a Colormap
    if isinstance(cmap, str):
        cm = plt.get_cmap(cmap)
    else:
        cm = cmap

    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)

    # Make a figure with explicit size
    fig = plt.figure(figsize=(width_in, height_in), dpi=300)

    # Colourbar axes: [left, bottom, width, height] in 0–1 figure coords
    # tweak these if you want the bar higher/lower or longer/shorter
    cax = fig.add_axes([0.12, 0.45, 0.76, 0.1])

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cm)
    sm.set_array([])

    cbar = fig.colorbar(
        sm,
        cax=cax,
        orientation='horizontal',
    )

    if ticks is not None:
        cbar.set_ticks(ticks)

    cbar.set_label(label, fontsize=fontsize)
    cbar.ax.tick_params(labelsize=fontsize)

    # ---- custom bbox with anisotropic padding ----
    # Draw once so tight bboxes are computed
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # Union of tight bboxes over all axes (just cax here, but general)
    bboxes = [ax.get_tightbbox(renderer) for ax in fig.axes]
    tight_bbox = mtransforms.Bbox.union(bboxes)

    # Convert from pixels to inches
    tight_in = tight_bbox.transformed(fig.dpi_scale_trans.inverted())

    
    x0 = tight_in.x0 - pad_x_in
    y0 = tight_in.y0 - pad_y_in
    
    if just_left_pad:
        x1 = tight_in.x1
    else:
        x1 = tight_in.x1 + pad_x_in
    y1 = tight_in.y1 + pad_y_in

    bbox_padded = mtransforms.Bbox.from_extents(x0, y0, x1, y1)

    # Save with our custom bbox; pad_inches=0 because we handled padding ourselves
    fig.savefig(figname, dpi=300, bbox_inches=bbox_padded, pad_inches=0.0)
    plt.close(fig)
def plot_variable_change(
    data, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask=None,
    sig_coords=None, nochange_coords=None, colorbar_label='% change',
    marker_color='Black', marker_style='o', marker_size=5, alpha=0.5,
    filename='plot.png',
    lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    colorbar_pad_x=0.45, #Tweak this to line up the colorbar with the panel
    just_left_pad=False,
    cross_size=2
):

    cm = plt.get_cmap(cmap)
    cm.set_bad("gray", alpha=0.5)
    data_plot = copy.deepcopy(data)

    plt.clf()
    # use the passed-in figsize instead of hard-coding
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())

    pcm = ax.pcolormesh(lon, lat, data_plot, cmap=cm, vmin=vmin, vmax=vmax, alpha=alpha)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

    if title is not None:
        ax.set_title(title, fontsize=6)


    # no-change and sig markers
    if nochange_coords is not None:
        lonlist_nochange, latlist_nochange = nochange_coords
        ax.scatter(
            lonlist_nochange, latlist_nochange,
            color=marker_color, marker='x', s=cross_size,
            linewidths=0.5, alpha=0.5
        )

    if sig_coords is not None:
        lonlist, latlist = sig_coords
        ax.scatter(
            lonlist, latlist,
            marker=marker_style,
            facecolors='Black',
            alpha=0.5,
            s=marker_size,
            linewidths=0.5,
        )

    # finer outline
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    ax.coastlines()
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    

    # axes fill most of the figure
    ax.set_position([0.12, 0.12, 0.76, 0.76])

    
    
    #old colorbar code
    #cbar = fig.colorbar(
    #    pcm,
    #    ax=ax,
    #    orientation='horizontal',
    #    pad=0.1,      # distance between map and bar
     #   fraction=0.03  # thickness: smaller = thinner bar
    #)
    #cbar.set_label(colorbar_label, fontsize=6)
    #cbar.ax.tick_params(labelsize=6)


    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    fig.savefig('panel_no_cb.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)
    
    if colorbar_label is not None:
        make_change_colorbar(
        'change_colorbar.pdf',
        vmin=vmin,
        vmax=vmax,
        cmap=cmap,
        label=colorbar_label,
        width_in=figsize[0],    # match your panel or row width
        height_in=0.6,   # enough room for bar + ticks + label
        fontsize=6,
        # ticks=np.arange(-20, 21, 10),
        pad_x_in=colorbar_pad_x,   # small left/right pad.
        pad_y_in=0.0,    # no extra vertical pad
        just_left_pad=just_left_pad
        )
        
        #move down
        vstack_pdfs(["panel_no_cb.pdf","change_colorbar.pdf"],filename)
    else:
        os.system(f"mv panel_no_cb.pdf {filename}")

    print(f"[INFO] Saved plot: {filename}")

def plot_variable_change_old(data, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask=None,
                         sig_coords=None, nochange_coords=None, colorbar_label='% change',
                         marker_color='Black', marker_style='o', marker_size=5, alpha=0.5,
                         filename='plot.png',    lon_ticks=None,          # NEW: list/array of longitudes for ticks
    lat_ticks=None,          # NEW: list/array of latitudes for ticks
    show_lon_labels=True,    # NEW: whether to draw longitude ticks+labels
    show_lat_labels=True,    # NEW: whether to draw latitude ticks+labels
    show_outline=True,       # NEW: whether to draw the map outline/border
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44,3.44)):
    """
    Generalized function to plot spatial maps with scatter overlays and colorbar.
    """
    cm = plt.get_cmap(cmap)
    cm.set_bad("gray", alpha=0.5)
    data_plot = copy.deepcopy(data)

    plt.clf()
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    plt.pcolormesh(lon, lat, data_plot, cmap=cm, vmin=vmin, vmax=vmax, alpha=alpha)
    plt.xlim(xlim)
    plt.ylim(ylim)
    if title is not None:
        plt.title(title)

    if colorbar_label:
        plt.colorbar(shrink=0.75, orientation='horizontal', label=colorbar_label,fontsize=6)

    if nochange_coords is not None:
        lonlist_nochange, latlist_nochange = nochange_coords
        plt.scatter(lonlist_nochange, latlist_nochange, color=marker_color, marker='x', s=10,linewidths=0.5,alpha=0.5)

    if sig_coords is not None:
        lonlist, latlist = sig_coords
        #plt.scatter(lonlist, latlist, color=marker_color, marker=marker_style,
        #            facecolors='none' if marker_style == 'o' else marker_color,
        #            s=marker_size, lw=0.3, alpha=0.25 if marker_style == 'o' else 1)
        
        plt.scatter(lonlist,latlist,marker=marker_style,facecolors='Black',alpha=0.5,s=marker_size,linewidths=0.5)
# --- make the map box (outline) a finer line ---
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)   # try 0.3 or 0.25
        # optional: change colour too
        # ax.spines['geo'].set_edgecolor('black')

    

    
    

    # -------------------------------
    # Axis outline / map border
    # -------------------------------
    #if not show_outline:
        # Hide the cartopy "geo" outline (frame)
    #    ax.outline_patch.set_edgecolor('none')

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    # If user did not pass ticks, default to 20° grid over data/plot range
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())

        lon_labels = []
        for lon in lon_ticks:
            # Convert 0–360 → -180–180 for labelling
            lab_lon = ((lon + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')

        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())

        lat_labels = []
        for lat in lat_ticks:
            if lat < 0:
                lat_labels.append(rf'${abs(int(lat))}^\circ$S')
            elif lat > 0:
                lat_labels.append(rf'${int(lat)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')

        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    ax.tick_params(labelsize=6, width=0.1)
# ---- NEW: panel letter ----
    if panel_label is not None:
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,   # within Nature’s 5–7 pt guidance
            clip_on=False,
        )
    ax.coastlines()
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    ax.set_position([0.12, 0.12, 0.76, 0.76])

        
    #plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', pad_inches=0.0)

    print(f"[INFO] Saved plot: {filename}")

def get_multi_model_data_wintersummer(varname,model,model_list,data_dir,extra_filename='',era_flag=1,scenario='ssp585'):
    if model != 'mmm':
        for i in np.arange(0,len(model_list)):
            if model_list.iloc[i,0]==model:
                model_ind=i
    datain_xr=xr.open_dataset(f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc')
    land_sea_trop=datain_xr['land_sea'].values
    var_wet=datain_xr['var_wet'].values
    var_dry=datain_xr['var_dry'].values
    var_ann=datain_xr['var_ann'].values
    #datain_xr=xr.open_dataset(data_dir+'multi_model/'+varname+'_wintersummer'+extra_filename+'_ts_ssp585.nc')
    datain_xr=xr.open_dataset(f'{data_dir}/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc')
    land_sea_nh=datain_xr['land_sea'].values
    var_calann=datain_xr['var_ann'].values
    var_summer=datain_xr['var_summer'].values
    var_winter=datain_xr['var_winter'].values

    
    
    if model == 'mmm':
        if era_flag == 1:
            var_wet=np.nanmean(var_wet[1:,],axis=0)
            var_dry=np.nanmean(var_dry[1:,],axis=0)
            var_ann=np.nanmean(var_ann[1:,],axis=0)
            var_calann=np.nanmean(var_calann[1:,],axis=0)
            var_summer=np.nanmean(var_summer[1:,],axis=0)
            var_winter=np.nanmean(var_winter[1:,],axis=0)
        else:
            var_wet=np.nanmean(var_wet,axis=0)
            var_dry=np.nanmean(var_dry,axis=0)
            var_ann=np.nanmean(var_ann,axis=0)
            var_calann=np.nanmean(var_calann,axis=0)
            var_summer=np.nanmean(var_summer,axis=0)
            var_winter=np.nanmean(var_winter,axis=0)
            
    else:
        var_wet=var_wet[model_ind,:]
        var_dry=var_dry[model_ind,:]
        var_ann=var_ann[model_ind,:]
        var_calann=var_calann[model_ind,:]
        var_summer=var_summer[model_ind,:]
        var_winter=var_winter[model_ind,:]
    return var_wet, var_dry, var_ann, var_summer,var_calann,var_winter,land_sea_trop,land_sea_nh

def calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold,mmflag=1):
    datain=xr.open_dataset(filein)[varname].values
    model_list=xr.open_dataset(filein)['model'].values
    datain_mmm=np.nanmean(xr.open_dataset(filein)[varname].values[1:,...],axis=0)
    land_sea=xr.open_dataset(filein)['land_sea'].values


    datain_early_mean=np.nanmean(datain[:,startearly:endearly,:,:],axis=1)
    datain_early_std=np.nanstd(datain[:,startearly:endearly,:,:],axis=1)

    datain_late_mean=np.nanmean(datain[:,startlate:endlate,:,:],axis=1)
    datain_late_std=np.nanstd(datain[:,startlate:endlate,:,:],axis=1)

    n1=endearly-startearly
    n2=endlate-startlate

    sp=np.sqrt((((n1-1)*datain_early_std**2)+((n2-1)*datain_late_std**2))/(n1+n2+2))
    t=((datain_late_mean-datain_early_mean)/(sp*np.sqrt(((1/n1) +(1/n2)))))[1:,...]

   
    mmm_rep=np.repeat(np.expand_dims(datain_mmm,axis=0),repeats=len(model_list)-1,axis=0)
    mmm_change=np.nanmean(mmm_rep[:,startlate:endlate,...],axis=1)-np.nanmean(mmm_rep[:,startearly:endearly,...],axis=1)
    model_change=(datain_late_mean-datain_early_mean)[1:,...]

    if mmflag == 1:
        agree=model_change*mmm_change
        agree[(agree > 0)]=1
        agree[(agree <=0)]=0
        total_agree=np.nansum(agree,axis=0)*land_sea

    model_change_sig=copy.deepcopy(model_change)
    model_change_sig[(np.abs(t) < 2)]=0
    model_change_sig[(np.abs(t) > 2)]=1

    if mmflag == 1:
        model_change[~(np.logical_and(model_change_sig == 1,agree==1 ))]=np.nan
    else:
        model_change[~(model_change_sig == 1)]=np.nan
    model_change[(np.isnan(model_change)==False)]=1


    lons=xr.open_dataset(filein)['lon'].values
    lats=xr.open_dataset(filein)['lat'].values

    parameter=100*(np.nansum(model_change,axis=0)/model_change.shape[0])*land_sea
    parameter[(np.isnan(parameter))]=0

    lonlist=[]
    latlist=[]
    for i in np.arange(0,len(lons),2):
        for j in np.arange(0,len(lats),2):
            if parameter[j,i] > threshold:
                lonlist.append(lons[i])
                latlist.append(lats[j])
    return lonlist, latlist

def calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold):
    datain=xr.open_dataset(filein)[varname].values
    model_list=xr.open_dataset(filein)['model'].values
    datain_mmm=np.nanmean(xr.open_dataset(filein)[varname].values[1:,...],axis=0)
    land_sea=xr.open_dataset(filein)['land_sea'].values


    datain_early_mean=np.nanmean(datain[:,startearly:endearly,:,:],axis=1)
    datain_early_std=np.nanstd(datain[:,startearly:endearly,:,:],axis=1)

    datain_late_mean=np.nanmean(datain[:,startlate:endlate,:,:],axis=1)
    datain_late_std=np.nanstd(datain[:,startlate:endlate,:,:],axis=1)

    n1=endearly-startearly
    n2=endlate-startlate

    sp=np.sqrt((((n1-1)*datain_early_std**2)+((n2-1)*datain_late_std**2))/(n1+n2+2))
    
    t=((datain_late_mean-datain_early_mean)/(sp*np.sqrt(((1/n1) +(1/n2)))))[1:,...]

    mmm_rep=np.repeat(np.expand_dims(datain_mmm,axis=0),repeats=len(model_list)-1,axis=0)
    mmm_change=np.nanmean(mmm_rep[:,startlate:endlate,...],axis=1)-np.nanmean(mmm_rep[:,startearly:endearly,...],axis=1)
    model_change=(datain_late_mean-datain_early_mean)[1:,...]

    #agree=model_change*mmm_change
    #agree[(agree > 0)]=1
    #agree[(agree <=0)]=0
    #total_agree=np.nansum(agree,axis=0)*land_sea

    model_change_sig=copy.deepcopy(model_change)
    model_change_sig[(np.abs(t) < 2)]=1
    model_change_sig[(np.abs(t) > 2)]=0

    model_change[~(model_change_sig == 1)]=np.nan
    model_change[(np.isnan(model_change)==False)]=1


    lons=xr.open_dataset(filein)['lon'].values
    lats=xr.open_dataset(filein)['lat'].values

    parameter=100*(np.nansum(model_change,axis=0)/model_change.shape[0])*land_sea
    parameter[(np.isnan(parameter))]=0

    lonlist=[]
    latlist=[]
    for i in np.arange(0,len(lons),2):
        for j in np.arange(0,len(lats),2):
            if parameter[j,i] > threshold:
                lonlist.append(lons[i])
                latlist.append(lats[j])
    return lonlist, latlist

def calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir,model_list_file='/Volumes/Data3/drought_paper_2_data/cmip/model_list_mrsol_only.csv'):
    #datain=xr.open_dataset(filein)[varname].values
    model_list=pds.read_csv(model_list_file,header=None)
    
    
    for i in np.arange(0,len(model_list)):
        if model_list.iloc[i,0]==model:
            model_ind=i
    datain_mmm=xr.open_dataset(filein)[varname].values[model_ind,...]
    land_sea=xr.open_dataset(filein)['land_sea'].values

    datain_early_mean=np.nanmean(datain_mmm[startearly:endearly,:,:],axis=0)
    datain_early_std=np.nanstd(datain_mmm[startearly:endearly,:,:],axis=0)

    datain_late_mean=np.nanmean(datain_mmm[startlate:endlate,:,:],axis=0)
    datain_late_std=np.nanstd(datain_mmm[startlate:endlate,:,:],axis=0)
    model_change=(datain_late_mean-datain_early_mean)
    n1=endearly-startearly
    n2=endlate-startlate

    sp=np.sqrt((((n1-1)*datain_early_std**2)+((n2-1)*datain_late_std**2))/(n1+n2+2))
    t=((datain_late_mean-datain_early_mean)/(sp*np.sqrt(((1/n1) +(1/n2)))))

    model_change_sig=copy.deepcopy(model_change)
    model_change_sig[(np.abs(t) < 2)]=0
    model_change_sig[(np.abs(t) > 2)]=1

    lons=xr.open_dataset(filein)['lon'].values
    lats=xr.open_dataset(filein)['lat'].values


    lonlist=[]
    latlist=[]
    for i in np.arange(0,len(lons),2):
        for j in np.arange(0,len(lats),2):
            if model_change_sig[j,i] == 1 and land_sea[j,i] == 1:
                lonlist.append(lons[i])
                latlist.append(lats[j])
    return lonlist, latlist



def format_title(letter_label, seas, varin, model, startyear_late, endyear_late,antecedent_flag=0,startyear_early=1981,endyear_early=2000):
    """Return a nicely formatted title with capitalised season and human-readable var."""
    # Lookups
    SEASON_LABEL = {
        "djf": "DJF",
        "mam": "MAM",
        "jja": "JJA",
        "son": "SON",
        "wet": "Wet",
        "dry": "Dry",
        "annual": "Annual",
    }

    VAR_LABEL = {
        "pr": "precipitation",
        "mrso": "total column soil moisture",
        "mrsol": "root-zone soil moisture",
        "mrsolcum": "cumulative root zone soil moisture",
        "tas": "2m air temperature",
        "evspsbl": "evapotranspiration",
        "rsds": "shortwave radiation",
        "mrro": "total runoff",
        "hurs": "relative humidity",
    }
    seas_key = (seas or "").lower()
    var_key  = (varin or "").lower()
    season_label = SEASON_LABEL.get(seas_key, seas.capitalize() if seas else "")
    var_label = VAR_LABEL.get(var_key, varin)
    if model == 'mmm':
        model_title='CMIP6'
    else:
        model_title=model
    #if antecedent_flag == 0:
    #    title_out=f"{season_label} season {var_label}\n {model_title} {startyear_late}-{endyear_late} c.f. {startyear_early}-{endyear_early}"
    #if antecedent_flag == 1:
    #    title_out=f"{letter_label}) {season_label} season antecedent soil moisture\n {model_title} {startyear_late}-{endyear_late} c.f. {startyear_early}-{endyear_early}"
    if antecedent_flag == 0:
        title_out=f"{season_label} season {var_label}\n {model_title} {startyear_late}-{endyear_late}"
    if antecedent_flag == 1:
        title_out=f"{letter_label} {season_label} season antecedent soil moisture\n {model_title} {startyear_late}-{endyear_late}"

    return title_out

def plot_gs_antecedent(varin,model,scenario,seas,extra_filename,vmin,vmax,cmap,startyear_early,endyear_early,startyear_late,endyear_late,marker_color='Black',model_list_file='/Volumes/Data3/drought_paper_2_data/cmip/model_list_mrros_only.csv',letter_label='',data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',colorbar_label='% change',percent_flag=1,threshold=67,figsize=(3.44,3.44),panel_label=None,figname='myplot.pdf',colorbar_pad_x=0.45, panel_label_pos=(-0.08, 2),just_left_pad=False):
    
    model_list=pds.read_csv(model_list_file)
    xlim=(-180,180)
    startyear=1940
    
    startearly=startyear_early-startyear
    endearly=endyear_early-startyear

    startlate=startyear_late-startyear
    endlate=endyear_late-startyear
    lon=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['lon'].values
    lat=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['lat'].values
    land_sea=xr.open_dataset(f'{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc')['land_sea'].values
    mask=None
    

    var_wetstart, var_drystart, var_summerstart, var_winterstart, land_sea=get_antecedent_wintersummer(varin,model,data_dir,extra_filename,scenario)
    land_sea_nh=land_sea #legacy reasons
    land_sea_trop=land_sea #legacy reasons
    
    
    if seas=='growing':
        var_trop=var_wetstart
        var_nh=var_summerstart
    if seas=='non_growing':
        var_trop=var_drystart
        var_nh=var_winterstart
        
    #Tropics
    #Do change calculations: significance
    if seas == 'growing':
        varname='var_wetstart'
    if seas == 'non_growing':
        varname='var_drystart'
    
    if model == 'mmm':
        filein=f'{data_dir}/multi_model/{varin}_startend_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        nochange_coords=calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
    else:
        filein=f'{data_dir}/multi_model/{varin}_startend_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir,model_list_file)
        nochange_coords=None
    
    if percent_flag == 1:
        var_trop_change=100*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))/np.nanmean(var_trop[startearly:endearly,:,:],axis=0)
    else:
        var_trop_change=land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))

    if varin == 'pr':
        tmp=xr.open_dataset(f'{data_dir}/multi_model/startend{extra_filename}_ts_{scenario}.nc')
        seas_length=5*(tmp['end_wet'].values-tmp['start_wet'].values)
        seas_length_early=np.nanmean(seas_length[1:,startearly:endearly,:,:],axis=(0,1))
        seas_length_late=np.nanmean(seas_length[1:,startlate:endlate,:,:],axis=(0,1))
        if percent_flag == 1:
            var_trop_change=100*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)-np.nanmean(var_trop[startearly:endearly,:,:],axis=0))/np.nanmean(var_trop[startearly:endearly,:,:],axis=0)
        else:
            var_trop_change=86400*land_sea_trop*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)*seas_length_late-np.nanmean(var_trop[startearly:endearly,:,:],axis=0)*seas_length_early)

    #Tropics
    title=None
    ylim=(-40,40)
    lon_ticks = np.arange(-120, 121, 60)
    lat_ticks = np.arange(-30, 31, 30)

    plot_variable_change(
        var_trop_change, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask,
        sig_coords, nochange_coords, colorbar_label=colorbar_label,   # <- no bar
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp1.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0], 0),
        figsize=figsize,
        just_left_pad=just_left_pad
    )
    
    #Extra-tropics
    ylim=(40,70)
    #title=f'{letter_label}) {seas} season {varin} change {model}\n {startyear_late}-{endyear_late}'
    title = format_title(letter_label, seas, varin, model, startyear_late, endyear_late,antecedent_flag=1)
    colorbar_label=None
    
    if seas == 'growing':
        varname='var_summer'
    if seas == 'non_growing':
        varname='var_winter'
    
    if model == 'mmm':
        filein=f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        nochange_coords=calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
    else:
        filein=f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        sig_coords=calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir,model_list_file)
    
    
    if percent_flag == 1:
        var_nh_change=100*land_sea_nh*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))/np.nanmean(var_nh[startearly:endearly,:,:],axis=0)
    else:
        var_nh_change=land_sea_nh*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))

    if varin == 'pr':
        tmp=xr.open_dataset(f'{data_dir}/multi_model/startend{extra_filename}_ts_{scenario}.nc')
        if seas == 'growing':
            seas_length=5*5 #5 months of 5 pentads May-September
        if seas == 'non_growing':
            seas_length=7*5 #7 months of 5 pentads October-April
            
        
        
        if percent_flag == 1:
            var_nh_change=100*land_sea_nh*seas_length*(np.nanmean(var_nh[startlate:endlate,:,:],axis=0)-np.nanmean(var_nh[startearly:endearly,:,:],axis=0))/np.nanmean(var_nh[startearly:endearly,:,:],axis=0)
        else:
            var_trop_change=86400*land_sea_nh*(np.nanmean(var_trop[startlate:endlate,:,:],axis=0)*seas_length-np.nanmean(var_trop[startearly:endearly,:,:],axis=0)*seas_length)
    
    lon_ticks = np.arange(-180, 181, 60)   # e.g. every 60°
    lat_ticks = np.arange(60, 71, 15)      # 40N to 90N every 10°

    plot_variable_change(
        var_nh_change, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask,
        sig_coords, nochange_coords, colorbar_label=None,   # <- bar appears
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp2.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=False,
        panel_label=panel_label,
        panel_label_pos=panel_label_pos,
        figsize=figsize,
        just_left_pad=just_left_pad
    )
    
    vstack_pdfs(["tmp2.pdf", "tmp1.pdf"], figname, gap_points=0)
def get_antecedent_wintersummer(varin,model,data_dir,extra_filename='',scenario='ssp585'):
    model_list=pds.read_csv(data_dir+'model_list_mrsol_only.csv',header=None)
    if model != 'mmm':
        for i in np.arange(0,len(model_list)):
            if model_list.iloc[i,0]==model:
                model_ind=i
    sm_summer_start=xr.open_dataset(f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc')['var_summerstart'].values
    sm_wet_start=xr.open_dataset(f'{data_dir}/multi_model/{varin}_startend_{extra_filename}files_ts_{scenario}.nc')['var_wetstart'].values
    sm_dry_start=xr.open_dataset(f'{data_dir}/multi_model/{varin}_startend_{extra_filename}files_ts_{scenario}.nc')['var_drystart'].values
    sm_winter_start=xr.open_dataset(f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc')['var_winterstart'].values
    land_sea=xr.open_dataset(f'{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc')['land_sea'].values
    
    if model == 'mmm':
        var_start_wet=np.nanmean(sm_wet_start[1:,],axis=0)
        var_start_dry=np.nanmean(sm_dry_start[1:,],axis=0)
        var_start_summer=np.nanmean(sm_summer_start[1:,],axis=0)
        var_start_winter=np.nanmean(sm_winter_start[1:,],axis=0)
    else:
        var_start_wet=sm_wet_start[model_ind,:]
        var_start_dry=sm_dry_start[model_ind,:]
        var_start_summer=sm_summer_start[model_ind,:]
        var_start_winter=sm_winter_start[model_ind,:]
    return var_start_wet, var_start_dry, var_start_summer, var_start_winter, land_sea

def detrend_da(da, dim='time'):
    """Apply linear detrending to a DataArray along a given dimension, ignoring NaNs."""
    def detrend_1d(y):
        x = np.arange(len(y))
        mask = ~np.isnan(y)
        if mask.sum() < 2:
            return y
        slope, intercept, *_ = linregress(x[mask], y[mask])
        return y - (slope * x + intercept)

    return xr.apply_ufunc(
        detrend_1d,
        da.transpose(..., dim),
        input_core_dims=[[dim]],
        output_core_dims=[[dim]],
        vectorize=True,
        dask='parallelized',
        output_dtypes=[da.dtype]
    ).transpose(*da.dims)

def select_by_index(data, idx):
    """Select values from the first axis using a 2D index array."""
    return np.take_along_axis(data, idx[None, ...], axis=0)[0]

def add_srx_boundaries(ax, shapefile_path, lat_threshold=30, lat_max_threshold=90):
    regions = gpd.read_file(shapefile_path)
    tmp = regions[regions.geometry.centroid.y >= lat_threshold]
    regions_north = tmp[tmp.geometry.centroid.y <= lat_max_threshold]
    regions_north.boundary.plot(ax=ax, transform=ccrs.PlateCarree(), edgecolor='black', linewidth=0.8, alpha=0.6)
    for _, row in regions_north.iterrows():
        if pd.notnull(row['Acronym']):
            centroid = row.geometry.centroid
            ax.text(centroid.x, centroid.y, row['Acronym'], fontsize=8, ha='center', color='black', weight='bold')

def save_and_format_figure(figname):
    os.system(f'mogrify -trim -border 15x15 -bordercolor white {figname}')

# --- Analysis Functions ---
def dominant_season_mmm(sm_cum_xr, sm_wintersummer_xr, detrend_flag=0, mmm_flag=0, model_ind=None, startyear=1940, endyear=2090):
    """Calculate dominant season and correlation maps for a given model or ensemble mean."""
    if mmm_flag == 1:
        sm_cum_xr = sm_cum_xr.isel(model=slice(1, None)).mean(dim='model').sel(time=slice(startyear, endyear))
        sm_wintersummer_xr = sm_wintersummer_xr.isel(model=slice(1, None)).mean(dim='model').sel(time=slice(startyear, endyear))
    else:
        sm_cum_xr = sm_cum_xr.isel(model=model_ind).sel(time=slice(startyear, endyear))
        sm_wintersummer_xr = sm_wintersummer_xr.isel(model=model_ind).sel(time=slice(startyear, endyear))

    sm_summer = sm_wintersummer_xr['var_summer']
    sm_mam = sm_cum_xr['var_mam']
    sm_jja = sm_cum_xr['var_jja']
    sm_son = sm_cum_xr['var_son'].isel(time=slice(0, -1)).drop_vars('time')
    sm_djf = sm_cum_xr['var_djf'].isel(time=slice(0, -1)).drop_vars('time')
    sm_summer_shifted = sm_summer.isel(time=slice(1, None)).drop_vars('time')
    land_sea=sm_cum_xr['land_sea']
    lons=sm_cum_xr['lon'].values
    lats=sm_cum_xr['lat'].values

    if detrend_flag:
        sm_mam = detrend_da(sm_mam)
        sm_jja = detrend_da(sm_jja)
        sm_son = detrend_da(sm_son)
        sm_djf = detrend_da(sm_djf)
        sm_summer = detrend_da(sm_summer)
        sm_summer_shifted = detrend_da(sm_summer_shifted)

    def corr(x, y):
        return xr.corr(x, y, dim='time')

    land_sea = sm_cum_xr['land_sea']
    corr_maps = [
        correlation_map_xarray(sm_summer, sm_mam, '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag),
        correlation_map_xarray(sm_summer, sm_jja, '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag),
        correlation_map_xarray(sm_summer_shifted, sm_son, '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag),
        correlation_map_xarray(sm_summer_shifted, sm_djf, '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag)
    ]
    all_corrs = xr.concat(corr_maps, dim='season')
    #all_corrs = all_corrs.assign_coords(season=('season', ['mam', 'jja', 'son', 'djf']))
    all_corrs = all_corrs.assign_coords(season=('season', ['djf', 'mam', 'jja', 'son']))

    all_corrs_safe = all_corrs.fillna(-999)
    season_index = all_corrs_safe.argmax(dim='season')
    season_index = season_index.where(~all_corrs.isnull().all(dim='season')).where(land_sea)

    max_corr = xr.apply_ufunc(
        select_by_index, all_corrs.values, season_index.astype(int).values,
        input_core_dims=[['season', 'lat', 'lon'], ['lat', 'lon']],
        output_core_dims=[['lat', 'lon']], vectorize=True,
        dask='parallelized', output_dtypes=[float]
    )
    max_corr = xr.DataArray(max_corr, coords=season_index.coords, dims=season_index.dims)

    return xr.Dataset({
        "dominant_season": season_index.astype(int),
        "correlation": max_corr,
        "correlations_all_seasons": all_corrs,
        "land_sea":land_sea
    })

def ensemble_dominant_season(sm_cum_xr, sm_wintersummer_xr, detrend_flag=0):
    """Compute dominant season dataset for each model in the ensemble."""
    model_indices = range(1, sm_cum_xr.sizes['model'])
    ds_list = []

    for m in model_indices:
        print(f"Processing model {m}/{len(model_indices)}")
        ds = dominant_season_mmm(sm_cum_xr, sm_wintersummer_xr, detrend_flag=detrend_flag, mmm_flag=0, model_ind=m)
        ds = ds.expand_dims(model=[m])
        ds_list.append(ds)

    ds_ensemble = xr.concat(ds_list, dim='model')
    if 'model' in sm_cum_xr.coords:
        ds_ensemble['model'] = sm_cum_xr['model'].isel(model=slice(1, None))
    ds_ensemble['land_sea'] = sm_cum_xr['land_sea']
    return ds_ensemble
def plot_modal_dominant_season(ds_ensemble, figname, fs=18,
                               title='Season with Maximum Correlation to Growing Season Soil Moisture',
                               era5=False,    lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    ):
    """
    Plot the modal dominant season across models with a discrete colormap
    and correctly labelled colorbar ticks.
    """

    # Categories and discrete colormap
    season_names = ['MAM', 'JJA', 'SON', 'DJF']
    cmap = ListedColormap(['orange', 'red', 'violet', 'purple'])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]       # bins for 0,1,2,3
    norm = BoundaryNorm(bounds, cmap.N)

    # Extract data
    season_stack = ds_ensemble['dominant_season']  # (model, lat, lon)
    lon = ds_ensemble['lon'].values
    lat = ds_ensemble['lat'].values

    # Modal season and agreement counts (ignore NaNs across model axis)
    season_mode, counts = stats.mode(season_stack.values, axis=0, nan_policy='omit')
    season_mode = season_mode.squeeze().astype(float)   # keep NaNs
    counts = counts.squeeze()

    # If codes are 1–4, shift to 0–3
    with np.errstate(all='ignore'):
        mn = np.nanmin(season_mode)
        mx = np.nanmax(season_mode)
    if np.isfinite(mn) and np.isfinite(mx) and (mn >= 1) and (mx <= 4):
        season_mode = season_mode - 1

    # Land-sea mask (True where land)
    land_sea = ds_ensemble['land_sea']
    if 'model' in land_sea.dims:
        land_sea = land_sea.isel(model=0)
    land_sea_bool = xr.where(land_sea.notnull(), True, False)

    # Mask oceans and latitude < 40N
    season_mode = np.where(land_sea_bool, season_mode, np.nan)
    season_mode_da = xr.DataArray(season_mode, coords={'lat': ds_ensemble.lat, 'lon': ds_ensemble.lon},
                                  dims=('lat', 'lon')).where(ds_ensemble['lat'] >= 40)

    # Figure / map
    fig, ax = plt.subplots(figsize=figsize, dpi=300, subplot_kw={'projection': ccrs.PlateCarree()})
    ax.set_extent([-180, 180, 40, 90], crs=ccrs.PlateCarree())

    # Background
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor='black', alpha=0.5)

    # Main plot (discrete norm ensures exact mapping of 0,1,2,3 to colors)
    mesh = ax.pcolormesh(lon, lat, season_mode_da, cmap=cmap, norm=norm,
                         shading='auto', transform=ccrs.PlateCarree(), alpha=0.5)

    # SRX region outlines and labels
    regions = gpd.read_file("/Users/emily/eggbox/new_documents/drought_paper_2/srx/srx_regions_annotated.shp")
    regions_north = regions[regions.geometry.centroid.y >= 40]
    regions_north.boundary.plot(ax=ax, transform=ccrs.PlateCarree(),
                                edgecolor='black', linewidth=0.8, alpha=0.6)
    for _, row in regions_north.iterrows():
        if pd.notnull(row.get('Acronym')):
            centroid = row.geometry.centroid
            ax.text(centroid.x, centroid.y, row['Acronym'], fontsize=5,
                    ha='center', color='black' )

    # Agreement markers (e.g., > 2/3 of models)
    if era5 == 0:
        '''
        agreement_mask = (counts >= 11) & np.isfinite(season_mode)
        lon2d, lat2d = np.meshgrid(lon, lat)
        combined_mask = agreement_mask & land_sea_bool.values
        combined_mask = combined_mask[np.arange(0,len(combined_mask),2)]
        ax.scatter(lon2d[combined_mask], lat2d[combined_mask],
                   s=5, facecolors='black', edgecolors=None,
                   linewidths=1.2, transform=ccrs.PlateCarree(),
                   zorder=3, alpha=0.5)
        '''
        agreement_mask = (counts >= 11) & np.isfinite(season_mode)     # shape: (lat, lon)
        combined_mask  = agreement_mask & land_sea_bool.values         # same shape

        # Downsample the mask in both dimensions
        stride = 2
        mask_thin = combined_mask.copy()
        mask_thin[:] = False
        mask_thin[::stride, ::stride] = combined_mask[::stride, ::stride]

        # Build 2-D lon/lat that match your data ordering
        lon2d, lat2d = np.meshgrid(lon, lat)  # shape: (lat, lon)

        ax.scatter(
            lon2d[mask_thin], lat2d[mask_thin],
            s=1.5, facecolors='black', edgecolors='none',
            linewidths=0.5, transform=ccrs.PlateCarree(),
            zorder=3, alpha=0.5
        )

    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    # Title first
    ax.set_title(title, fontsize=fs)

    # Fix the axes position *before* adding the colourbar
    #ax.set_position([0.12, 0.20, 0.76, 0.70])
    # (I nudged bottom up a bit from 0.12→0.20 to leave room for the bar;
    #  tweak if you want more/less map vs bar space)
    
    ax.set_position([0.12, 0.25, 0.76, 0.50])

    # Invisible anchors for consistent width across panels
    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    # --- Discrete colorbar UNDER the map ---
    cbar = fig.colorbar(
        mesh,
        ax=ax,
        orientation='horizontal',
        pad=0.06,      # distance between map and bar
        fraction=0.03, # thickness of the bar
        ticks=[0, 1, 2, 3],
    )
    cbar.ax.set_xticklabels(season_names, fontsize=6)
    cbar.set_label('Modal Dominant Season', fontsize=6)

    fig.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)






def plot_corr_with_dominant_season(dominant_season_ds, season=None,
    plot_dominant_corr_flag=0, figname='myplot.png', title=None,lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    fs=6,
    ):
    """Plot the correlation (or variance explained) between seasonal and growing season soil moisture."""
    
    if title == None:
        title=f"Variance Explained of Growing Season Soil Moisture\nby {season.upper()} Cumulated Soil Moisture"
    
    if 'model' in dominant_season_ds.dims:
        dominant_season_ds = dominant_season_ds.mean(dim='model')

    if plot_dominant_corr_flag:
        r = dominant_season_ds['correlation']
        season = 'dominant season'
    else:
        r = dominant_season_ds['correlations_all_seasons'].sel(season=season)

    signed_r2 = np.sign(r) * (r ** 2) * 100
    signed_r2 = signed_r2.where(signed_r2 >= 0)
    signed_r2_north = signed_r2.sel(lat=slice(40, 90))
    
    

    cmap = cm.get_cmap('YlOrRd').copy()
    cmap.set_bad(color='lightgrey')

    fig, ax = plt.subplots(figsize=figsize, dpi=300, subplot_kw={'projection': ccrs.PlateCarree()})
    lon2d, lat2d = np.meshgrid(signed_r2_north['lon'], signed_r2_north['lat'])
    mesh = ax.pcolormesh(lon2d, lat2d, signed_r2_north.values, cmap=cmap, vmin=0, vmax=50, shading='auto', transform=ccrs.PlateCarree())

    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    # Title first
    ax.set_title(title, fontsize=fs)

    # Fix the axes position *before* adding the colourbar
    #ax.set_position([0.12, 0.20, 0.76, 0.70])
    # (I nudged bottom up a bit from 0.12→0.20 to leave room for the bar;
    #  tweak if you want more/less map vs bar space)
    
    ax.set_position([0.12, 0.25, 0.76, 0.50])
    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)


    cbar = fig.colorbar(
    mesh,
    ax=ax,
    orientation='horizontal',
    pad=0.06,      # distance between map and bar
    fraction=0.03 # thickness of the bar
    )
    cbar.set_label('Variance Explained (%)', fontsize=6)
    cbar.ax.tick_params(labelsize=6)

    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor='black', alpha=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    #add_srx_boundaries(ax, "/Users/emily/eggbox/new_documents/drought_paper_2/srx/srx_regions_annotated.shp", lat_threshold=40)
    regions = gpd.read_file("/Users/emily/eggbox/new_documents/drought_paper_2/srx/srx_regions_annotated.shp")
    regions_north = regions[regions.geometry.centroid.y >= 40]
    regions_north.boundary.plot(ax=ax, transform=ccrs.PlateCarree(),
                                edgecolor='black', linewidth=0.8, alpha=0.6)
    for _, row in regions_north.iterrows():
        if pd.notnull(row.get('Acronym')):
            centroid = row.geometry.centroid
            ax.text(centroid.x, centroid.y, row['Acronym'], fontsize=5,
                    ha='center', color='black' )
    ax.set_title(title, fontsize=6)
    ax.set_ylim(40, 90)

    fig.savefig(figname, dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)


def run_and_plot_all(data_dir, source='mmm', detrend=False, model_ind=None, title_varexplained='',title_season='',startyear=1940,endyear=2090, extra_filename='mrsol',scenario='ssp585',    lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44)):
    """
    Run the full analysis and plotting workflow for a specified data source.

    Parameters:
    - data_dir: Path to the directory containing the NetCDF files.
    - source: 'mmm' (multi-model mean), 'era5' (reanalysis), or 'individual' (one model).
    - detrend: Whether to detrend the time series before correlation analysis.
    - model_ind: Index of model to use if source='individual'.
    """
    # Load data
    sm_cum_xr = xr.open_dataset(f'{data_dir}/multi_model/mrsolcum_allcalseas_{extra_filename}files_ts_{scenario}.nc')
    sm_wintersummer_xr=xr.open_dataset(f'{data_dir}/multi_model/mrsol_wintersummer_{extra_filename}files_ts_{scenario}.nc')
    #sm_wintersummer_xr = xr.open_dataset(data_dir + 'multi_model/mrso_wintersummer_mrrosfiles_ts_ssp585.nc')

    detrend_flag = int(detrend)
    suffix = 'detrended' if detrend_flag else 'not_detrended'

    if source == 'era5':
        label = 'era5'
        startyear=2000
        endyear=2020
        ds = dominant_season_mmm(sm_cum_xr, sm_wintersummer_xr,detrend_flag=detrend_flag, mmm_flag=0,model_ind=0, startyear=startyear, endyear=endyear)
        figname_var=f"varexplained_{suffix}_{label}_{startyear}{endyear}_revised.pdf"
        figname_seas=f"dominantseas_{suffix}_{label}_{startyear}{endyear}_revised.pdf"
        
        # Only plot maps from this single dataset
        plot_corr_with_dominant_season(ds, plot_dominant_corr_flag=1, figname=figname_var,title=title_varexplained,lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=show_lon_labels,
            show_lat_labels=show_lat_labels,
            show_outline=show_outline,
            panel_label=panel_label[1],
            panel_label_pos=panel_label_pos,
            figsize=figsize,
            fs=6)
        #for season in ['mam', 'jja', 'son', 'djf']:
        #    plot_corr_with_dominant_season(ds, season=season, plot_dominant_corr_flag=0, figname=f"varexplained_{suffix}_{label}_{season}_{startyear}{endyear}_revised.png",title=title_varexplained)

        plot_modal_dominant_season(ds.expand_dims(model=[0]), figname=figname_seas,era5=True,title=title_season,lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=show_lon_labels,
            show_lat_labels=show_lat_labels,
            show_outline=show_outline,
            panel_label=panel_label[0],
            panel_label_pos=panel_label_pos,
            figsize=figsize,
            fs=6)

    elif source == 'mmm':
        label = 'mmm'
        ds = dominant_season_mmm(sm_cum_xr, sm_wintersummer_xr,detrend_flag=detrend_flag, mmm_flag=1,startyear=startyear, endyear=endyear)
        ens_ds = ensemble_dominant_season(sm_cum_xr, sm_wintersummer_xr, detrend_flag=detrend_flag)
        figname_var=f"varexplained_{suffix}_{label}_{startyear}{endyear}.pdf"
        figname_seas=f"dominantseas_{suffix}_{label}_{startyear}{endyear}.pdf"
        plot_modal_dominant_season(ens_ds, figname_seas,title=title_season,lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=show_lon_labels,
            show_lat_labels=show_lat_labels,
            show_outline=show_outline,
            panel_label=panel_label[0],
            panel_label_pos=panel_label_pos,
            figsize=figsize,
            fs=6)
        plot_corr_with_dominant_season(ds, plot_dominant_corr_flag=1, figname=figname_var,title=title_varexplained,lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=show_lon_labels,
            show_lat_labels=show_lat_labels,
            show_outline=show_outline,
            panel_label=panel_label[1],
            panel_label_pos=panel_label_pos,
            figsize=figsize,
            fs=6)
        #Commenting out for now as we are not using these figures
        #for season in ['mam', 'jja', 'son', 'djf']:
        #    plot_corr_with_dominant_season(ds, season=season, plot_dominant_corr_flag=0, figname=f"varexplained_{suffix}_{label}_{season}_{startyear}{endyear}.png",title=title_varexplained)
    #To be updated.
    elif source == 'individual':
        if model_ind is None:
            raise ValueError("For source='individual', a model_ind must be provided.")

        label = f"model{model_ind}"
        ds = dominant_season_mmm(sm_cum_xr, sm_wintersummer_xr,detrend_flag=detrend_flag, mmm_flag=0, model_ind=model_ind)

        plot_corr_with_dominant_season(ds, plot_dominant_corr_flag=1, figname=f"varexplained_{suffix}_{label}_{startyear}{endyear}.png",title=title_varexplained)
        for season in ['mam', 'jja', 'son', 'djf']:
            plot_corr_with_dominant_season(ds, season=season, plot_dominant_corr_flag=0, figname=f"varexplained_{suffix}_{label}_{season}_{startyear}{endyear}.png",title=title_varexplained)

        plot_modal_dominant_season(ds.expand_dims(model=[model_ind]), f"dominantseas_{suffix}_{label}_{startyear}{endyear}.png",title=title_season)

    else:
        raise ValueError("source must be one of: 'mmm', 'era5', 'individual'")
    return figname_var, figname_seas

def correlation_map_xarray(var1,var2,title,figname,land_sea,lons,lats,figflag=0,detrend_flag=0):
    if detrend_flag == 1:
    # Detrend both input arrays before computing correlation
        var1 = detrend_da(var1)
        var2 = detrend_da(var2)
    
    
    correlation_out=xs.pearson_r(var1, var2, dim='time')
    
    
    #correlation_out=np.nan*np.ones((var1.shape[1],var1.shape[2]))
    #for i in np.arange(0,var1.shape[1]):
    #    for j in np.arange(0,var1.shape[2]):
    #        ts_var1=var1[:,i,j]
    #        ts_var2=var2[:,i,j]
    #        if np.isnan(np.nansum(ts_var1*ts_var2)) == False:
    #            bad = ~np.logical_or(np.isnan(ts_var1), np.isnan(ts_var2))

    #            ts_var1=np.compress(bad, ts_var1)  # array([  5.,   1.,   6.,  10.,   1.,   1.])
    #            ts_var2=np.compress(bad, ts_var2)  # array([ 4.,  4.,  5.,  6.,  1.,  8.])
    #            if detrend_flag == 1:
    #           ts_var1=detrend(ts_var1)
    #               ts_var2=detrend(ts_var2)
    #
    #            if len(ts_var1 > 10):
    #                correlation_out[i,j]=pearsonr(ts_var1,ts_var2)[0]
    #            else:
    #                correlation_out[i,j]=np.nan

    correlation_out=correlation_out*land_sea
    
    if figflag != 0:
        correlation_out_plot=correlation_out.values
        from cartopy import config
        import cartopy.crs as ccrs
        plt.clf()
        fig = plt.figure(figsize=(5,3),dpi=300)
        ax = plt.axes(projection=ccrs.PlateCarree())
        plt.title(title)
        plt.pcolormesh(lons,lats,correlation_out_plot,cmap='seismic',vmin=-1,vmax=1)
        plt.colorbar(shrink=0.75,orientation='horizontal')
        ax.coastlines()
        plt.savefig(figname)
    return correlation_out

# ======= Annual-only drought analysis (threshold-capable) =======

import os
import numpy as np
import xarray as xr
import pandas as pds
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature


# -------------------- YEAR-LEVEL circular shift p-values --------------------

def year_cshift_pvalue_for_change_old(annual_stack, nE, nL, n_perm=2000, seed=None):
    """
    Nonparametric test for change = mean(L) - mean(E) on *annual* series.
    Preserves interannual dependence exactly by rotating the Ny-year series.

    annual_stack : (Ny, Y, X) float   (already annual)
    nE, nL       : ints, number of years in early and late windows
    returns      : pmap (Y, X)
    """
    rng = np.random.default_rng(seed)
    Ny, Y, X = annual_stack.shape
    if nE + nL > Ny:
        raise ValueError("nE + nL exceeds length of annual series")

    early = np.nanmean(annual_stack[:nE, ...], axis=0)
    late  = np.nanmean(annual_stack[nE:nE+nL, ...], axis=0)
    obs_abs = np.abs(late - early)

    exceed = np.zeros((Y, X), dtype=np.int32)
    for _ in range(n_perm):
        k = int(rng.integers(1, Ny))  # rotate by 1..Ny-1 (exclude 0)
        rot = np.roll(annual_stack, shift=k, axis=0)
        e = np.nanmean(rot[:nE, ...], axis=0)
        l = np.nanmean(rot[nE:nE+nL, ...], axis=0)
        exceed += (np.abs(l - e) >= obs_abs).astype(np.int32)

    pmap = (exceed.astype(float) + 1.0) / (n_perm + 1.0)
    pmap[~np.isfinite(obs_abs)] = np.nan
    return pmap

import numpy as np

import numpy as np
import xarray as xr
import pandas as pds

def year_cshift_pvalue_for_change(
    annual_stack,         # (Ny, Y, X) annual metric (counts, z, etc.)
    early_idx,            # 1D int array: indices of early years (e.g., np.arange(se0, ee0))
    late_idx,             # 1D int array: indices of late  years (e.g., np.arange(sl0, el0))
    n_perm=None,          # None → all Ny-1 rotations; else number of random rotations
    seed=None
):
    """
    Nonparametric rotation (circular-shift) test for Δ = mean(late) - mean(early).
    Rotates *indices* so the windows move together; preserves interannual dependence.
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(annual_stack)
    Ny, Y, X = A.shape

    early_idx = np.asarray(early_idx, dtype=int)
    late_idx  = np.asarray(late_idx,  dtype=int)
    nE, nL    = early_idx.size, late_idx.size
    if nE == 0 or nL == 0:
        raise ValueError("early_idx and late_idx must be non-empty.")
    if np.any(early_idx < 0) or np.any(late_idx < 0) or np.any(early_idx >= Ny) or np.any(late_idx >= Ny):
        raise ValueError("Indices out of bounds for annual_stack.")

    E_obs = np.nanmean(A[early_idx, ...], axis=0)  # (Y,X)
    L_obs = np.nanmean(A[late_idx,  ...], axis=0)
    obs_abs = np.abs(L_obs - E_obs)

    # choose shifts
    if n_perm is None or n_perm >= (Ny - 1):
        shifts = np.arange(1, Ny, dtype=int)           # all unique (exclude 0)
    else:
        shifts = rng.integers(1, Ny, size=int(n_perm), endpoint=False)

    exceed = np.zeros((Y, X), dtype=np.int32)
    for k in shifts:
        e_k = (early_idx + k) % Ny
        l_k = (late_idx  + k) % Ny
        E_k = np.nanmean(A[e_k, ...], axis=0)
        L_k = np.nanmean(A[l_k, ...], axis=0)
        exceed += (np.abs(L_k - E_k) >= obs_abs).astype(np.int32)

    pmap = (exceed.astype(float) + 1.0) / (len(shifts) + 1.0)  # +1 smoothing
    pmap[~np.isfinite(obs_abs)] = np.nan
    return pmap


# -------------------- Per-model (ANNUAL ONLY) --------------------

import numpy as np
import xarray as xr


def compute_for_one_model_annual_whiteplot(
    filein,
    idx1based,                  # model index in NetCDF (1-based)
    startearly, endearly,       # early slice [se:ee)
    startlate,  endlate,        # late  slice [sl:el)
    field_name,                 # 'var_wet' or 'var_summer'
    n_perm=1000,
    seed=0,
    drier_when='lower',         # interpretation of “drier”: 'lower' or 'higher'
    annual_mode='value',        # 'value' | 'years_below' | 'sum_below'
    threshold=None              # used if annual_mode != 'value'
):
    """
    Returns:
      early_mean (Y,X), late_mean (Y,X), change (late-early) (Y,X),
      percent_change (Y,X), pmap (Y,X) from rotation test.
    Assumes the NetCDF has a single annual value per year for `field_name`.
    """
    ds  = xr.open_dataset(filein).sel(model=idx1based)
    arr = np.asarray(ds[field_name].values)     # (T, Y, X) annual
    land_sea = np.asarray(ds['land_sea'].values) if 'land_sea' in ds else None
    ds.close()

    # build annual series according to mode
    A = arr.copy()  # (T,Y,X)

    if annual_mode == 'value':
        annual_stack = A
    elif annual_mode == 'years_below':
        if threshold is None:
            raise ValueError("threshold must be provided when annual_mode='years_below'.")
        if drier_when == 'lower':
            annual_stack = (A <= threshold).astype(float)  # 1 if drought year
        else:
            annual_stack = (A >= threshold).astype(float)
    elif annual_mode == 'sum_below':
        if threshold is None:
            raise ValueError("threshold must be provided when annual_mode='sum_below'.")
        if drier_when == 'lower':
            annual_stack = np.sum(A <= threshold, axis=0)  # NOTE: if A has one value/year this == years_below
        else:
            annual_stack = np.sum(A >= threshold, axis=0)
        # ensure shape (T,Y,X) if needed
        if annual_stack.ndim == 2:
            raise ValueError("sum_below requires an intra-year dimension; use 'years_below' for 1 value/year.")
    else:
        raise ValueError("annual_mode must be one of {'value','years_below','sum_below'}")

    T = annual_stack.shape[0]
    early_idx = np.arange(startearly, endearly, dtype=int)
    late_idx  = np.arange(startlate,  endlate,  dtype=int)

    # observed stats
    E = np.nanmean(annual_stack[early_idx, ...], axis=0)
    L = np.nanmean(annual_stack[late_idx,  ...], axis=0)
    change = L - E

    # percent change: use |E| in denominator to avoid sign issues
    with np.errstate(divide='ignore', invalid='ignore'):
        pc = 100.0 * (L - E) / np.abs(E)
    pc[~np.isfinite(pc)] = np.nan

    # p-values via rotation test
    pmap = year_cshift_pvalue_for_change(
        annual_stack=annual_stack,
        early_idx=early_idx,
        late_idx=late_idx,
        n_perm=min(n_perm, T-1),
        seed=seed
    )

    # mask seas with land_sea if present
    if land_sea is not None:
        mask = ~(np.isfinite(land_sea) & (land_sea == 1))
        E[mask] = np.nan; L[mask] = np.nan; change[mask] = np.nan; pc[mask] = np.nan; pmap[mask] = np.nan

    return E, L, change, pc, pmap


def compute_for_one_model_annual_old(
    filein,
    idx1based,
    startearly, endearly, startlate, endlate,
    field_name='var_wet',
    n_perm=2000,
    seed=0,
    drier_when='lower',         # 'lower' for soil moisture (lower = drier); 'higher' if higher = drier
    annual_mode='value',        # 'value' | 'years_below' | 'sum_below'
    threshold=None,             # used when annual_mode != 'value' (in σ units after standardization)
    drought_positive=True       # True => more drought plotted as positive (brown)
):
    """
    Annual-only per-model computation WITH z-score standardization relative to the early period.

    Steps
    -----
    1) Read annual field (Ny, Y, X), mask ocean to NaN (uses 'land_sea' if present).
    2) Compute early-period mean μ_e and std σ_e per grid cell (ignoring NaNs).
    3) Standardize entire annual series: z = (x - μ_e) / σ_e.
       (If σ_e==0 or NaN, that cell becomes NaN everywhere to avoid inf/NaN issues.)
    4) Apply chosen annual metric on the z-series:
         - annual_mode='value'       : compare mean z across periods.
         - annual_mode='years_below' : count years with z meeting drought condition
                                       (<= threshold if drier_when='lower', else >=).
         - annual_mode='sum_below'   : sum z for years meeting that condition.
    5) Percent change:
         - For thresholded modes, use bounded symmetric % in [-100,100]:
             %Δ = ±100 * (late - early) / max(|early|, |late|)
           sign chosen so that "more drought" is positive if drought_positive=True.
         - For 'value', compute % of mean z (less interpretable, but consistent with sign conventions).
    6) Significance: year-level circular shift on the z-series over the combined window:
         p = P(|Δ*| >= |Δ_obs|).

    Returns
    -------
    early, late, change, percent_change, pmap  (all (Y,X) arrays)

    Notes
    -----
    - Requires a helper: year_cshift_pvalue_for_change(annual_stack, nE, nL, n_perm=..., seed=...),
      which operates along the first (year) axis of the provided stack.
    - `threshold` is interpreted in σ units because we standardize to z-scores first.
    """
    # Open and select the model (1-based index in the file)
    ds = xr.open_dataset(filein).sel(model=idx1based)

    # Read the annual variable into (Ny, Y, X) array
    arr = np.asarray(ds[field_name]).astype(float)

    # Land/sea mask → set sea to NaN
    if 'land_sea' in ds:
        land_mask_2d = np.isfinite(np.asarray(ds['land_sea']))
        arr = np.where(land_mask_2d[None, ...], arr, np.nan)

    # Slices (indices are year offsets relative to datastart)
    aE = arr[startearly:endearly, ...]   # early window
    aL = arr[startlate:endlate,   ...]   # late  window

    # ---- Standardize relative to EARLY period: z = (x - μ_e) / σ_e ----
    mu_e  = np.nanmean(aE, axis=0)                        # (Y, X)
    sig_e = np.nanstd(aE, axis=0, ddof=1)                 # sample std
    tiny = 1e-12
    sig_e_safe = np.where((np.isfinite(sig_e)) & (sig_e > tiny), sig_e, np.nan)

    # z-scores for the full annual series
    arr_z = (arr - mu_e[None, ...]) / sig_e_safe[None, ...]   # (Ny, Y, X)
    # Windowed z-series
    zE = arr_z[startearly:endearly, ...]
    zL = arr_z[startlate:endlate,   ...]
    nE = endearly - startearly
    nL = endlate   - startlate

    # ---- Metric on z-scores ----
    if annual_mode == 'value':
        # Mean standardized anomaly per period
        early = np.nanmean(zE, axis=0)
        late  = np.nanmean(zL, axis=0)

    elif annual_mode in ('years_below', 'sum_below'):
        if threshold is None:
            raise ValueError("threshold (in σ units) must be set for 'years_below' or 'sum_below'.")

        if drier_when == 'lower':
            mE = zE <= threshold
            mL = zL <= threshold
        else:  # drier_when == 'higher'
            mE = zE >= threshold
            mL = zL >= threshold

        if annual_mode == 'years_below':
            # Count drought years per period
            early = np.nansum(mE.astype(float), axis=0)
            late  = np.nansum(mL.astype(float), axis=0)

        else:  # 'sum_below'
            # Sum z over drought years only
            xE = zE.copy(); xE[~mE] = np.nan
            xL = zL.copy(); xL[~mL] = np.nan
            early = np.nansum(xE, axis=0)
            late  = np.nansum(xL, axis=0)

    else:
        raise ValueError("annual_mode must be one of {'value','years_below','sum_below'}")

    # Raw change
    change = late - early

    # ---- Percent change, with control over sign convention ----
    diff = change
    if annual_mode in ('years_below', 'sum_below'):
        # Bounded symmetric % in [-100, 100]; denom never 0 unless both early==late==0
        denom = np.maximum(np.abs(early), np.abs(late))
        if drought_positive:
            # more drought (late>early) -> positive
            pc = 100.0 * diff / denom
        else:
            # legacy: more drought -> negative
            pc = -100.0 * diff / denom
        pc[denom == 0] = np.nan

    else:
        # 'value' mode on mean z: interpret via drier_when and drought_positive
        denom = np.abs(early).astype(float)
        with np.errstate(divide='ignore', invalid='ignore'):
            if drier_when == 'lower':
                # wetter (late>early) should be positive by default
                pc_raw = 100.0 * diff / denom
            else:  # drier_when == 'higher'
                # wetter means late<early
                pc_raw = -100.0 * diff / denom
            pc = -pc_raw if drought_positive else pc_raw
        pc[(~np.isfinite(pc)) | (denom == 0)] = np.nan

    # Optional visual clip (keeps maps readable)
    pc = np.clip(pc, -100.0, 100.0)

    # ---- Significance on z-series over combined window via circular shift ----
    # Requires year_cshift_pvalue_for_change to be defined elsewhere in your module.
    z_window = arr_z[startearly:endlate, ...]  # (nE+nL, Y, X)
    pmap = year_cshift_pvalue_for_change(z_window, nE, nL, n_perm=n_perm, seed=seed)

    return early, late, change, pc, pmap
def compute_for_one_model_annual_nofwr(
    filein,
    idx1based,
    startearly, endearly, startlate, endlate,
    field_name='var_wet',
    n_perm=2000,
    seed=0,
    drier_when='lower',         # 'lower' for soil moisture; 'higher' if higher = drier
    annual_mode='value',        # 'value' | 'years_below' | 'sum_below'
    threshold=None,             # σ units after early-standardising
    drought_positive=True,      # True => more drought plotted as positive (brown)
    sig_method='rotate_full',   # 'rotate_full' | 'rotate_window' | 'prop_neff'
    rho_lag1=None,              # optional lag-1 autocorr for 'prop_neff' (ignored if detrend=True)
    detrend=True               # NEW: if True, detrend for the significance step (see notes)
):
    """
    Annual-only per-model computation WITH z-score standardization relative to the early period.
    If detrend=True:
      * prop_neff: compute window variances and lag-1 rho on detrended residuals (means unchanged).
      * rotate_* : run the rotation test on detrended residuals (means unchanged).
    Returns: early (Y,X), late (Y,X), change (Y,X), percent_change (Y,X), pmap (Y,X)
    """
    import numpy as np, xarray as xr, math

    # ---------- helpers ----------
    def _detrend_linear_time(A):
        """
        Detrend along time for A with shape (T, Y, X). NaN-safe per grid cell.
        Returns residuals (same shape). Keeps NaN pattern.
        """
        T, Y, X = A.shape
        t = np.arange(T, dtype=float)
        out = np.full_like(A, np.nan, dtype=float)
        for j in range(Y):
            Aj = A[:, j, :]
            mask_all = np.isfinite(Aj)
            for i in range(X):
                m = mask_all[:, i]
                if m.sum() < 3:
                    continue
                ti = t[m]
                yi = Aj[m, i]
                # slope, intercept via least squares
                # polyfit ignores weights; fine here
                p = np.polyfit(ti, yi, 1)
                trend = p[0] * t + p[1]
                out[:, j, i] = A[:, j, i] - trend
        return out

    def _lag1_corr_along_time(A):
        """Lag-1 autocorr along time, A shape (T,Y,X), NaN safe."""
        T, Y, X = A.shape
        a0 = A[:-1, ...]
        a1 = A[1:,  ...]
        m  = np.isfinite(a0) & np.isfinite(a1)
        # center using means over valid pairs
        mu0 = np.nanmean(np.where(m, a0, np.nan), axis=0)
        mu1 = np.nanmean(np.where(m, a1, np.nan), axis=0)
        num = np.nansum((a0 - mu0) * (a1 - mu1), axis=0)
        den = np.sqrt(np.nansum((a0 - mu0)**2, axis=0) * np.nansum((a1 - mu1)**2, axis=0))
        with np.errstate(invalid='ignore', divide='ignore'):
            rho = num / den
        return np.clip(rho, -0.99, 0.99)

    def _eff_n(n, rho):
        """Effective N under AR(1)."""
        ne = n * (1.0 - rho) / (1.0 + rho)
        ne = np.where(np.isfinite(ne), ne, np.nan)
        return np.clip(ne, 2.0, float(n))

    def _two_sided_p_from_z(z):
        """p = 2*(1 - Phi(|z|))."""
        return math.erfc(np.abs(z) / np.sqrt(2.0))

    # ---------- load & mask ----------
    ds  = xr.open_dataset(filein).sel(model=idx1based)
    arr = np.asarray(ds[field_name], dtype=float)          # (Ny, Y, X)

    land = np.asarray(ds.get('land_sea', np.ones(arr.shape[1:], float)))
    land_bool = np.isfinite(land) & (land == 1)
    arr = np.where(land_bool[None, ...], arr, np.nan)

    # ---------- windows ----------
    aE = arr[startearly:endearly, ...]
    aL = arr[startlate:endlate,   ...]
    nE = endearly - startearly
    nL = endlate   - startlate

    # ---------- early-standardisation (to z) ----------
    mu_e  = np.nanmean(aE, axis=0)
    sig_e = np.nanstd( aE, axis=0, ddof=1)
    sig_e_safe = np.where((sig_e > 1e-12) & np.isfinite(sig_e), sig_e, np.nan)
    arr_z = (arr - mu_e[None, ...]) / sig_e_safe[None, ...]

    # ---------- build annual series S (the thing we compare across periods) ----------
    if annual_mode == 'value':
        S = arr_z.astype(float)                          # yearly mean z
    elif annual_mode in ('years_below','sum_below'):
        if threshold is None:
            raise ValueError("Set 'threshold' (σ units) for thresholded annual modes.")
        dry = (arr_z <= threshold) if drier_when == 'lower' else (arr_z >= threshold)
        if annual_mode == 'years_below':
            S = dry.astype(float)                        # 0/1 per year
        else:
            S = np.where(dry, arr_z, 0.0).astype(float)  # sum of z over drought years only
    else:
        raise ValueError("annual_mode must be 'value', 'years_below' or 'sum_below'.")

    # ---------- effect (what you plot) ----------
    E = np.nanmean(S[startearly:endearly, ...], axis=0)
    L = np.nanmean(S[startlate :endlate , ...], axis=0)
    change = L - E

    # % change
    if annual_mode in ('years_below','sum_below'):
        denom = np.maximum(np.abs(E), np.abs(L))
        pc = 100.0 * change / denom
        if not drought_positive:
            pc = -pc
        pc[denom == 0] = np.nan
    else:
        denom = np.abs(E)
        with np.errstate(divide='ignore', invalid='ignore'):
            pc_raw = 100.0 * change / denom
        # for 'value' (mean z), keep your sign convention
        pc = -pc_raw if ((drier_when=='lower') ^ drought_positive) else pc_raw
        pc[(denom == 0) | (~np.isfinite(pc))] = np.nan

    # ---------- significance on S ----------
    Ny = S.shape[0]

    if sig_method == 'rotate_full':
        # Optionally detrend for the rotation step
        S_sig = _detrend_linear_time(S) if detrend else S
        rng = np.random.default_rng(seed)
        obs = np.abs(change)
        exceed = np.zeros_like(obs, dtype=np.int32)
        max_perm = Ny - 1
        n_use = min(n_perm, max_perm)
        ks = rng.choice(np.arange(1, Ny), size=n_use, replace=False) if n_use < max_perm else np.arange(1, Ny)
        for k in ks:
            R = np.roll(S_sig, k, axis=0)
            rE = np.nanmean(R[startearly:endearly, ...], axis=0)
            rL = np.nanmean(R[startlate :endlate , ...], axis=0)
            exceed += (np.abs(rL - rE) >= obs)
        pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'rotate_window':
        S_win = S[startearly:endlate, ...]
        S_sig = _detrend_linear_time(S_win) if detrend else S_win
        obs = np.abs(np.nanmean(S_sig[nE:, ...], axis=0) - np.nanmean(S_sig[:nE, ...], axis=0))
        exceed = np.zeros_like(obs, dtype=np.int32)
        max_perm = (nE + nL) - 1
        n_use = min(n_perm, max_perm)
        ks = np.arange(1, n_use+1) if n_use < max_perm else np.arange(1, nE+nL)
        for k in ks:
            R = np.roll(S_sig, k, axis=0)
            rE = np.nanmean(R[:nE, ...], axis=0)
            rL = np.nanmean(R[nE:, ...], axis=0)
            exceed += (np.abs(rL - rE) >= obs)
        pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'prop_neff' and annual_mode == 'years_below':
        # Window arrays
        S_E = S[startearly:endearly, ...]
        S_L = S[startlate :endlate , ...]

        # Optionally detrend for variance & rho (means E,L still from original S)
        S_E_sig = _detrend_linear_time(S_E) if detrend else S_E
        S_L_sig = _detrend_linear_time(S_L) if detrend else S_L

        # stats
        muE = np.nanmean(S_E, axis=0)
        muL = np.nanmean(S_L, axis=0)
        varE = np.nanvar(S_E_sig, axis=0, ddof=1)
        varL = np.nanvar(S_L_sig, axis=0, ddof=1)

        if rho_lag1 is None or detrend:
            rhoE = _lag1_corr_along_time(S_E_sig)
            rhoL = _lag1_corr_along_time(S_L_sig)
        else:
            # single supplied rho used for both (rarely used)
            rhoE = rhoL = np.clip(float(rho_lag1), -0.99, 0.99)

        neE = _eff_n(nE, rhoE)
        neL = _eff_n(nL, rhoL)

        with np.errstate(invalid='ignore', divide='ignore'):
            se = np.sqrt(varE / neE + varL / neL)
        diff = (muL - muE)
        z = np.where(se > 0, diff / se, np.nan)

        # vectorized p
        pmap = np.vectorize(lambda zz: _two_sided_p_from_z(zz) if np.isfinite(zz) else np.nan)(z)

    else:
        raise ValueError("sig_method must be 'rotate_full', 'rotate_window', or 'prop_neff' (with years_below).")

    # mask sea
    m = ~land_bool
    for A in (E, L, change, pc, pmap):
        A[m] = np.nan
    ds.close()
    return E, L, change, pc, pmap
def compute_for_one_model_annual(
    filein,
    idx1based,
    startearly, endearly, startlate, endlate,
    field_name='var_wet',
    n_perm=2000,
    seed=0,
    drier_when='lower',         # 'lower' for soil moisture; 'higher' if higher = drier
    annual_mode='value',        # 'value' | 'years_below' | 'sum_below'
    threshold=None,             # σ units after early-standardising
    drought_positive=True,      # True => more drought plotted as positive (brown)
    sig_method='rotate_full',   # 'rotate_full' | 'rotate_window' | 'prop_neff'
    rho_lag1=None,              # optional lag-1 autocorr for 'prop_neff' (ignored if detrend=True)
    detrend=True,               # if True, detrend for the significance step (means unchanged)
    fwer_control=True          # NEW: if True, use max-T field-wise FWER control for rotate_* methods
):
    """
    Annual-only per-model computation WITH z-score standardization relative to the early period.

    If detrend=True:
      * prop_neff: window variances and lag-1 rho are computed on detrended residuals (means unchanged).
      * rotate_* : the rotation test runs on detrended residuals and the OBSERVED statistic is also
                   computed on detrended residuals to match the null.

    If fwer_control=True (only for rotate_*):
      * pmap is field-wise FWER-controlled using a max-|Δ| across land for each permutation.

    Returns:
      early (Y,X), late (Y,X), change (Y,X), percent_change (Y,X), pmap (Y,X)
    """
    import numpy as np, xarray as xr, math

    # ---------- helpers ----------
    def _detrend_linear_time(A):
        """
        Detrend along time for A with shape (T, Y, X). NaN-safe per grid cell.
        Returns residuals (same shape). Keeps NaN pattern.
        """
        T, Y, X = A.shape
        t = np.arange(T, dtype=float)
        out = np.full_like(A, np.nan, dtype=float)
        for j in range(Y):
            Aj = A[:, j, :]
            mask_all = np.isfinite(Aj)
            for i in range(X):
                m = mask_all[:, i]
                if m.sum() < 3:
                    continue
                ti = t[m]
                yi = Aj[m, i]
                p = np.polyfit(ti, yi, 1)
                trend = p[0] * t + p[1]
                out[:, j, i] = A[:, j, i] - trend
        return out

    def _lag1_corr_along_time(A):
        """Lag-1 autocorr along time, A shape (T,Y,X), NaN safe."""
        T, Y, X = A.shape
        a0 = A[:-1, ...]
        a1 = A[1:,  ...]
        m  = np.isfinite(a0) & np.isfinite(a1)
        mu0 = np.nanmean(np.where(m, a0, np.nan), axis=0)
        mu1 = np.nanmean(np.where(m, a1, np.nan), axis=0)
        num = np.nansum((a0 - mu0) * (a1 - mu1), axis=0)
        den = np.sqrt(np.nansum((a0 - mu0)**2, axis=0) * np.nansum((a1 - mu1)**2, axis=0))
        with np.errstate(invalid='ignore', divide='ignore'):
            rho = num / den
        return np.clip(rho, -0.99, 0.99)

    def _eff_n(n, rho):
        """Effective N under AR(1)."""
        ne = n * (1.0 - rho) / (1.0 + rho)
        ne = np.where(np.isfinite(ne), ne, np.nan)
        return np.clip(ne, 2.0, float(n))

    def _two_sided_p_from_z(z):
        """p = 2*(1 - Phi(|z|))."""
        return math.erfc(np.abs(z) / np.sqrt(2.0))

    # ---------- load & mask ----------
    ds  = xr.open_dataset(filein).sel(model=idx1based)
    arr = np.asarray(ds[field_name], dtype=float)          # (Ny, Y, X)

    land = np.asarray(ds.get('land_sea', np.ones(arr.shape[1:], float)))
    land_bool = np.isfinite(land) & (land == 1)
    arr = np.where(land_bool[None, ...], arr, np.nan)

    # ---------- windows ----------
    aE = arr[startearly:endearly, ...]
    aL = arr[startlate:endlate,   ...]
    nE = endearly - startearly
    nL = endlate   - startlate

    # ---------- early-standardisation (to z) ----------
    mu_e  = np.nanmean(aE, axis=0)
    sig_e = np.nanstd( aE, axis=0, ddof=1)
    sig_e_safe = np.where((sig_e > 1e-12) & np.isfinite(sig_e), sig_e, np.nan)
    arr_z = (arr - mu_e[None, ...]) / sig_e_safe[None, ...]

    # ---------- build annual series S (the thing we compare across periods) ----------
    if annual_mode == 'value':
        S = arr_z.astype(float)
    elif annual_mode in ('years_below','sum_below'):
        if threshold is None:
            raise ValueError("Set 'threshold' (σ units) for thresholded annual modes.")
        dry = (arr_z <= threshold) if drier_when == 'lower' else (arr_z >= threshold)
        if annual_mode == 'years_below':
            S = dry.astype(float)                        # 0/1 per year
        else:
            S = np.where(dry, arr_z, 0.0).astype(float)  # sum of z over drought years only
    else:
        raise ValueError("annual_mode must be 'value', 'years_below' or 'sum_below'.")

    # ---------- effect (what you plot) ----------
    E = np.nanmean(S[startearly:endearly, ...], axis=0)
    L = np.nanmean(S[startlate :endlate , ...], axis=0)
    change = L - E

    # % change
    if annual_mode in ('years_below','sum_below'):
        denom = np.maximum(np.abs(E), np.abs(L))
        pc = 100.0 * change / denom
        if not drought_positive:
            pc = -pc
        pc[denom == 0] = np.nan
    else:
        denom = np.abs(E)
        with np.errstate(divide='ignore', invalid='ignore'):
            pc_raw = 100.0 * change / denom
        pc = -pc_raw if ((drier_when=='lower') ^ drought_positive) else pc_raw
        pc[(denom == 0) | (~np.isfinite(pc))] = np.nan

    # ---------- significance on S ----------
    Ny = S.shape[0]

    if sig_method == 'rotate_full':
        # detrend for both obs and perms if requested
        S_sig = _detrend_linear_time(S) if detrend else S
        # observed statistic from detrended series
        E_sig = np.nanmean(S_sig[startearly:endearly, ...], axis=0)
        L_sig = np.nanmean(S_sig[startlate :endlate , ...], axis=0)
        obs = np.abs(L_sig - E_sig)

        rng = np.random.default_rng(seed)
        max_perm = Ny - 1
        n_use = min(n_perm, max_perm)
        ks = rng.choice(np.arange(1, Ny), size=n_use, replace=False) if n_use < max_perm else np.arange(1, Ny)

        if fwer_control:
            max_stats = np.empty(n_use, dtype=float)
            for ui, k in enumerate(ks):
                R = np.roll(S_sig, k, axis=0)
                rE = np.nanmean(R[startearly:endearly, ...], axis=0)
                rL = np.nanmean(R[startlate :endlate , ...], axis=0)
                T  = np.abs(rL - rE)
                T_land = np.where(land_bool, T, np.nan)
                max_stats[ui] = np.nanmax(T_land)
            m = max_stats[:, None, None]
            ge = (m >= obs[None, ...]).sum(axis=0).astype(float)
            pmap = (ge + 1.0) / (n_use + 1.0)
        else:
            exceed = np.zeros_like(obs, dtype=np.int32)
            for k in ks:
                R = np.roll(S_sig, k, axis=0)
                rE = np.nanmean(R[startearly:endearly, ...], axis=0)
                rL = np.nanmean(R[startlate :endlate , ...], axis=0)
                exceed += (np.abs(rL - rE) >= obs)
            pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'rotate_window':
        S_win = S[startearly:endlate, ...]
        S_sig = _detrend_linear_time(S_win) if detrend else S_win
        # observed statistic from detrended window
        obs = np.abs(np.nanmean(S_sig[nE:, ...], axis=0) - np.nanmean(S_sig[:nE, ...], axis=0))

        max_perm = (nE + nL) - 1
        n_use = min(n_perm, max_perm)
        ks = np.arange(1, n_use+1) if n_use < max_perm else np.arange(1, nE+nL)

        if fwer_control:
            max_stats = np.empty(n_use, dtype=float)
            for ui, k in enumerate(ks):
                R = np.roll(S_sig, k, axis=0)
                rE = np.nanmean(R[:nE, ...], axis=0)
                rL = np.nanmean(R[nE:, ...], axis=0)
                T  = np.abs(rL - rE)
                T_land = np.where(land_bool, T, np.nan)
                max_stats[ui] = np.nanmax(T_land)
            m = max_stats[:, None, None]
            ge = (m >= obs[None, ...]).sum(axis=0).astype(float)
            pmap = (ge + 1.0) / (n_use + 1.0)
        else:
            exceed = np.zeros_like(obs, dtype=np.int32)
            for k in ks:
                R = np.roll(S_sig, k, axis=0)
                rE = np.nanmean(R[:nE, ...], axis=0)
                rL = np.nanmean(R[nE:, ...], axis=0)
                exceed += (np.abs(rL - rE) >= obs)
            pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'prop_neff' and annual_mode == 'years_below':
        # windows (means on original S; variance/rho optionally on detrended)
        S_E = S[startearly:endearly, ...]
        S_L = S[startlate :endlate , ...]
        S_E_sig = _detrend_linear_time(S_E) if detrend else S_E
        S_L_sig = _detrend_linear_time(S_L) if detrend else S_L

        muE = np.nanmean(S_E, axis=0)
        muL = np.nanmean(S_L, axis=0)
        varE = np.nanvar(S_E_sig, axis=0, ddof=1)
        varL = np.nanvar(S_L_sig, axis=0, ddof=1)

        if rho_lag1 is None or detrend:
            rhoE = _lag1_corr_along_time(S_E_sig)
            rhoL = _lag1_corr_along_time(S_L_sig)
        else:
            rhoE = rhoL = np.clip(float(rho_lag1), -0.99, 0.99)

        neE = _eff_n(nE, rhoE)
        neL = _eff_n(nL, rhoL)

        with np.errstate(invalid='ignore', divide='ignore'):
            se = np.sqrt(varE / neE + varL / neL)
        diff = (muL - muE)
        z = np.where(se > 0, diff / se, np.nan)
        pmap = np.vectorize(lambda zz: _two_sided_p_from_z(zz) if np.isfinite(zz) else np.nan)(z)

    else:
        raise ValueError("sig_method must be 'rotate_full', 'rotate_window', or 'prop_neff' (with years_below).")

    # mask sea
    m = ~land_bool
    for A in (E, L, change, pc, pmap):
        A[m] = np.nan
    ds.close()
    return E, L, change, pc, pmap

def compute_for_one_model_annual_no_detrend(
    filein,
    idx1based,
    startearly, endearly, startlate, endlate,
    field_name='var_wet',
    n_perm=2000,
    seed=0,
    drier_when='lower',         # 'lower' for soil moisture; 'higher' if higher = drier
    annual_mode='value',        # 'value' | 'years_below' | 'sum_below'
    threshold=None,             # σ units after early-standardising
    drought_positive=True,      # True => more drought plotted as positive (brown)
    sig_method='rotate_full',   # 'rotate_full' | 'rotate_window' | 'prop_neff'
    rho_lag1=None               # optional lag-1 autocorr for 'prop_neff'; if None, estimate
):
    import numpy as np, xarray as xr

    ds  = xr.open_dataset(filein).sel(model=idx1based)
    arr = np.asarray(ds[field_name], dtype=float)   # (Ny, Y, X)

    # land mask
    land = np.asarray(ds.get('land_sea', np.ones(arr.shape[1:], float)))
    land_bool = np.isfinite(land) & (land == 1)
    arr = np.where(land_bool[None, ...], arr, np.nan)

    # windows
    aE = arr[startearly:endearly, ...]; aL = arr[startlate:endlate, ...]
    nE = endearly - startearly; nL = endlate - startlate

    # early-standardisation
    mu_e  = np.nanmean(aE, axis=0)
    sig_e = np.nanstd( aE, axis=0, ddof=1)
    sig_e_safe = np.where((sig_e > 1e-12) & np.isfinite(sig_e), sig_e, np.nan)
    arr_z = (arr - mu_e[None, ...]) / sig_e_safe[None, ...]

    # build annual series S to be compared between periods
    if annual_mode == 'value':
        S = arr_z.astype(float)
    elif annual_mode in ('years_below','sum_below'):
        if threshold is None:
            raise ValueError("Set 'threshold' (σ units) for thresholded annual modes.")
        dry = (arr_z <= threshold) if drier_when == 'lower' else (arr_z >= threshold)
        if annual_mode == 'years_below':
            S = dry.astype(float)
        else:
            S = np.where(dry, arr_z, 0.0).astype(float)
    else:
        raise ValueError("annual_mode must be 'value', 'years_below' or 'sum_below'.")

    # period summaries (what you plot)
    E = np.nanmean(S[startearly:endearly, ...], axis=0)   # (Y,X)
    L = np.nanmean(S[startlate :endlate , ...], axis=0)
    change = L - E

    # % change (bounded & drought-positive for thresholded metrics)
    if annual_mode in ('years_below','sum_below'):
        denom = np.maximum(np.abs(E), np.abs(L))
        pc = 100.0 * change / denom
        if not drought_positive:
            pc = -pc
        pc[denom == 0] = np.nan
    else:
        # mean z; interpret sign via drier_when and drought_positive
        denom = np.abs(E)
        with np.errstate(divide='ignore', invalid='ignore'):
            pc_raw = 100.0 * change / denom
        pc = -pc_raw if ((drier_when=='lower') ^ drought_positive) else pc_raw
        pc[(denom == 0) | (~np.isfinite(pc))] = np.nan

    # --- significance on the SAME annual series S ---
    Ny = S.shape[0]

    if sig_method == 'rotate_full':
        # rotate the FULL Ny-year S, preserving all dependence; recompute the same windows
        rng = np.random.default_rng(seed)
        obs = np.abs(change)
        exceed = np.zeros_like(obs, dtype=np.int32)
        max_perm = Ny - 1
        n_use = min(n_perm, max_perm)
        # sample k from 1..Ny-1 without replacement if possible
        ks = rng.choice(np.arange(1, Ny), size=n_use, replace=False) if n_use < max_perm else np.arange(1, Ny)
        for k in ks:
            R = np.roll(S, k, axis=0)
            rE = np.nanmean(R[startearly:endearly, ...], axis=0)
            rL = np.nanmean(R[startlate :endlate , ...], axis=0)
            exceed += (np.abs(rL - rE) >= obs)
        pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'rotate_window':
        # current window-only rotation (lower power if nE+nL is small)
        from numpy import roll
        W = S[startearly:endlate, ...]  # (nE+nL, Y, X)
        obs = np.abs(np.nanmean(W[nE:, ...], axis=0) - np.nanmean(W[:nE, ...], axis=0))
        exceed = np.zeros_like(obs, dtype=np.int32)
        max_perm = (nE + nL) - 1
        n_use = min(n_perm, max_perm)
        ks = np.arange(1, n_use+1) if n_use < max_perm else np.arange(1, nE+nL)
        for k in ks:
            R = roll(W, k, axis=0)
            rE = np.nanmean(R[:nE, ...], axis=0)
            rL = np.nanmean(R[nE:, ...], axis=0)
            exceed += (np.abs(rL - rE) >= obs)
        pmap = (exceed.astype(float) + 1.0) / (n_use + 1.0)

    elif sig_method == 'prop_neff' and annual_mode == 'years_below':
        import numpy as np
        import math

        def _lag1_corr_along_time(A):
            """
            A: (T, Y, X) with NaNs allowed. Returns rho (Y, X) of lag-1 autocorr.
            Uses the usual sample formula restricted to pairs that are both finite.
            """
            T, Y, X = A.shape
            a0 = A[:-1, ...]                  # (T-1, Y, X)
            a1 = A[1:,  ...]
            mask = np.isfinite(a0) & np.isfinite(a1)
            # center each series using its mean over valid pairs
            # mean over time of valid pairs
            num = np.nansum((a0 - np.nanmean(a0, axis=0)) * (a1 - np.nanmean(a1, axis=0)), axis=0)
            den = np.sqrt(np.nansum((a0 - np.nanmean(a0, axis=0))**2, axis=0) *
                          np.nansum((a1 - np.nanmean(a1, axis=0))**2, axis=0))
            with np.errstate(invalid='ignore', divide='ignore'):
                rho = num / den
            # clamp
            rho = np.clip(rho, -0.99, 0.99)
            return rho

        def _eff_n(n, rho):
            """Effective sample size under AR(1): n*(1-rho)/(1+rho)."""
            ne = n * (1.0 - rho) / (1.0 + rho)
            # guard rails
            ne = np.where(np.isfinite(ne), ne, np.nan)
            ne = np.clip(ne, 2.0, float(n))   # at least 2 d.o.f., at most n
            return ne

        def _two_sided_p_from_z(z):
            """p = 2*(1 - Phi(|z|)) via erfc."""
            return math.erfc(np.abs(z) / np.sqrt(2.0))

        # ---- build the annual series S first (as you already do above) ----
        # S has shape (Ny, Y, X), based on annual_mode and threshold logic.

        # windows and counts
        nE = endearly - startearly
        nL = endlate   - startlate
        S_E = S[startearly:endearly, ...]   # (nE, Y, X)
        S_L = S[startlate:endlate,   ...]   # (nL, Y, X)

        # means and (unbiased) variances per window
        muE = np.nanmean(S_E, axis=0)                       # (Y, X)
        muL = np.nanmean(S_L, axis=0)
        varE = np.nanvar(S_E, axis=0, ddof=1)
        varL = np.nanvar(S_L, axis=0, ddof=1)

        # lag-1 autocorr and effective N per window (vectorized)
        rhoE = _lag1_corr_along_time(S_E)
        rhoL = _lag1_corr_along_time(S_L)
        neE  = _eff_n(nE, rhoE)
        neL  = _eff_n(nL, rhoL)

        # standard error of difference in means with AR(1) variance inflation:
        # Var(mean) ≈ var * (1+ρ)/(1-ρ) / n  => equivalently var/neff
        with np.errstate(invalid='ignore', divide='ignore'):
            se = np.sqrt(varE / neE + varL / neL)          # (Y, X)

        # z-statistic and two-sided p (normal approx)
        diff = (muL - muE)
        z = np.where(se > 0, diff / se, np.nan)
        # vectorize p computation
        pmap = np.vectorize(_two_sided_p_from_z, otypes=[float])(z)
        # where we had no data / zero variance, set NaN
        pmap[~np.isfinite(z)] = np.nan

    else:
        raise ValueError("sig_method must be 'rotate_full', 'rotate_window', or 'prop_neff' (with years_below).")

    # mask sea
    m = ~land_bool
    for A in (E, L, change, pc, pmap):
        A[m] = np.nan
    ds.close()
    return E, L, change, pc, pmap



def year_cshift_pvalue_for_change_from_window(z_window, nE, nL, n_perm=1000, seed=None):
    """
    Compat wrapper: take a window of shape (nE+nL, Y, X) and run the
    rotation test where early = [0..nE-1], late = [nE..nE+nL-1].
    """
    Ny = z_window.shape[0]
    if Ny != (nE + nL):
        raise ValueError("z_window first dimension must equal nE + nL.")
    early_idx = np.arange(0, nE, dtype=int)
    late_idx  = np.arange(nE, nE + nL, dtype=int)
    return year_cshift_pvalue_for_change(
        annual_stack=z_window,
        early_idx=early_idx,
        late_idx=late_idx,
        n_perm=n_perm,
        seed=seed
    )


# -------------------- Orchestrator (ANNUAL ONLY) --------------------
def drought_metric_change_data(
    varname,
    data_dir,
    startyear_early,
    startyear_late,
    endyear_early,
    endyear_late,
    datastart,
    agree_threshold,                 # % agreement threshold for MMM dot sampling
    calseas_flag,
    pthresh,
    model='mmm',                     # 'mmm' or exact name in model_list CSV
    model_list='model_list_mrro_only.csv',
    extra_filename='',
    scenario='ssp585',
    n_perm=2000,
    seed=0,
    drier_when='lower',              # soil moisture: lower = drier
    annual_mode='value',             # 'value' | 'years_below' | 'sum_below'
    threshold=None,                  # used when annual_mode != 'value'
    sig_method='rotate_full'         # higher-power significance test
):
    import numpy as np
    import pandas as pds
    import xarray as xr

    # year indices (relative to datastart)
    startearly = startyear_early - datastart
    endearly   = endyear_early   - datastart
    startlate  = startyear_late  - datastart
    endlate    = endyear_late    - datastart
    print(startearly, endearly, startlate, endlate)

    # Choose file + field by season flag
    if calseas_flag == 1:
        filein = f'{data_dir}/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        field_name = 'var_summer'
    else:
        filein = f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc'
        field_name = 'var_wet'

    ds0 = xr.open_dataset(filein)
    lons = np.asarray(ds0['lon'])
    lats = np.asarray(ds0['lat'])
    land_sea = np.asarray(ds0['land_sea'])
    no_models = len(ds0['model'])
    Y, X = land_sea.shape
    ds0.close()

    # helpers
    def _sample_dots(mask_bool, lons, lats, land_sea):
        lonlist, latlist = [], []
        for ii in np.arange(0, len(lons), 2):
            for jj in np.arange(0, len(lats), 2):
                if land_sea[jj, ii] == 1 and bool(mask_bool[jj, ii]):
                    lonlist.append(lons[ii]); latlist.append(lats[jj])
        return lonlist, latlist

    # Initialize outputs so they always exist
    percent_agree = np.full((Y, X), np.nan, dtype=float)
    percent_sig   = np.full((Y, X), np.nan, dtype=float)
    lonlist_change = []; latlist_change = []
    lonlist_nochange = []; latlist_nochange = []

    # ========== Multi-model mean ==========
    if model == 'mmm':
        per_E, per_L, per_change, per_pc, per_p = [], [], [], [], []
        start_idx = 1  # set to 1 if you want to skip model #1 (ERA5) in the MMM
        for z in np.arange(start_idx, no_models):  # 0-based; pass 1-based to sel(model=)
            m_e, m_l, m_c, m_pc, pmap = compute_for_one_model_annual(
                filein=filein,
                idx1based=z+1,
                startearly=startearly, endearly=endearly,
                startlate=startlate,   endlate=endlate,
                field_name=field_name,
                n_perm=n_perm,
                seed=seed,
                drier_when=drier_when,
                annual_mode=annual_mode,
                threshold=threshold,
                sig_method=sig_method
            )
            per_E.append(m_e); per_L.append(m_l); per_change.append(m_c); per_pc.append(m_pc); per_p.append(pmap)

        per_E      = np.stack(per_E, axis=0)       # (M, Y, X)
        per_L      = np.stack(per_L, axis=0)
        per_change = np.stack(per_change, axis=0)
        per_pc     = np.stack(per_pc, axis=0)
        per_p      = np.stack(per_p, axis=0)       # (M, Y, X)

        # means
        mmm_early  = np.nanmean(per_E,  axis=0)
        mmm_late   = np.nanmean(per_L,  axis=0)
        mmm_change = np.nanmean(per_change, axis=0)
        mmm_percent_change = np.nanmean(per_pc, axis=0)

        # significance + agreement maps
        valid    = np.isfinite(per_p)
        is_sig_f = np.where(valid, (per_p < pthresh), np.nan).astype(float)

        # sign agreement: prefer MMM sign; if MMM≈0, fall back to model-majority sign
        eps = 1e-8
        mmm_sign   = np.sign(mmm_change)
        near_zero  = np.abs(mmm_change) <= eps
        per_sign   = np.sign(per_change)

        agree_to_mmm = (per_sign == mmm_sign[None, ...])
        agree_to_mmm = np.where(valid, agree_to_mmm, np.nan)

        maj_sign = np.sign(np.nanmedian(per_sign.astype(float), axis=0))  # −1/0/+1
        agree_to_maj = (per_sign == maj_sign[None, ...])
        agree_to_maj = np.where(valid, agree_to_maj, np.nan)

        agree_final = np.where(near_zero[None, ...], agree_to_maj, agree_to_mmm)

        # % across models
        pct_sig_agree = 100.0 * np.nanmean((is_sig_f == 1.0) & (agree_final == 1.0), axis=0)
        pct_nonsig    = 100.0 * np.nanmean((1.0 - is_sig_f),                      axis=0)

        # also return these two simple maps (sign-only agree, and sig-only)
        percent_agree = 100.0 * np.nanmean(agree_final, axis=0)
        percent_sig   = 100.0 * np.nanmean(is_sig_f,     axis=0)

        # dot masks
        dots_change_mask   = (land_sea == 1) & (pct_sig_agree >= agree_threshold)
        dots_nochange_mask = (land_sea == 1) & (pct_nonsig    >= agree_threshold) & (~dots_change_mask)

        lonlist_change,   latlist_change   = _sample_dots(dots_change_mask,   lons, lats, land_sea)
        lonlist_nochange, latlist_nochange = _sample_dots(dots_nochange_mask, lons, lats, land_sea)

    # ========== Single model ==========
    else:
        model_list_in = pds.read_csv(model_list, header=None)[0].values
        model_inds = np.where(model_list_in == model)[0]
        if model_inds.size == 0:
            raise ValueError(f"Requested model '{model}' not found in {model_list}.")
        mdl = int(model_inds[0]) + 1  # 1-based index

        m_e, m_l, m_c, m_pc, pmap = compute_for_one_model_annual(
            filein=filein,
            idx1based=mdl,
            startearly=startearly, endearly=endearly,
            startlate=startlate,   endlate=endlate,
            field_name=field_name,
            n_perm=n_perm,
            seed=seed,
            drier_when=drier_when,
            annual_mode=annual_mode,
            threshold=threshold,
            sig_method=sig_method
        )

        mmm_early, mmm_late, mmm_change, mmm_percent_change = m_e, m_l, m_c, m_pc
        percent_agree = np.full((Y, X), np.nan, dtype=float)              # not meaningful for single model
        percent_sig   = (pmap < pthresh).astype(float) * 100.0

        dots_change_mask   = (land_sea == 1) & np.isfinite(pmap) & (pmap < pthresh)
        dots_nochange_mask = (land_sea == 1) & np.isfinite(pmap) & (pmap >= pthresh)

        lonlist_change,   latlist_change   = _sample_dots(dots_change_mask,   lons, lats, land_sea)
        lonlist_nochange, latlist_nochange = [],[]

    return (
        mmm_early,
        mmm_late,
        mmm_percent_change,
        lonlist_change,
        latlist_change,
        lonlist_nochange,
        latlist_nochange,
        lons,
        lats,
        percent_agree,
        percent_sig
    )






def drought_metric_change_data_old(
    varname,
    data_dir,
    startyear_early,
    startyear_late,
    endyear_early,
    endyear_late,
    datastart,
    agree_threshold,                 # % agreement threshold used only for MMM dot sampling
    calseas_flag,
    pthresh,
    model='mmm',                     # 'mmm' or exact name in model_list CSV
    model_list='model_list_mrro_only.csv',
    extra_filename='',
    scenario='ssp585',
    n_perm=2000,
    seed=0,
    drier_when='lower',              # soil moisture: lower = drier
    annual_mode='value',             # 'value' | 'years_below' | 'sum_below'
    threshold=None                   # used when annual_mode != 'value'
):
    """
    Annual-only version. Returns the same 11-tuple your plotting expects:

      (mmm_early, mmm_late, mmm_percent_change,
       lonlist_change, latlist_change, lonlist_nochange, latlist_nochange,
       lons, lats,
       percent_agree_with_mmm_sign, percent_models_p_lt_thresh)
    """
    # year indices (relative to datastart)
    startearly = startyear_early - datastart
    endearly   = endyear_early   - datastart
    startlate  = startyear_late  - datastart
    endlate    = endyear_late    - datastart
    print(startearly, endearly, startlate, endlate)

    # Choose file + field by season flag
    if calseas_flag == 1:
        filein = f'{data_dir}/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        field_name = 'var_summer'
    else:
        filein = f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc'
        field_name = 'var_wet'

    ds0 = xr.open_dataset(filein)
    lons = np.asarray(ds0['lon'])
    lats = np.asarray(ds0['lat'])
    land_sea = np.asarray(ds0['land_sea'])
    no_models = len(ds0['model'])
    ds0.close()

    # helper: subsample dots (every other gridpoint) from a boolean mask
    def _sample_dots(mask_bool, lons, lats, land_sea):
        lonlist, latlist = [], []
        for ii in np.arange(0, len(lons), 2):
            for jj in np.arange(0, len(lats), 2):
                if land_sea[jj, ii] == 1 and mask_bool[jj, ii]:
                    lonlist.append(lons[ii]); latlist.append(lats[jj])
        return lonlist, latlist

    # ========== Multi-model mean ==========
    if model == 'mmm':
        per_E, per_L, per_change, per_pc, per_p = [], [], [], [], []
        # If ERA5 is included as model #1 and you want to skip it, set start_idx=1.
        start_idx = 0
        for z in np.arange(start_idx, no_models):  # 0-based; we pass 1-based to sel(model=)
            m_e, m_l, m_c, m_pc, pmap = compute_for_one_model_annual(
                filein=filein,
                idx1based=z+1,
                startearly=startearly, endearly=endearly,
                startlate=startlate,   endlate=endlate,
                field_name=field_name,
                n_perm=n_perm,
                seed=seed,
                drier_when=drier_when,
                annual_mode=annual_mode,
                threshold=threshold
            )
            per_E.append(m_e); per_L.append(m_l); per_change.append(m_c); per_pc.append(m_pc); per_p.append(pmap)

        per_E      = np.stack(per_E, axis=0)
        per_L      = np.stack(per_L, axis=0)
        per_change = np.stack(per_change, axis=0)
        per_pc     = np.stack(per_pc, axis=0)
        per_p      = np.stack(per_p, axis=0)

        mmm_early  = np.nanmean(per_E,  axis=0)
        mmm_late   = np.nanmean(per_L,  axis=0)
        mmm_change = np.nanmean(per_change, axis=0)
        mmm_percent_change = np.nanmean(per_pc, axis=0)

        with np.errstate(invalid='ignore'):
            agree = (np.sign(per_change) * np.sign(mmm_change)[None, ...] > 0).astype(float)
        percent_agree = np.nansum(100.0 * agree / per_change.shape[0], axis=0)
        percent_sig   = np.nansum(100.0 * (per_p < pthresh).astype(float) / per_p.shape[0], axis=0)

        # Dots where agreement >= agree_threshold
        dots_mask = (land_sea == 1) & (percent_agree >= agree_threshold)
        lonlist_change, latlist_change = _sample_dots(dots_mask, lons, lats, land_sea)
        lonlist_nochange, latlist_nochange = [], []

    # ========== Single model ==========
    else:
        model_list_in = pds.read_csv(model_list, header=None)[0].values
        model_inds = np.where(model_list_in == model)[0]
        if model_inds.size == 0:
            raise ValueError(f"Requested model '{model}' not found in {model_list}.")
        mdl = int(model_inds[0]) + 1  # 1-based index

        m_e, m_l, m_c, m_pc, pmap = compute_for_one_model_annual(
            filein=filein,
            idx1based=mdl,
            startearly=startearly, endearly=endearly,
            startlate=startlate,   endlate=endlate,
            field_name=field_name,
            n_perm=n_perm,
            seed=seed,
            drier_when=drier_when,
            annual_mode=annual_mode,
            threshold=threshold
        )

        mmm_early, mmm_late, mmm_change, mmm_percent_change = m_e, m_l, m_c, m_pc
        percent_agree = np.full_like(m_c, np.nan)
        percent_sig   = (pmap < pthresh).astype(float) * 100.0

        # dots only where p < pthresh
        dots_mask = (land_sea == 1) & np.isfinite(pmap) & (pmap < pthresh)
        lonlist_change, latlist_change = _sample_dots(dots_mask, lons, lats, land_sea)
        lonlist_nochange, latlist_nochange = [], []

    return (
        mmm_early,
        mmm_late,
        mmm_percent_change,
        lonlist_change,
        latlist_change,
        lonlist_nochange,
        latlist_nochange,
        lons,
        lats,
        percent_agree,
        percent_sig
    )


# -------------------- Plotting helper (compatible) --------------------

def drought_event_change_plot_revised(varname,calseas_flag,mmm_percent_change,mmm_early,mmm_late,
                                      event_type,vmin_change,vmax_change,lonlist_change,latlist_change,
                                      lonlist_nochange,latlist_nochange,lons,lats,data_dir,model,
                                      startyear_early,startyear_late,endyear_early,endyear_late,
                                      textin,xlim_in,scenario='ssp585',extra_filename='',letter_label='',marker_style='o',latmax=40,
                                        lon_ticks=None,
                                        lat_ticks=None,
                                        show_lon_labels=True,
                                        show_lat_labels=True,
                                        show_outline=True,
                                        panel_label=None,
                                        panel_label_pos=(-0.08, 1.02),
                                        figsize=(3.44, 3.44),
                                        colorbar_pad_x=0.45,
                                        figname='myplot.pdf'):
    SCENARIO_LABELS = {
    "historical": "Historical",
    "ssp126":     "SSP1-2.6",
    "ssp245":     "SSP2-4.5",
    "ssp370":     "SSP3-7.0",
    "ssp585":     "SSP5-8.5",
    }
    scenario_label= label_for(scenario, SCENARIO_LABELS)
    
    if calseas_flag == 1:
        filein = f'{data_dir}/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        ylim = (40, 90)
    else:
        filein = f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc'
        ylim = (-40, 40)

    land_sea = xr.open_dataset(filein)['land_sea'].values

    plt.clf()
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    cmap='BrBG_r'
    plt.pcolormesh(lons, lats, mmm_percent_change * land_sea, cmap=cmap,
                   vmin=vmin_change, vmax=vmax_change, alpha=0.6)

    if endyear_late >= 2021:
        period='future'
        scenario_txt=scenario_label
    if endyear_late <= 2020:
        period='historical'
        scenario_txt=''

    if calseas_flag == 1:
        if model == 'MMM':
            model_name='CMIP6'
        else:
            model_name=model
        plt.title(f'{event_type} \n {model_name} {period} {scenario_txt}',fontsize=6)
    plt.xlim(xlim_in)
    plt.ylim(ylim)

    #if calseas_flag == 0:
    #    plt.colorbar(shrink=0.75, orientation='horizontal', label='% change')
    #    plt.text(xlim_in[0] + 5, -35, textin)

    # significant/agree dots
    #plt.scatter(lonlist_change, latlist_change, color='Black', marker='o',facecolors='black', s=5, lw=0.5, alpha=0.5)
    if lonlist_nochange is not None:
        #lonlist_nochange, latlist_nochange = nochange_coords
        plt.scatter(lonlist_nochange, latlist_nochange, color='Black', marker='x', s=2,linewidths=0.5,alpha=0.5)

    if lonlist_change is not None:
        if marker_style=='*':
            marker_size=15
        else:
            marker_size=5
        
        plt.scatter(lonlist_change,latlist_change,marker=marker_style,facecolors='Black',alpha=0.5,s=marker_size,linewidths=0)
    #add_srx_boundaries(ax, "/Users/emily/eggbox/new_documents/drought_paper_2/srx/srx_regions_annotated.shp", lat_threshold=ylim[0],lat_max_threshold=ylim[1])
    
    # finer outline
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    ax.coastlines()
    ax.set_position([0.12, 0.12, 0.76, 0.76])
    
    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text(1.05, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    fig.savefig('panel_no_cb.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)


    if calseas_flag == 0: #Informal method for identifying tropical panel (should change this to be more flexible)
        make_change_colorbar(
        'change_colorbar.pdf',
        vmin=vmin_change,
        vmax=vmax_change,
        cmap=cmap,
        label='% change',
        width_in=figsize[0],    # match your panel or row width
        height_in=0.6,   # enough room for bar + ticks + label
        fontsize=6,
        # ticks=np.arange(-20, 21, 10),
        pad_x_in=colorbar_pad_x,   # small left/right pad.
        pad_y_in=0.0,    # no extra vertical pad
        just_left_pad=True
        )
        
        #move down
        
        vstack_pdfs(["panel_no_cb.pdf","change_colorbar.pdf"],figname)
    else:
        os.system(f"mv panel_no_cb.pdf {figname}")

# -------------------- Figure driver (annual-only) --------------------

def figs_revised_drought_event(
    data_dir,
    startyear_early, endyear_early,
    startyear_late,  endyear_late,
    datastart,
    threshold,              # used when annual_mode != 'value'
    agree_threshold,
    vmin_change, vmax_change,
    pthresh, xlim_in,
    model='ERA5',
    model_list='model_list_mrro_only.csv',
    extra_filename='',
    letter_label=[''],
    scenario='ssp585',
    annual_mode='years_below',  # 'value' | 'years_below' | 'sum_below'
    drier_when='lower',         # soil moisture: lower = drier
    n_perm=2000,
    seed=0,
    event_type='Growing season soil moisture',
    varname='mrsol',
    sig_method='rotate_window',
    marker_style='o',
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    colorbar_pad_x=0.45
):
    """
    Annual-only plotting driver:
      - Tropics (var_wet) and NH (var_summer) soil moisture
      - Calls annual drought_metric_change_data with your chosen threshold & mode
      - Returns (summer_ag_drought, tropwet_ag_drought) as before
    """
    working_dir = '/Users/emily/eggbox/new_documents/drought_paper_2/analysis/'
    textin_list = ''
    lon_ticks = np.arange(-120,121,60)
    
    # ---------- Tropics: var_wet ----------
    #event_type = letter_labels[0] + ' Tropical growing-season soil moisture — % change (annual)'
    #varname = 'mrsol'
    calseas_flag = 0  # var_wet
    lat_ticks = np.arange(-30,31,30)

    (mmm_early, mmm_late, mmm_percent_change,
     lonlist_change, latlist_change,
     lonlist_nochange, latlist_nochange,
     lons, lats,
     percent_robust_significant,  # NaN for single model
     percent_significant_change) = drought_metric_change_data(
        varname=varname,
        data_dir=data_dir,
        startyear_early=startyear_early,
        startyear_late=startyear_late,
        endyear_early=endyear_early,
        endyear_late=endyear_late,
        datastart=datastart,
        agree_threshold=agree_threshold,
        calseas_flag=calseas_flag,
        pthresh=pthresh,
        model=model,                        # must match CSV (e.g., 'ERA5')
        model_list=model_list,
        extra_filename=extra_filename,
        scenario=scenario,
        n_perm=n_perm,
        seed=seed,
        drier_when=drier_when,
        annual_mode=annual_mode,
        threshold=threshold,
        sig_method=sig_method
    )

    drought_event_change_plot_revised(
        varname, calseas_flag,
        mmm_percent_change, mmm_early, mmm_late,
        event_type, vmin_change, vmax_change,
        lonlist_change, latlist_change, lonlist_nochange, latlist_nochange,
        lons, lats, data_dir, model.upper(),
        startyear_early, startyear_late, endyear_early, endyear_late,
        textin_list, xlim_in,
        scenario=scenario, extra_filename=extra_filename,letter_label=letter_label,marker_style=marker_style,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label='  ',
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x
        
    )
    os.system('cp myplot.pdf trop.pdf')
    #os.system('mogrify -trim -border 15x0 -bordercolor white trop.png')
    tropwet_ag_drought = mmm_percent_change

    # ---------- Northern Hemisphere: var_summer ----------
    #event_type = letter_labels[0] + ' NH growing-season soil moisture — % change (annual)'
    #varname = 'mrsol'
    calseas_flag = 1  # var_summer
    lat_ticks=np.arange(60,90,30)

    (mmm_early, mmm_late, mmm_percent_change,
     lonlist_change, latlist_change,
     lonlist_nochange, latlist_nochange,
     lons, lats,
     percent_robust_significant,
     percent_significant_change) = drought_metric_change_data(
        varname=varname,
        data_dir=data_dir,
        startyear_early=startyear_early,
        startyear_late=startyear_late,
        endyear_early=endyear_early,
        endyear_late=endyear_late,
        datastart=datastart,
        agree_threshold=agree_threshold,
        calseas_flag=calseas_flag,
        pthresh=pthresh,
        model=model,
        model_list=model_list,
        extra_filename=extra_filename,
        scenario=scenario,
        n_perm=n_perm,
        seed=seed,
        drier_when=drier_when,
        annual_mode=annual_mode,
        threshold=threshold,
        sig_method=sig_method
    )
    
    drought_event_change_plot_revised(
        varname, calseas_flag,
        mmm_percent_change, mmm_early, mmm_late,
        event_type, vmin_change, vmax_change,
        lonlist_change, latlist_change, lonlist_nochange, latlist_nochange,
        lons, lats, data_dir, model.upper(),
        startyear_early, startyear_late, endyear_early, endyear_late,
        textin_list, xlim_in,
        scenario=scenario, extra_filename=extra_filename,letter_label=letter_label,marker_style=marker_style,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=panel_label_pos,
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x
    )
    os.system('cp myplot.pdf nh.pdf')
    #os.system('mogrify -trim -border 15x0 -bordercolor white nh.png')
    vstack_pdfs(['nh.pdf','trop.pdf'],'myplot.pdf')
    summer_ag_drought = mmm_percent_change

    # ---------- Assemble figure mosaic ----------
    #os.system('convert -append nh.png trop.png myplot.png')
    #os.system('mogrify -trim -border 15x0 -bordercolor white myplot.png')

    return summer_ag_drought, tropwet_ag_drought

import numpy as np
import xarray as xr
import pandas as pds
import os

# ----------------- helpers (as before) -----------------

def _period_change(early, late, percent=True, eps=1.0):
    diff = late - early
    if not percent:
        return diff
    denom = np.maximum(np.abs(early).astype(float), eps)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = 100.0 * diff / denom
    out[~np.isfinite(out)] = np.nan
    return out

def _masked_mean_over_years(data_win, mask_win):
    data_masked = np.where(mask_win, data_win, np.nan)
    return np.nanmean(data_masked, axis=0)

def _per_model_change(metric_3d, anom_3d, se0, ee0, sl0, el0,
                      drought_threshold, mask_period, percent_flag, land_sea, eps=1.0):
    m_e = (anom_3d[se0:ee0] <= drought_threshold)
    m_l = (anom_3d[sl0:el0] <= drought_threshold)

    e_mean = _masked_mean_over_years(metric_3d[se0:ee0], m_e)
    l_mean = _masked_mean_over_years(metric_3d[sl0:el0], m_l)

    chg = _period_change(e_mean, l_mean, percent=percent_flag, eps=eps)

    if mask_period == 'late':
        cellmask = np.any(m_l, axis=0)
    elif mask_period == 'early':
        cellmask = np.any(m_e, axis=0)
    elif mask_period == 'either':
        cellmask = np.any(m_e, axis=0) | np.any(m_l, axis=0)
    else:
        raise ValueError("mask_period must be one of {'late','early','either'}")

    chg[~cellmask] = np.nan
    chg = chg * land_sea
    return chg

def _pick_model_index(name, model_list_file):
    mlist = pds.read_csv(model_list_file, header=None)[0].values
    hits = np.where(mlist == name)[0]
    if hits.size == 0:
        raise ValueError(f"Model '{name}' not found in {model_list_file}")
    return int(hits[0])

# ----------------- permutation test helpers -----------------

def _two_sample_perm_p(x, y, n_perm=5000, seed=None):
    x = np.asarray(x); y = np.asarray(y)
    x = x[np.isfinite(x)]; y = y[np.isfinite(y)]
    nx, ny = x.size, y.size
    if nx < 1 or ny < 1:
        return np.nan
    obs = np.nanmean(y) - np.nanmean(x)

    rng = np.random.default_rng(seed)
    pool = np.concatenate([x, y])
    n = pool.size
    idx = np.arange(n)

    if np.allclose(pool, pool[0], equal_nan=False):
        return 1.0

    exceed = 0
    for _ in range(n_perm):
        rng.shuffle(idx)
        g1 = pool[idx[:nx]]
        g2 = pool[idx[nx:]]
        stat = np.mean(g2) - np.mean(g1)
        if abs(stat) >= abs(obs):
            exceed += 1
    return (exceed + 1.0) / (n_perm + 1.0)

def _per_model_pmap(metric_3d, anom_3d, se0, ee0, sl0, el0, drought_threshold, land_sea,
                    n_perm=5000, seed=None):
    """
    Two-sample perm test on metric values for *drought years only* in early vs late.
    Returns pmap (Y,X) and the sign of (late_mean - early_mean) over drought years.
    """
    T, Y, X = metric_3d.shape
    m_e = (anom_3d[se0:ee0] <= drought_threshold)   # (Te,Y,X)
    m_l = (anom_3d[sl0:el0] <= drought_threshold)   # (Tl,Y,X)

    Te, Tl = m_e.shape[0], m_l.shape[0]
    pmap = np.full((Y, X), np.nan, dtype=float)

    met_e = metric_3d[se0:ee0]   # (Te,Y,X)
    met_l = metric_3d[sl0:el0]

    e_mean = _masked_mean_over_years(met_e, m_e)  # (Y,X)
    l_mean = _masked_mean_over_years(met_l, m_l)
    sgn = np.sign(l_mean - e_mean)

    for j in range(Y):
        me_j = met_e[:, j, :]   # (Te,X)
        ml_j = met_l[:, j, :]
        me_m = m_e[:,  j, :]
        ml_m = m_l[:,  j, :]

        for i in range(X):
            xe = me_j[me_m[:, i], i]
            xl = ml_j[ml_m[:, i], i]
            if xe.size < 1 or xl.size < 1:
                pmap[j, i] = np.nan
                continue
            pmap[j, i] = _two_sample_perm_p(xe, xl, n_perm=n_perm, seed=seed)

    pmap = pmap * land_sea
    sgn  = sgn  * land_sea
    return pmap, sgn

def _coords_from_bool(mask_bool, lon, lat, land):
    lonlist, latlist = [], []
    for ii in range(0, lon.size, 2):
        for jj in range(0, lat.size, 2):
            if land[jj, ii] == 1 and mask_bool[jj, ii]:
                lonlist.append(lon[ii]); latlist.append(lat[jj])
    return (lonlist, latlist)

# ----------------- your updated plot function with overlays -----------------

def plot_gs_metrics(
    metric_name,                 # e.g. 'mrsolmin' or 'mrsolspell'
    varname_anom='mrsolanom',    # anomaly file stem for drought-year selection
    model='mmm',                 # 'mmm' | 'era5' | model name in CSV
    scenario='ssp585',
    extra_filename='mrsol',
    model_list_file='/Volumes/Data3/drought_paper_2_data/cmip/model_list_mrsol_only.csv',
    data_dir='/Volumes/Data3/drought_paper_2_data/cmip/',
    startyear_early=1980, endyear_early=2000,
    startyear_late=2070, endyear_late=2090,
    drought_threshold=-0.75,
    mask_period='late',          # 'late' | 'early' | 'either'
    percent_flag=True,
    vmin=-100, vmax=100,
    cmap='BrBG_r',
    letter_label='',
    marker_color='Black',
    xlim=(-180, 180),
    drop_era_for_mmm=True,
    eps_percent=1.0,
    # --- NEW: significance controls ---
    do_significance=True,
    pthresh=0.05,
    agree_threshold=67,          # % models for MMM overlays
    n_perm=5000,
    seed=0,
    require_sign_agree_mmm=True,  # enforce sign agreement with MMM for significant overlays
    title=None,figsize=(3.44,3.44),panel_label=None,colorbar_pad_x=0.45,panel_label_pos=(-0.2,1.2),just_left_pad=False):
    """
    Computes per-model drought masks & changes, then averages the changes (MMM).
    Also overlays permutation-test significance: single-model or MMM-aggregate with sign-agreement.
    """
    start0 = 1940
    se0 = startyear_early - start0
    ee0 = endyear_early   - start0
    sl0 = startyear_late  - start0
    el0 = endyear_late    - start0

    # ---------- load files ----------
    nh_metric_fp  = f'{data_dir}/multi_model/{metric_name}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    nh_anom_fp    = f'{data_dir}/multi_model/{varname_anom}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
    tr_metric_fp  = f'{data_dir}/multi_model/{metric_name}_{extra_filename}files_ts_{scenario}.nc'
    tr_anom_fp    = f'{data_dir}/multi_model/{varname_anom}_{extra_filename}files_ts_{scenario}.nc'

    nh_ds   = xr.open_dataset(nh_metric_fp)
    nh_ads  = xr.open_dataset(nh_anom_fp)
    tr_ds   = xr.open_dataset(tr_metric_fp)
    tr_ads  = xr.open_dataset(tr_anom_fp)

    lon = nh_ds['lon'].values
    lat = nh_ds['lat'].values
    land_sea_nh = nh_ds['land_sea'].values
    land_sea_tr = tr_ds['land_sea'].values

    nh_metric_all = nh_ds['var_summer'].values   # (M,T,Y,X)
    tr_metric_all = tr_ds['var_wet'].values
    nh_anom_all   = nh_ads['var_summer'].values
    tr_anom_all   = tr_ads['var_wet'].values

    M = nh_metric_all.shape[0]
    # ---------- compute per-model changes ----------
    if model == 'mmm':
        m_indices = list(range(M))
        if drop_era_for_mmm and M > 1:
            m_indices = m_indices[1:]
        nh_changes = []
        tr_changes = []
        for mi in m_indices:
            nh_ch = _per_model_change(
                nh_metric_all[mi], nh_anom_all[mi],
                se0, ee0, sl0, el0,
                drought_threshold, mask_period, percent_flag, land_sea_nh, eps=eps_percent
            )
            tr_ch = _per_model_change(
                tr_metric_all[mi], tr_anom_all[mi],
                se0, ee0, sl0, el0,
                drought_threshold, mask_period, percent_flag, land_sea_tr, eps=eps_percent
            )
            nh_changes.append(nh_ch); tr_changes.append(tr_ch)
        nh_change = np.nanmean(np.stack(nh_changes, axis=0), axis=0)
        tr_change = np.nanmean(np.stack(tr_changes, axis=0), axis=0)
    else:
        if model.lower() == 'era5':
            mi = 0
        else:
            mi = _pick_model_index(model, model_list_file)
        nh_change = _per_model_change(
            nh_metric_all[mi], nh_anom_all[mi],
            se0, ee0, sl0, el0,
            drought_threshold, mask_period, percent_flag, land_sea_nh, eps=eps_percent
        )
        tr_change = _per_model_change(
            tr_metric_all[mi], tr_anom_all[mi],
            se0, ee0, sl0, el0,
            drought_threshold, mask_period, percent_flag, land_sea_tr, eps=eps_percent
        )

    # ---------- significance overlays ----------
    tr_sig_coords = tr_no_coords = nh_sig_coords = nh_no_coords = None

    if do_significance:
        if model == 'mmm':
            # build per-model p-maps + per-model sign and aggregate
            m_indices = list(range(M))
            if drop_era_for_mmm and M > 1:
                m_indices = m_indices[1:]
            K = len(m_indices)

            tr_p_list, tr_sgn_list = [], []
            nh_p_list, nh_sgn_list = [], []
            for mi in m_indices:
                # tropics
                tr_p, tr_s = _per_model_pmap(
                    tr_metric_all[mi], tr_anom_all[mi],
                    se0, ee0, sl0, el0, drought_threshold, land_sea_tr,
                    n_perm=n_perm, seed=seed
                )
                tr_p_list.append(tr_p); tr_sgn_list.append(tr_s)
                # NH
                nh_p, nh_s = _per_model_pmap(
                    nh_metric_all[mi], nh_anom_all[mi],
                    se0, ee0, sl0, el0, drought_threshold, land_sea_nh,
                    n_perm=n_perm, seed=seed
                )
                nh_p_list.append(nh_p); nh_sgn_list.append(nh_s)

            tr_p_stack  = np.stack(tr_p_list,  axis=0)  # (K,Y,X)
            tr_s_stack  = np.stack(tr_sgn_list,axis=0)
            nh_p_stack  = np.stack(nh_p_list,  axis=0)
            nh_s_stack  = np.stack(nh_sgn_list,axis=0)

            # sign agreement w.r.t MMM change
            if require_sign_agree_mmm:
                tr_agree = (np.sign(tr_s_stack) == np.sign(tr_change)[None, ...]).astype(float)
                nh_agree = (np.sign(nh_s_stack) == np.sign(nh_change)[None, ...]).astype(float)
            else:
                tr_agree = np.ones_like(tr_p_stack, dtype=float)
                nh_agree = np.ones_like(nh_p_stack, dtype=float)

            tr_sig_pct = 100.0 * np.nanmean(((tr_p_stack < pthresh).astype(float) * tr_agree), axis=0)
            nh_sig_pct = 100.0 * np.nanmean(((nh_p_stack < pthresh).astype(float) * nh_agree), axis=0)

            tr_no_pct  = 100.0 * np.nanmean((tr_p_stack >= pthresh).astype(float), axis=0)
            nh_no_pct  = 100.0 * np.nanmean((nh_p_stack >= pthresh).astype(float), axis=0)

            tr_sig_mask = (tr_sig_pct >= agree_threshold)
            nh_sig_mask = (nh_sig_pct >= agree_threshold)
            tr_no_mask  = (tr_no_pct  >= agree_threshold)
            nh_no_mask  = (nh_no_pct  >= agree_threshold)

            tr_sig_coords = _coords_from_bool(tr_sig_mask, lon, lat, land_sea_tr)
            nh_sig_coords = _coords_from_bool(nh_sig_mask, lon, lat, land_sea_nh)
            tr_no_coords  = _coords_from_bool(tr_no_mask,  lon, lat, land_sea_tr)
            nh_no_coords  = _coords_from_bool(nh_no_mask,  lon, lat, land_sea_nh)

        else:
            if model.lower() == 'era5':
                mi = 0
            else:
                mi = _pick_model_index(model, model_list_file)
            tr_p, _ = _per_model_pmap(
                tr_metric_all[mi], tr_anom_all[mi],
                se0, ee0, sl0, el0, drought_threshold, land_sea_tr,
                n_perm=n_perm, seed=seed
            )
            nh_p, _ = _per_model_pmap(
                nh_metric_all[mi], nh_anom_all[mi],
                se0, ee0, sl0, el0, drought_threshold, land_sea_nh,
                n_perm=n_perm, seed=seed
            )
            tr_sig_coords = _coords_from_bool((tr_p < pthresh), lon, lat, land_sea_tr)
            nh_sig_coords = _coords_from_bool((nh_p < pthresh), lon, lat, land_sea_nh)
            tr_no_coords = None
            nh_no_coords = None
            #tr_no_coords  = _coords_from_bool((tr_p >= pthresh), lon, lat, land_sea_tr)
            #nh_no_coords  = _coords_from_bool((nh_p >= pthresh), lon, lat, land_sea_nh)

    # ---- plotting (reuse your helper) ----
    cbar_lab = '% change' if percent_flag else 'absolute change'
    model_title = 'multi-model mean' if model == 'mmm' else (model.upper() if model.lower()=='era5' else model)
    #title_nh = f"{metric_name}: NH summer — {model_title}\n{startyear_late}-{endyear_late} vs {startyear_early}-{endyear_early}"
    title_nh = title
    lon_ticks = np.arange(-120, 121, 60)
    
    ylim=(-40,40)
    lat_ticks = np.arange(-30, 31, 30)

    # Tropics
    mask=None
    colorbar_label='% change'
    plot_variable_change(
        tr_change, lon, lat, vmin, vmax, None, xlim, ylim, cmap, mask,
        tr_sig_coords, tr_no_coords, colorbar_label=colorbar_label,   # <- no bar
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp1.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True)
    # NH
    ylim=(40,70)
    lon_ticks = np.arange(-180, 181, 60)   # e.g. every 60°
    lat_ticks = np.arange(60, 70, 30)      # 40N to 90N every 10°

    plot_variable_change(
        nh_change, lon, lat, vmin, vmax, title, xlim, ylim, cmap, mask,
        nh_sig_coords, nh_no_coords, colorbar_label=None,   # <- bar appears
        marker_color=marker_color, marker_style='o', marker_size=1.5, alpha=0.5,
        filename='tmp2.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=False,
        panel_label=panel_label,
        panel_label_pos=panel_label_pos,
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True)
    figname=f"plot_{letter_label.lower()}.pdf"
    vstack_pdfs(["tmp2.pdf", "tmp1.pdf"], figname, gap_points=0)
    

    # Side borders only, then stack → no vertical gap
    #os.system('mogrify -trim +repage -bordercolor white -border 15x0 tmp1.png')
    #os.system('mogrify -trim +repage -bordercolor white -border 15x0 tmp2.png')
    #os.system('convert \( tmp2.png -trim +repage \) \( tmp1.png -trim +repage \) -append plot_{}.png'.format(letter_label))
    #os.system(f'mogrify -bordercolor white -border 15 "plot_{letter_label}.png"')
    print(f"[INFO] Saved: {figname}")

    return tr_change, nh_change


def _norm_key(s: str) -> str:
    # normalize aggressively for robust lookups
    return (s or "").lower().replace("_", "").replace("-", "").replace(" ", "").replace(".", "")

def label_for(key: str, mapping: dict, default: str | None = None) -> str:
    """Robust label lookup: exact → normalized → prefix exact → prefix normalized."""
    if key in mapping:
        return mapping[key]

    norm = _norm_key(key)
    mapping_norm = { _norm_key(k): v for k, v in mapping.items() }
    if norm in mapping_norm:
        return mapping_norm[norm]

    base = (key or "").split("_", 1)[0]  # prefix before first underscore
    if base in mapping:
        return mapping[base]

    base_norm = _norm_key(base)
    if base_norm in mapping_norm:
        return mapping_norm[base_norm]

    return default if default is not None else key

import numpy as np
import xarray as xr

def gaussianity_metrics(
    da,
    mode="whiten",
    detrend=True,
    alpha=0.05,
    min_n=8,
):
    """
    Compute map-based normality diagnostics for seasonal/annual time-slice data.

    Parameters
    ----------
    da : xr.DataArray
        Seasonal/annual data with dims:
          - ('time','lat','lon') or
          - ('model','time','lat','lon')
        NaNs are OK. Works per slice (i.e., call separately for early/late windows).
    mode : {'whiten','neff'}
        'whiten' : AR(1)-whiten residuals before diagnostics (default).
        'neff'   : use AR(1) effective sample size in place of whitening for p-values.
    detrend : bool
        Remove linear trend within the slice before AR(1)/tests.
    alpha : float
        Significance for “reject normality” flag (returned as boolean).
    min_n : int
        Minimum usable sample size per cell for tests (SciPy’s normaltest needs ≥8).

    Returns
    -------
    ds : xr.Dataset
        Variables (dims: lat,lon or model,lat,lon):
          - k2           : D’Agostino–Pearson K² statistic
          - p_normal     : p-value for normality (higher => more normal)
          - skew         : sample skewness (bias-corrected)
          - exkurt       : excess kurtosis (Fisher; 0 for normal)
          - qq_r2        : R² of QQ fit (1 = perfectly normal)
          - rho1         : lag-1 autocorrelation of detrended slice
          - n_used       : number of non-missing values used
          - n_eff        : AR(1) effective N (clipped to [2, n_used])
          - reject_alpha : boolean (p_normal <= alpha)
    """
    try:
        from scipy import stats
    except Exception as e:
        raise ImportError("scipy is required for normality diagnostics") from e

    # Ensure standard dims and order
    if "model" in da.dims:
        has_model = True
        dims_order = ("model", "time", "lat", "lon")
        da = da.transpose(*[d for d in dims_order if d in da.dims])
    else:
        has_model = False
        dims_order = ("time", "lat", "lon")
        da = da.transpose(*[d for d in dims_order if d in da.dims])

    # coords
    lat = da.coords.get("lat", None)
    lon = da.coords.get("lon", None)

    arr = np.asarray(da.values, dtype=float)
    if has_model:
        M, T, Y, X = arr.shape
    else:
        T, Y, X = arr.shape
        M = 1
        arr = arr[None, ...]  # add fake model axis

    # Pre-allocate outputs
    shp = (M, Y, X)
    k2 = np.full(shp, np.nan, float)
    p  = np.full(shp, np.nan, float)
    skew = np.full(shp, np.nan, float)
    exk  = np.full(shp, np.nan, float)
    qqr2 = np.full(shp, np.nan, float)
    rho1 = np.full(shp, np.nan, float)
    n_used = np.zeros(shp, float)
    n_eff  = np.full(shp, np.nan, float)
    rej    = np.zeros(shp, bool)

    t = np.arange(T, dtype=float)

    def _lin_detrend(y):
        m = np.isfinite(y)
        if m.sum() < 3:
            return y * np.nan
        # OLS slope/intercept
        p = np.polyfit(t[m], y[m], 1)
        return y - (p[0] * t + p[1])

    def _ar1_phi(y):
        """AR(1) via OLS on consecutive valid pairs after centering."""
        m = np.isfinite(y)
        if m.sum() < 3:
            return np.nan
        y0 = y[:-1]
        y1 = y[1:]
        mp = m[:-1] & m[1:]
        if mp.sum() < 3:
            return np.nan
        y0c = y0[mp] - y0[mp].mean()
        y1c = y1[mp] - y1[mp].mean()
        den = np.sum(y0c ** 2)
        if den <= 0:
            return np.nan
        return np.clip(np.sum(y0c * y1c) / den, -0.99, 0.99)

    def _whiten(y, phi):
        """Return residuals e_t = y_t - phi*y_{t-1} for valid consecutive pairs."""
        m = np.isfinite(y)
        y0 = y[:-1]
        y1 = y[1:]
        mp = m[:-1] & m[1:]
        if mp.sum() < 3:
            return np.array([np.nan, np.nan])
        e = y1[mp] - phi * y0[mp]
        return e

    for m_idx in range(M):
        yx = arr[m_idx]  # (T,Y,X)
        # detrend if requested
        if detrend:
            yx_dt = np.apply_along_axis(_lin_detrend, 0, yx)
        else:
            yx_dt = yx

        # AR(1) coefficient per grid
        for j in range(Y):
            for i in range(X):
                ts = yx_dt[:, j, i]
                mm = np.isfinite(ts)
                nn = int(mm.sum())
                if nn < min_n:
                    continue

                phi = _ar1_phi(ts)
                rho1[m_idx, j, i] = phi
                n_used[m_idx, j, i] = nn
                # AR(1) effective N
                if np.isfinite(phi):
                    ne = nn * (1.0 - phi) / (1.0 + phi)
                else:
                    ne = np.nan
                if np.isfinite(ne):
                    ne = float(np.clip(ne, 2.0, nn))
                n_eff[m_idx, j, i] = ne

                # Build series for normality check
                if mode == "whiten" and np.isfinite(phi):
                    z = _whiten(ts, phi)
                else:
                    # use detrended (unwhitened) values; p interpreted with neff
                    z = ts[np.isfinite(ts)]
                if z.size < min_n or not np.isfinite(z).all():
                    continue

                # Center/scale for QQ & moments
                zc = z - z.mean()
                sd = zc.std(ddof=1)
                if not np.isfinite(sd) or sd == 0:
                    continue
                zs = zc / sd

                # Moments
                skew[m_idx, j, i] = stats.skew(z, bias=False, nan_policy="omit")
                exk[m_idx, j, i]  = stats.kurtosis(z, fisher=True, bias=False, nan_policy="omit")

                # Normality test (D’Agostino-Pearson K²)
                k2_val, p_val = stats.normaltest(z, nan_policy="omit")
                # If using neff, do a small-sample adjustment by mapping to chi^2(2) p via neff guard
                # (stats.normaltest already uses sample-size-dependent transforms; this is a pragmatic guard)
                if mode == "neff" and np.isfinite(ne):
                    # For display: keep K²; p-value as-is is fine (sensitivity uses permutation if desired)
                    pass

                k2[m_idx, j, i] = k2_val
                p[m_idx, j, i]  = p_val
                rej[m_idx, j, i] = bool(p_val <= alpha)

                # QQ R^2 (sorted standardized residuals vs normal quantiles)
                n = zs.size
                q = stats.norm.ppf((np.arange(n) + 0.5) / n)
                zsort = np.sort(zs)
                # OLS fit and R^2
                q_mean = q.mean()
                z_mean = zsort.mean()
                b = np.sum((q - q_mean) * (zsort - z_mean)) / np.sum((q - q_mean) ** 2)
                a = z_mean - b * q_mean
                yhat = a + b * q
                sse = np.sum((zsort - yhat) ** 2)
                sst = np.sum((zsort - z_mean) ** 2)
                if sst > 0:
                    qqr2[m_idx, j, i] = 1.0 - sse / sst

    # Pack outputs
    coords = {"lat": lat, "lon": lon}
    if has_model:
        coords["model"] = da.coords["model"]

    def _wrap(name, data):
        if has_model:
            return xr.DataArray(data, coords=coords, dims=("model", "lat", "lon"), name=name)
        else:
            return xr.DataArray(data[0], coords=coords, dims=("lat", "lon"), name=name)

    ds_out = xr.Dataset(
        {
            "k2": _wrap("k2", k2),
            "p_normal": _wrap("p_normal", p),
            "skew": _wrap("skew", skew),
            "exkurt": _wrap("exkurt", exk),
            "qq_r2": _wrap("qq_r2", qqr2),
            "rho1": _wrap("rho1", rho1),
            "n_used": _wrap("n_used", n_used),
            "n_eff": _wrap("n_eff", n_eff),
            "reject_alpha": _wrap("reject_alpha", rej),
        }
    )
    ds_out.attrs.update(dict(alpha=alpha, mode=mode, detrend=bool(detrend), min_n=min_n))
    return ds_out


def gaussianity_consensus_mask(p_da, alpha=0.05, threshold=0.67):
    """
    From p-values per model, return:
      - frac_reject: fraction of models with p <= alpha
      - mask: boolean where frac_reject >= threshold
    p_da : xr.DataArray with dims ('model','lat','lon') or ('lat','lon').
    """
    if "model" in p_da.dims:
        rej = (p_da <= alpha)
        frac = rej.mean("model", skipna=True)
        mask = frac >= threshold
        return frac, mask
    else:
        # single model case
        frac = xr.where(p_da.notnull(), (p_da <= alpha).astype(float), np.nan)
        mask = (p_da <= alpha)
        return frac, mask


def coords_from_mask(mask, lon, lat):
    """
    Convert boolean mask (lat,lon) into arrays of (lon,lat) points for stippling.
    """
    jj, ii = np.where(np.asarray(mask, dtype=bool))
    return lon[ii], lat[jj]


import os
import numpy as np
import xarray as xr
from scipy import stats

def _apply_exclude_era5(da, exclude_era5):
    if ("model" in da.dims) and exclude_era5:
        # drop first entry of model axis
        da = da.isel(model=slice(1, None))
    return da

def _aggregate_across_models(da, how="median"):
    if "model" not in da.dims:
        return da
    if how == "median":
        return da.median("model", skipna=True)
    elif how == "mean":
        return da.mean("model", skipna=True)
    else:
        raise ValueError("how must be 'median' or 'mean'")

def _combine_pvalues(pvals, method="fisher"):
    """pvals: 1D numpy array of per-model p-values."""
    pv = pvals[np.isfinite(pvals)]
    if pv.size == 0:
        return np.nan
    if method == "fisher":
        stat = -2.0 * np.sum(np.log(np.clip(pv, 1e-300, 1.0)))
        return stats.chi2.sf(stat, 2 * pv.size)
    elif method == "stouffer":
        z = stats.norm.isf(np.clip(pv, 1e-300, 1.0) / 2.0)  # two-sided -> convert if needed
        zc = np.nanmean(z) * np.sqrt(pv.size)
        return 2.0 * stats.norm.sf(abs(zc))
    else:
        raise ValueError("method must be 'fisher' or 'stouffer'")
def _subset_time_years(da, start_year, end_year):
    """Subset da along 'time' using year bounds, regardless of dtype/encoding."""
    if start_year is None and end_year is None:
        return da
    if "time" not in da.dims:
        return da

    t = da["time"]

    # Case A: already datetime-like
    if np.issubdtype(t.dtype, np.datetime64):
        t0 = f"{int(start_year)}-01-01" if start_year is not None else None
        t1 = f"{int(end_year)}-12-31"   if end_year   is not None else None
        return da.sel(time=slice(t0, t1))

    # Case B: try CF decode (e.g., "days since ...")
    try:
        da_dec = xr.decode_cf(da.to_dataset(name="_tmp_"))["_tmp_"]
        tt = da_dec["time"]
        if np.issubdtype(tt.dtype, np.datetime64):
            t0 = f"{int(start_year)}-01-01" if start_year is not None else None
            t1 = f"{int(end_year)}-12-31"   if end_year   is not None else None
            return da_dec.sel(time=slice(t0, t1))
    except Exception:
        pass

    # Case C: treat time values as years (numeric or string-ish)
    tv = xr.DataArray(t)
    if tv.dtype.kind in "iu":  # int
        years = tv.astype(int)
    elif tv.dtype.kind in "f":  # float
        years = np.floor(tv).astype(int)
    else:
        # strings / objects: take first 4 chars that look like a year
        def _parse_year(x):
            s = str(x)
            # find first 4-digit sequence; fallback to int(s[:4])
            for i in range(len(s) - 3):
                chunk = s[i:i+4]
                if chunk.isdigit():
                    return int(chunk)
            return int(s[:4])  # last resort
        years = xr.apply_ufunc(np.vectorize(_parse_year), tv)

    sel = np.ones(years.shape, dtype=bool)
    if start_year is not None:
        sel &= (years >= int(start_year))
    if end_year is not None:
        sel &= (years <= int(end_year))
    return da.isel(time=sel)

def plot_gaussianity_supp(
    data_dir,
    varin,
    scenario,
    extra_filename="",
    start_year=None,
    end_year=None,
    mode="whiten",
    alpha=0.05,
    consensus_thresh=0.67,
    cmap="magma_r",
    vmin_k2=0.0,
    vmax_k2=10.0,
    out_prefix="gaussianity_K2",
    exclude_era5=True,          # <— NEW
    agg="median",                # 'median' (robust) or 'mean' for the K² panel
    combine_p=None,               # None | 'fisher' | 'stouffer' (optional, not used for)
    letter_label='',
    figsize=(3.44,3.44),panel_label=None,colorbar_pad_x=0.45,panel_label_pos=(-0.2,1.2),just_left_pad=False
):
    """
    Create 'Gaussian-ness' maps (K²) for Tropics (var_wet, -40..40) and Extra-tropics
    (var_summer, |lat| in [40,70]) using per-model diagnostics with optional ERA5 exclusion.

    Continuous panel = per-cell aggregated K² across models (median/mean).
    Stipple = cells where ≥ consensus_thresh of models have p ≤ alpha.

    If combine_p is set, also saves a combined-p PNG (descriptive; consensus governs stipple).
    """
    METRIC_LABELS = {
    "mrsol":      "Soil moisture",
    "evspsbl":    "Evaporation",
    "pr":     "Precipitation",
    }
    metric_label  = label_for(varin, METRIC_LABELS)
    # --- Filenames
    file_trop = f"{data_dir}/multi_model/{varin}_{extra_filename}files_ts_{scenario}.nc"
    file_xt   = f"{data_dir}/multi_model/{varin}_wintersummer_{extra_filename}files_ts_{scenario}.nc"
    if not os.path.exists(file_trop): raise FileNotFoundError(file_trop)
    if not os.path.exists(file_xt):   raise FileNotFoundError(file_xt)

    # --- Loader
    def _load_and_subset(fname, varname, lat_selector):
        ds = xr.open_dataset(fname)
        if varname not in ds:
            raise KeyError(f"Variable '{varname}' not found in {fname}. Available: {list(ds.data_vars)}")
        da = ds[varname]

        # >>> replace the old .dt.year lines with this:
        da = _subset_time_years(da, start_year, end_year)

        # Latitude subset
        lat = da["lat"]
        mask_lat = lat_selector(lat)
        da = da.sel(lat=lat[mask_lat])

        # Ensure dim order
        if "model" in da.dims:
            da = da.transpose("model", "time", "lat", "lon")
        else:
            da = da.transpose("time", "lat", "lon")

        lon = ds["lon"].values
        lat_out = ds["lat"].values[mask_lat.values] if hasattr(mask_lat, "values") else ds["lat"].values[mask_lat]
        return da, lon, lat_out


    # regions/vars
    da_trop, lon_trop, lat_trop = _load_and_subset(
        file_trop, "var_wet", lat_selector=lambda lat: (lat >= -40) & (lat <= 40)
    )
    da_xt,   lon_xt,   lat_xt   = _load_and_subset(
        file_xt, "var_summer",
        lat_selector=lambda lat: ((lat >= 40) & (lat <= 70)) | ((lat <= -40) & (lat >= -70))
    )

    # optionally drop ERA5 (first model)
    da_trop = _apply_exclude_era5(da_trop, exclude_era5)
    da_xt   = _apply_exclude_era5(da_xt,   exclude_era5)

    # --- Diagnostics
    ds_norm_trop = gaussianity_metrics(da_trop, mode=mode, detrend=True, alpha=alpha, min_n=8)
    ds_norm_xt   = gaussianity_metrics(da_xt,   mode=mode, detrend=True, alpha=alpha, min_n=8)

    # fields
    k2_trop = ds_norm_trop["k2"]
    k2_xt   = ds_norm_xt["k2"]
    p_trop  = ds_norm_trop["p_normal"]
    p_xt    = ds_norm_xt["p_normal"]

    # aggregate panel field across models
    k2_trop_map = _aggregate_across_models(k2_trop, how=agg)
    k2_xt_map   = _aggregate_across_models(k2_xt,   how=agg)

    # consensus stipple: fraction of models with p <= alpha
    frac_trop, mask67_trop = gaussianity_consensus_mask(p_trop, alpha=alpha, threshold=consensus_thresh)
    frac_xt,   mask67_xt   = gaussianity_consensus_mask(p_xt,   alpha=alpha, threshold=consensus_thresh)

    lon_pts_t, lat_pts_t = coords_from_mask(mask67_trop, lon_trop, lat_trop)
    lon_pts_x, lat_pts_x = coords_from_mask(mask67_xt,   lon_xt,   lat_xt)

    # --- Plotting
    yr_str = ""
    if start_year is not None or end_year is not None:
        sy = str(start_year) if start_year is not None else "min"
        ey = str(end_year)   if end_year   is not None else "max"
        yr_str = f" {sy}-{ey}"
    tag = "noERA5" if exclude_era5 else "withERA5"

    title_t = None
    title_x = f"{letter_label}) {metric_label} {yr_str} – Gaussian-ness (K²)"
    out_trop = f"{out_prefix}_{varin}_{scenario}_{tag}_tropics.png"
    out_xt   = f"{out_prefix}_{varin}_{scenario}_{tag}_extratropics.png"

    xlim = (-180, 180)
    ylim_t = (-40, 40)
    ylim_x = (40, 70)
    lon_ticks = np.arange(-120, 121, 60)
    lat_ticks = np.arange(-30, 31, 30)

    plot_variable_change(
        data=np.asarray(k2_trop_map),
        lon=lon_trop, lat=lat_trop,
        vmin=vmin_k2, vmax=vmax_k2, title=title_t,
        xlim=xlim, ylim=ylim_t, cmap=cmap, mask=None,
        sig_coords=(lon_pts_t, lat_pts_t), nochange_coords=None,
        colorbar_label="K²",
        marker_color="Black", marker_style="x", marker_size=8, alpha=0.8,
        filename='trop.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True)
    
    
    lon_ticks = np.arange(-180, 181, 60)   # e.g. every 60°
    lat_ticks = np.arange(60, 70, 30)      # 40N to 90N every 10°
    plot_variable_change(
        data=np.asarray(k2_xt_map),
        lon=lon_xt, lat=lat_xt,
        vmin=vmin_k2, vmax=vmax_k2, title=title_x,
        xlim=xlim, ylim=ylim_x, cmap=cmap, mask=None,
        sig_coords=(lon_pts_x, lat_pts_x), nochange_coords=None,
        colorbar_label=None,
        marker_color="Black", marker_style="x", marker_size=8, alpha=0.8,
        filename='nh.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True)
    outfile   = f"plot_{letter_label.lower()}.pdf"
    vstack_pdfs(["nh.pdf","trop.pdf"],outfile)
    
    #os.system(f"mogrify -trim -border 15x0 -bordercolor white trop.png")
    #os.system(f"mogrify -trim -border 15x0 -bordercolor white nh.png")

    
    #os.system(f"convert -append nh.png trop.png {outfile}")
    #os.system(f"mogrify -trim -border 15x15x15x15 -bordercolor white {outfile}")
    print("[INFO] Saved:", outfile)
    # --- Optional: combined p-value maps (descriptive)
    if combine_p in ("fisher", "stouffer"):
        def _pcombine_grid(p_da):
            if "model" not in p_da.dims:
                return p_da
            # apply per (lat,lon)
            def _combiner(pvec):
                return _combine_pvalues(pvec, method=combine_p)
            out = xr.apply_ufunc(
                _combiner, p_da,
                input_core_dims=[["model"]],
                vectorize=True, dask="parallelized",
                output_dtypes=[float],
            )
            return out

        cp_t = _pcombine_grid(p_trop)
        cp_x = _pcombine_grid(p_xt)

        out_trop_p = f"{out_prefix}_{varin}_{scenario}_{tag}_tropics_combinedP_{combine_p}.pdf"
        out_xt_p   = f"{out_prefix}_{varin}_{scenario}_{tag}_extratropics_combinedP_{combine_p}.pdf"
        # Plot combined p as -log10(p) for readability
        plot_variable_change(
            data=-np.log10(np.asarray(cp_t)),
            lon=lon_trop, lat=lat_trop,
            vmin=0, vmax=5,
            title=f"{varin} {scenario}{yr_str} – combined p ({combine_p}), Tropics (−log10 p)",
            xlim=xlim, ylim=ylim_t, cmap="viridis", mask=None,
            sig_coords=(lon_pts_t, lat_pts_t), nochange_coords=None,
            colorbar_label="−log10(p)",
            marker_color="Black", marker_style="o", marker_size=5, alpha=0.85,
            filename=out_trop_p,
            lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=True,
            show_lat_labels=True,
            show_outline=False,
            panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
            panel_label_pos=(panel_label_pos[0],0),
            figsize=figsize,
            colorbar_pad_x=colorbar_pad_x,
            just_left_pad=True)

        plot_variable_change(
            data=-np.log10(np.asarray(cp_x)),
            lon=lon_xt, lat=lat_xt,
            vmin=0, vmax=5,
            title=f"{varin} {scenario}{yr_str} – combined p ({combine_p}), Extra-tropics (−log10 p)",
            xlim=xlim, ylim=ylim_x, cmap="viridis", mask=None,
            sig_coords=(lon_pts_x, lat_pts_x), nochange_coords=None,
            colorbar_label="−log10(p)",
            marker_color="Black", marker_style="o", marker_size=5, alpha=0.85,
            filename=out_xt_p,
            lon_ticks=lon_ticks,
            lat_ticks=lat_ticks,
            show_lon_labels=False,
            show_lat_labels=True,
            show_outline=False,
            panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
            panel_label_pos=(panel_label_pos[0],0),
            figsize=figsize,
            colorbar_pad_x=colorbar_pad_x,
            just_left_pad=True)
            
        print("[INFO] Saved combined-p maps:", out_trop_p, "and", out_xt_p)

def _autocorr_at_lag_1d(x, k=1, detrend=False, min_pairs=8):
    """
    Pearson autocorrelation at lag k for a 1D series with NaNs handled.
    If detrend=True, removes a least-squares linear trend before ACF.
    Returns np.nan if < min_pairs valid aligned pairs.
    """
    x = np.asarray(x, dtype=float)
    if detrend:
        idx = np.arange(x.size)
        m = np.isfinite(x)
        if m.sum() >= 2:
            p = np.polyfit(idx[m], x[m], 1)
            x = x - (p[0]*idx + p[1])
        else:
            return np.nan

    if x.size <= k:
        return np.nan

    x0 = x[:-k]
    xk = x[k:]
    m = np.isfinite(x0) & np.isfinite(xk)
    if m.sum() < min_pairs:
        return np.nan

    x0v = x0[m]; xkv = xk[m]
    x0c = x0v - x0v.mean()
    xkc = xkv - xkv.mean()
    denom = (np.sqrt(np.sum(x0c**2)) * np.sqrt(np.sum(xkc**2)))
    if denom == 0:
        return np.nan
    return float(np.sum(x0c * xkc) / denom)

def _acf_map(arr_TYX, k=1, detrend=False, min_pairs=8):
    """Map of autocorr at lag k over (T, Y, X)."""
    T, Y, X = arr_TYX.shape
    out = np.full((Y, X), np.nan, dtype=float)
    for j in range(Y):
        for i in range(X):
            out[j, i] = _autocorr_at_lag_1d(arr_TYX[:, j, i], k=k, detrend=detrend, min_pairs=min_pairs)
    return out

def calc_avg_autocorr(
    varname,                      # e.g. 'mrsolanom' (annual anomalies or z)
    data_dir,
    scenario='ssp585',
    extra_filename='mrsol',
    calseas_flag=1,               # 1 -> 'var_summer' (NH); 0 -> 'var_wet' (tropics)
    model='mmm',                  # 'mmm' | 'era5' | explicit model name in CSV
    model_list_file='/Volumes/Data3/drought_paper_2_data/cmip/model_list_mrsol_only.csv',
    startyear=1980, endyear=2000,
    datastart=1940,
    lag_k=1,
    detrend=False,
    drop_era_for_mmm=True,
    lon_min=-180, lon_max=180,
    lat_min=-90,  lat_max=90,
    vmin=-0.5, vmax=0.8,
    title_prefix=None,
    cmap='RdBu_r',
    # --- NEW categorical options ---
    categorical=False,            # True -> binarize to events before ACF
    event_threshold=-0.75,        # threshold for event (in same units as input)
    event_direction='lower'       # 'lower' => x<=thr is event; 'higher' => x>=thr is event
):
    """
    Computes lag-k autocorrelation maps on annual series and plots the
    multi-model-mean (or a single model) ACF map for the chosen season.

    If categorical=True:
      - Each annual value is mapped to 0/1 using (event_direction, event_threshold).
      - ACF is computed on the binary series (detrend is ignored in this mode).

    Returns: (acf_mean_map, lon, lat, per_model_land_means)
    """
    # Choose file + field by season
    if calseas_flag == 1:
        fp = f'{data_dir}/multi_model/{varname}_wintersummer_{extra_filename}files_ts_{scenario}.nc'
        field = 'var_summer'
        seas_label = 'NH summer (May–Sep)'
    else:
        fp = f'{data_dir}/multi_model/{varname}_{extra_filename}files_ts_{scenario}.nc'
        field = 'var_wet'
        seas_label = 'Tropical wet season'

    ds = xr.open_dataset(fp).sel(lon=slice(lon_min, lon_max), lat=slice(lat_min, lat_max))
    arr_all = np.asarray(ds[field])  # (M, T, Y, X)
    lon = np.asarray(ds['lon']); lat = np.asarray(ds['lat'])
    land_sea = np.asarray(ds['land_sea'])
    M, T, Y, X = arr_all.shape

    # Year slicing
    s0 = startyear - datastart
    e0 = endyear   - datastart

    # Model indices
    if model == 'mmm':
        idxs = list(range(M))
        if drop_era_for_mmm and M > 1:
            idxs = idxs[1:]
        model_label = 'multi-model mean'
    else:
        if str(model).lower() == 'era5':
            idxs = [0]
            model_label = 'ERA5'
        else:
            import pandas as pds
            names = pds.read_csv(model_list_file, header=None)[0].values
            where = np.where(names == model)[0]
            if where.size == 0:
                raise ValueError(f"Model '{model}' not found in {model_list_file}")
            idxs = [int(where[0])]
            model_label = model

    per_maps, per_means = [], []
    for m in idxs:
        A = arr_all[m, s0:e0, :, :]  # (Twin, Y, X)
        # --- NEW: categorical binarization, then ACF on 0/1 ---
        if categorical:
            if event_direction == 'lower':
                Aproc = (A <= event_threshold).astype(float)
            else:
                Aproc = (A >= event_threshold).astype(float)
            # detrend doesn’t make sense for binary; ignore
            acf_map = _acf_map(Aproc, k=lag_k, detrend=False, min_pairs=max(6, 2*lag_k+2))
        else:
            acf_map = _acf_map(A, k=lag_k, detrend=detrend, min_pairs=max(6, 2*lag_k+2))

        acf_map = np.where(land_sea == 1, acf_map, np.nan)
        per_maps.append(acf_map)
        per_means.append(np.nanmean(acf_map))

    acf_mean = np.nanmean(np.stack(per_maps, axis=0), axis=0)

    # ---- plot ----
    '''
    plt.clf()
    fig = plt.figure(figsize=(5, 3), dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    pc = plt.pcolormesh(lon, lat, acf_mean**2, cmap=cmap, vmin=vmin, vmax=vmax, shading='auto')
    label = f'lag-{lag_k} autocorrelation' + (' (events)' if categorical else '')
    plt.colorbar(pc, orientation='horizontal', shrink=0.75, label=label)
    plt.xlim(lon_min, lon_max); plt.ylim(lat_min, lat_max)

    thr_txt = f" • event: {'≤' if event_direction=='lower' else '≥'} {event_threshold}" if categorical else ""
    ttl = title_prefix or f"Average lag-{lag_k} ACF • {seas_label} • {model_label}\n{startyear}-{endyear}{thr_txt}"
    plt.title(ttl)
    ax.coastlines()
    plt.tight_layout()
    plt.savefig('acf_map.png')
    print('[INFO] Saved: acf_map.png')
    '''
    ds.close()
    return acf_mean, lon, lat, per_means



def plot_autocorrelation(varname,cmap,startyear,
                         endyear,extra_filename,scenario,model,letter_label,data_dir,
                        panel_label=None,colorbar_pad_x=0.45,panel_label_pos=(-0.2,1.2),just_left_pad=False,
                        figsize=(3.44,3.44)):
    
    model_list_file=f'{data_dir}/model_list_{extra_filename}_only.csv'
    acf_trop, lon, lat, per_mean = calc_avg_autocorr(
        varname,                      # e.g. 'mrsolanom' (annual anomalies or z)
        data_dir,
        scenario=scenario,
        extra_filename=extra_filename,
        calseas_flag=0,               # 1 -> 'var_summer' (NH); 0 -> 'var_wet' (tropics)
        model=model,                  # 'mmm' | 'era5' | explicit model name in CSV
        model_list_file=model_list_file,
        startyear=1980, endyear=2000,
        datastart=1940,
        lag_k=1,
        detrend=True,
        drop_era_for_mmm=True,
        lon_min=-180, lon_max=180,
        lat_min=-90,  lat_max=90,
        vmin=-0.5, vmax=0.8,
        title_prefix=None,
        cmap='RdBu_r',
        # --- NEW categorical options ---
        categorical=False,            # True -> binarize to events before ACF
        event_threshold=-0.75,        # threshold for event (in same units as input)
        event_direction='lower',       # 'lower' => x<=thr is event; 'higher' => x>=thr is event
    )

    acf_nh, lon, lat, per_mean = calc_avg_autocorr(
        varname,                      # e.g. 'mrsolanom' (annual anomalies or z)
        data_dir,
        scenario=scenario,
        extra_filename=extra_filename,
        calseas_flag=1,               # 1 -> 'var_summer' (NH); 0 -> 'var_wet' (tropics)
        model=model,                  # 'mmm' | 'era5' | explicit model name in CSV
        model_list_file=model_list_file,
        startyear=startyear, endyear=endyear,
        datastart=1940,
        lag_k=1,
        detrend=True,
        drop_era_for_mmm=True,
        lon_min=-180, lon_max=180,
        lat_min=-90,  lat_max=90,
        vmin=-0.5, vmax=0.8,
        title_prefix=None,
        cmap='RdBu_r',
        # --- NEW categorical options ---
        categorical=False,            # True -> binarize to events before ACF
        event_threshold=-0.75,        # threshold for event (in same units as input)
        event_direction='lower'       # 'lower' => x<=thr is event; 'higher' => x>=thr is event
    )


    METRIC_LABELS = {
    "mrsol":      "Soil moisture",
    "evspsbl":    "Evaporation",
    "pr":     "Precipitation",
    }
    metric_label  = label_for(varname, METRIC_LABELS)
    yr_str=f"{startyear}-{endyear}"
    title=f"{letter_label}) {metric_label} {yr_str} – lag 1 autocorrelation (R²)"


    xlim=(-180,180)

    ylim=(-40,40)
    lon_ticks = np.arange(-120, 121, 60)
    lat_ticks = np.arange(-30, 31, 30)

    plot_variable_change(
        data=np.asarray(acf_trop**2),
        lon=lon, lat=lat,
        vmin=0, vmax=0.1, title=None,
        xlim=xlim, ylim=ylim, cmap=cmap, mask=None,
        sig_coords=None, nochange_coords=None,
        colorbar_label="R²",
        marker_color="Black", marker_style="x", marker_size=8, alpha=0.8,
        filename='trop.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True)
        

    ylim=(40,70)
    lat_ticks = np.arange(60, 90, 30)
    plot_variable_change(
        data=np.asarray(acf_nh**2),
        lon=lon, lat=lat,
        vmin=0, vmax=0.1, title=title,
        xlim=xlim, ylim=ylim, cmap=cmap, mask=None,
        sig_coords=None, nochange_coords=None,
        colorbar_label=None,
        marker_color="Black", marker_style="x", marker_size=8, alpha=0.8,
        filename='nh.pdf',
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=False,
        show_lat_labels=True,
        show_outline=False,
        panel_label='  ',          # or ' ' but I'd use None to avoid bbox expansion
        panel_label_pos=(panel_label_pos[0],0),
        figsize=figsize,
        colorbar_pad_x=colorbar_pad_x,
        just_left_pad=True
        )
    

    outfile   = f"plot_{letter_label.lower()}.pdf"
    vstack_pdfs(["nh.pdf","trop.pdf"],outfile)

    #os.system(f"mogrify -trim -border 15x0 -bordercolor white trop.png")
    #os.system(f"mogrify -trim -border 15x0 -bordercolor white nh.png")


    #os.system(f"convert -append nh.png trop.png {outfile}")
    #os.system(f"mogrify -trim -border 15x15x15x15 -bordercolor white {outfile}")
    print("[INFO] Saved:", outfile)

def make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,threshold,cmap_in,colorbar_label,ylim_in,percent_flag,vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir,extra_filename,scenario='ssp585',colorbar_flag=1,
    lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    colorbar_pad_x=0.45, #Tweak this to line up the colorbar with the panel
    just_left_pad=False,
    cross_size=6):
    
    METRIC_LABELS = {
    "mrsol":      "Soil Moisture",
    "evspsbl":    "Evaporation",
    "pr":     "Precipitation",
    "mrsolcum": "Cumulative soil moisture"
    }
    
    metric_label  = label_for(varname_in, METRIC_LABELS)
    
    SEAS_LABELS = {
    "ann":      "Annual",
    "wet":    "Growing",
    "summer":     "Growing",
    "dry":  "Non-growing",
    "winter": "Non-growing",
    "mam": "MAM",
    "jja": "JJA",
    "son": "SON",
    "djf": "DJF",
    }
    
    seas_label  = label_for(seas, SEAS_LABELS)
    
    MODEL_LABELS= {
    "mmm": "CMIP6",
    "era5": "ERA5",
    }
    model_label=label_for(model, MODEL_LABELS)
    
    SCENARIO_LABELS = {
    "historical": "Historical",
    "ssp126":     "SSP1-2.6",
    "ssp245":     "SSP2-4.5",
    "ssp370":     "SSP3-7.0",
    "ssp585":     "SSP5-8.5",
    }
    scenario_label= label_for(scenario, SCENARIO_LABELS)
    
    
    lons=xr.open_dataset(data_dir+'multi_model/mrsos_ts_ssp585.nc')['lon'].values
    lats=xr.open_dataset(data_dir+'multi_model/mrsos_ts_ssp585.nc')['lat'].values
    #varname_in='pr'

    #seas='ann'
    #factor=86400*365
    #model='mmm'
    #startyear=1940
    #threshold=67

    #cmap_in='BrBG'
    
    #colorbar_label='Precipitation (mm)'
    xlim_in=[-180,180]
    #ylim_in=[-90,90]
    #percent_flag=0

    #filein=data_dir+'multi_model/pr_allcalseas'+extra_filename+'_ts_ssp585.nc'
    filein=f'{data_dir}/multi_model/{varname_in}_allcalseas_{extra_filename}files_ts_{scenario}.nc'
    datain=xr.open_dataset(filein)

    startearly=startyear_early-startyear
    endearly=endyear_early-startyear

    startlate=startyear_late-startyear
    endlate=endyear_late-startyear


    varname='var_'+seas
    land_sea=datain['land_sea'].values
    if model == 'mmm':
        tmp=np.nanmean(datain[varname].values[1:,...],axis=0)
    elif model == 'era5':
        tmp=datain[varname].values[0,...]
    else:
        print('Setting model to ERA5')
        tmp=datain[varname].values[0,...]
        

    var_in=tmp*land_sea*factor

    if model == 'mmm':
        lonlist,latlist=calc_sigpoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        lonlist_nochange,latlist_nochange=calc_nochangepoints(startearly,endearly,startlate,endlate,filein,varname,threshold)
        #model_label='multi-model mean'
    else:
        lonlist,latlist=calc_sigpoints_singlemodel(model,startearly,endearly,startlate,endlate,filein,varname,land_sea,data_dir)
        #model_label=model

    #var_in=var_dict['var_'+seas]*land_sea*arid_mask*factor



    var_in_early=np.nanmean(var_in[startearly:endearly,...],axis=0)
    var_in_late=np.nanmean(var_in[startlate:endlate,...],axis=0)

    if percent_flag == 0:
        var_change=var_in_late-var_in_early
    else:
        var_change=100*(var_in_late-var_in_early)/np.abs(var_in_early)


    
    plt.clf()
    #vmin_change=-200
    #vmax_change=200


    cm = plt.get_cmap(cmap_in)
    cm.set_bad("gray",alpha=0.5)

    fig = plt.figure(figsize=figsize,dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    #plt.title('B) '+model+' '+varname_in+' '+seas+' change '+str(startyear_late)+'-'+str(endyear_late))
    if endyear_late > 2020:
        plt.title(f'{metric_label} {seas_label} Change ({model_label} {startyear_late}-{endyear_late} {scenario_label})',fontsize=6)
    else:
        plt.title(f'{metric_label} {seas_label} Change ({model_label} {startyear_late}-{endyear_late})',fontsize=6)
    mesh = plt.pcolormesh(lons,lats,var_change,cmap=cm,vmin=vmin_change,vmax=vmax_change,alpha=0.6)
    #if colorbar_flag == 1:
    #    cbar = plt.colorbar(mesh, orientation='horizontal', shrink=0.5, aspect=20, pad=0.1)
    #    cbar.ax.tick_params(labelsize=14)  # Adjust fontsize
    #    cbar.set_label(colorbar_label, fontsize=14)

    if model == 'mmm':
        plt.scatter(lonlist_nochange,latlist_nochange,color='Black',marker='x',s=cross_size,alpha=0.5,lw=0.5)
        
    else:
        model_label=model
    if lonlist != None:
        plt.scatter(lonlist,latlist,color='Black',marker='o',facecolors='black',s=5,lw=0,alpha=0.5)
    plt.xlim(xlim_in)
    plt.ylim(ylim_in)
    ax.coastlines()
    # finer outline
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        print('plotting panel label')
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label[1],
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue',zorder=2)
    
    ax.set_position([0.12, 0.12, 0.76, 0.76])

    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    fig.savefig('panel_no_cb.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)
    
    if colorbar_label is not None:
        make_change_colorbar(
        'change_colorbar.pdf',
        vmin=vmin_change,
        vmax=vmax_change,
        cmap=cmap_in,
        label=colorbar_label,
        width_in=figsize[0],    # match your panel or row width
        height_in=0.6,   # enough room for bar + ticks + label
        fontsize=6,
        # ticks=np.arange(-20, 21, 10),
        pad_x_in=colorbar_pad_x,   # small left/right pad.
        pad_y_in=0.0,    # no extra vertical pad
        just_left_pad=just_left_pad
        )
        
        #move down
        vstack_pdfs(["panel_no_cb.pdf","change_colorbar.pdf"],"change.pdf")
    else:
        os.system(f"mv panel_no_cb.pdf change.pdf")

    #print(f"[INFO] Saved plot: {filename}")
    
    plt.clf()
    #vmin_clim=0
    #vmax_clim=2000
    cmap_in='tab20b_r'
    cmap_in='Blues'
    #varname_in='pr'

    cm = plt.get_cmap(cmap_in)
    cm.set_bad("gray",alpha=0.5)

    fig = plt.figure(figsize=figsize,dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    #plt.title('A) '+model_label+' '+varname_in+' '+seas+' climatology '+str(startyear_early)+'-'+str(endyear_early))
    plt.title(f'{metric_label} {seas_label} Climatology ({model_label} {startyear_early}-{endyear_early})',fontsize=6)

    mesh = plt.pcolormesh(lons,lats,var_in_early,cmap=cm,vmin=vmin_clim,vmax=vmax_clim,alpha=0.75)
    #cbar = plt.colorbar(mesh, orientation='horizontal', shrink=0.5, aspect=20, pad=0.1)
    #cbar.ax.tick_params(labelsize=8)  # Adjust fontsize
    #cbar.set_label(colorbar_label, fontsize=8)

    #if model == 'mmm':
        #plt.scatter(lonlist_nochange,latlist_nochange,color='Black',marker='.',s=1,alpha=0.25,lw=0.3)

    #plt.scatter(lonlist,latlist,color='Black',marker='o',facecolors='none',s=5,lw=0.3,alpha=0.25)
    plt.xlim(xlim_in)
    plt.ylim(ylim_in)
    ax.coastlines()
    # finer outline
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label[0],
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )

    ax.coastlines()
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    

    # axes fill most of the figure
    ax.set_position([0.12, 0.12, 0.76, 0.76])

    
    
    #old colorbar code
    #cbar = fig.colorbar(
    #    pcm,
    #    ax=ax,
    #    orientation='horizontal',
    #    pad=0.1,      # distance between map and bar
     #   fraction=0.03  # thickness: smaller = thinner bar
    #)
    #cbar.set_label(colorbar_label, fontsize=6)
    #cbar.ax.tick_params(labelsize=6)


    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    
    ax.add_feature(cfeature.OCEAN, facecolor='lightblue',zorder=2)
    
    fig.savefig('panel_no_cb.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    plt.close(fig)
    if colorbar_label is not None:
        make_change_colorbar(
        'change_colorbar.pdf',
        vmin=vmin_clim,
        vmax=vmax_clim,
        cmap=cmap_in,
        label=colorbar_label,
        width_in=figsize[0],    # match your panel or row width
        height_in=0.6,   # enough room for bar + ticks + label
        fontsize=6,
        # ticks=np.arange(-20, 21, 10),
        pad_x_in=colorbar_pad_x,   # small left/right pad.
        pad_y_in=0.0,    # no extra vertical pad
        just_left_pad=just_left_pad
        )
        
        #move down
        vstack_pdfs(["panel_no_cb.pdf","change_colorbar.pdf"],"clim.pdf")
    else:
        os.system(f"mv panel_no_cb.pdf clim.pdf")

    
def wrapper_percentchange_cal(varname_in,colorbar_label,cmap_in,extra_filename,data_dir='/Volumes/Data3/drought_paper_2_data/cmip/'):
    startyear_early=1980
    endyear_early=2000
    startyear=1940
    threshold=67
    factor=1

    percent_flag=1
    vmin_change=-40
    vmax_change=40
    vmin_clim=0
    vmax_clim=2000

    ylim_in=(40,90)
    lon_ticks = np.arange(-120,121,60)
    lat_ticks = np.arange(45,90,15)


    model='mmm'
    startyear_late=2071
    endyear_late=2090

    letter_label=['A','A']
   
    seas='mam'
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']

    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')

    letter_label=['B','B']
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']
    seas='jja'
    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')

    startyear_late=2001
    endyear_late=2020


    model='era5'
    startyear_late=2001
    endyear_late=2020
    
    letter_label=['E','E']
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']
    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')

    letter_label=['F','F']
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']
    seas='jja'
    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')



    model='mmm'
    startyear_late=2001
    endyear_late=2020

    letter_label=['C','C']
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']
    seas='mam'
    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')

    letter_label=['D','D']
    panel_label=[f'{letter_label[0].lower()}.',f'{letter_label[0].lower()}.']
    seas='jja'
    make_change_clim(varname_in,seas,factor,model,startyear,startyear_early,endyear_early,startyear_late,endyear_late,
        threshold,cmap_in,colorbar_label,ylim_in,percent_flag,
        vmin_change,vmax_change,vmin_clim,vmax_clim,letter_label,data_dir=data_dir,extra_filename=extra_filename,
        lon_ticks=lon_ticks,
        lat_ticks=lat_ticks,
        show_lon_labels=True,
        show_lat_labels=True,
        show_outline=True,
        panel_label=panel_label,
        panel_label_pos=(-0.17, 1.3),
        figsize=(3.44, 3.44),
        colorbar_pad_x=0.65, #Tweak this to line up the colorbar with the panel
        just_left_pad=True,
        cross_size=1.5)
    os.system(f'cp change.pdf plot_{letter_label[0].lower()}.pdf')


    #os.system('convert +append plotcalchange_A.png plotcalchange_B.png plotcalchange_C.png row1.png')
    #os.system('convert +append plotcalchange_D.png plotcalchange_E.png plotcalchange_F.png row2.png')
    #os.system('convert +append plotcalchange_G.png plotcalchange_H.png plotcalchange_I.png row3.png')
    #os.system('convert +append plotcalchange_J.png plotcalchange_K.png plotcalchange_L.png row4.png')

    #os.system(f'convert -append row1.png row2.png row3.png row4.png figs_revised_{varname_in}_calchange.png')


def ensure_year_coord(ds, datstart=1940):
    if "time" not in ds: return ds
    t = ds["time"].values
    if np.issubdtype(t.dtype, np.integer):
        if (t.min() >= 1800) and (t.max() <= 2300) and np.all(np.diff(t) == 1):
            yrs = t
        elif np.all(np.diff(t) == 1) and (t.min() - datstart >= 1800):
            yrs = t - datstart
        else:
            yrs = datstart + np.arange(t.size, dtype=int)
        return ds.assign_coords(time=yrs)
    return ds

def sel_year_mean(da, years):
    if years is None: return da.mean("time")
    y0, y1 = years
    mask = ((da.time >= y0) & (da.time <= y1)).values
    return da.isel(time=mask).mean("time")

def model_mean_std(da, exclude_index=None):
    if exclude_index is None:
        return da.mean("model"), da.std("model")
    sel = np.arange(da.sizes["model"]) != exclude_index
    return da.isel(model=sel).mean("model"), da.isel(model=sel).std("model")

def frac_within_tolerance(da_models_pentad, ref_field_pentad, tol_days, exclude_index=None):
    tol_pentad = tol_days / 5.0
    comp = da_models_pentad if exclude_index is None else da_models_pentad.isel(
        model=np.arange(da_models_pentad.sizes["model"]) != exclude_index
    )
    diff = np.abs(comp - ref_field_pentad)
    return (diff <= tol_pentad).mean("model")

def to_land(da, land, thr=0.5):
    return da.where(land > thr)

def auto_xlim_from_lon(lon):
    # honour your grid convention
    lmin = float(lon.min()); lmax = float(lon.max())
    if lmax > 180:   # 0..360
        return (0, 360)
    else:
        return (-180, 180)
    
def pentad_to_doy(x):
    """Convert pentad index (1..72, possibly up to ~144 from 2-yr windows) to DOY.
       Multiply by 5 and wrap back to 1..365 for values >365."""
    y = x * 5.0
    return xr.where(y > 365.0, y - 365.0, y)

def circular_day_diff(a_doy, b_doy, period=365.0):
    """Minimal signed difference (a - b) on a circle [0, period]. Output in [-period/2, +period/2]."""
    d = (a_doy - b_doy + period/2.0) % period - period/2.0
    return d

def pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart):
    startearly=startyear_early-datastart
    endearly=endyear_early-datastart
    startlate=startyear_late-datastart
    endlate=endyear_late-datastart
    for i in np.arange(1,len(lons)):
        if lonmin >= lons[i-1] and lonmin < lons[i] :
            lonmin_ind=i-1
        if lonmax >= lons[i-1] and lonmax < lons[i] :
            lonmax_ind=i-1
    
    for i in np.arange(1,len(lats)):
        if latmin >= lats[i-1] and latmin < lats[i] :
            latmin_ind=i-1
        if latmax >= lats[i-1] and latmax < lats[i] :
            latmax_ind=i-1

    var1_change=np.nanmean(var1_in[startlate:endlate,latmin_ind:latmax_ind,lonmin_ind:lonmax_ind],axis=0)-np.nanmean(var1_in[startearly:endearly,latmin_ind:latmax_ind,lonmin_ind:lonmax_ind],axis=0)
    var2_change=np.nanmean(var2_in[startlate:endlate,latmin_ind:latmax_ind,lonmin_ind:lonmax_ind],axis=0)-np.nanmean(var2_in[startearly:endearly,latmin_ind:latmax_ind,lonmin_ind:lonmax_ind],axis=0)
    var1_change[(var1_change == 0)]=np.nan
    var2_change[(var2_change == 0)]=np.nan
    
    #precip_anntotal=precip_anntotal[latmin_ind:latmax_ind,lonmin_ind:lonmax_ind]
    
    #var2_change[(precip_anntotal < 100)]=np.nan

    ts_var1=var1_change.flatten()
    ts_var2=var2_change.flatten()

    bad = ~np.logical_or(np.isnan(ts_var1), np.isnan(ts_var2))

    ts_var1=np.compress(bad, ts_var1)  # array([  5.,   1.,   6.,  10.,   1.,   1.])
    ts_var2=np.compress(bad, ts_var2)  # array([ 4.,  4.,  5.,  6.,  1.,  8.])
    if len(ts_var1 > 10):
        correlation_out = pearsonr(ts_var1,ts_var2)[0]
    else:
        correlation_out=np.nan
        
    return correlation_out
def pattern_correlations_allmodels_ante_cum_revised(model_list,model_list_withmmm,lons,lats,startyear_early,endyear_early,startyear_late,endyear_late,datastart,lonmin,lonmax,latmin_tropics,latmax_tropics,latmin_nh,latmax_nh,fileout,data_dir,extra_filename):
    precip_sm_tropics_wet=[]
    precip_sm_nh_summer=[]
    precip_sm_tropics_dry=[]
    precip_sm_nh_winter=[]

    sm_start_sm_tropics_wet=[]
    sm_start_sm_nh_summer=[]
    sm_start_sm_tropics_dry=[]
    sm_start_sm_nh_winter=[]

    balance_sm_cum_tropics_wet=[]
    balance_sm_cum_nh_summer=[]
    balance_sm_cum_tropics_dry=[]
    balance_sm_cum_nh_winter=[]
    
    sm_sm_cum_tropics_wet=[]
    sm_sm_cum_nh_summer=[]
    sm_sm_cum_tropics_dry=[]
    sm_sm_cum_nh_winter=[]

    

    for z in np.arange(0,len(model_list_withmmm.values[:,0])):

        model=model_list_withmmm.iloc[z].values
        print(z,model)

        varname='mrsol'
        sm_wet, sm_dry, sm_ann, sm_jja,sm_calann,sm_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(varname,model,model_list,data_dir,extra_filename=extra_filename)
        varname='mrsolcum'
        sm_cum_wet, sm_cum_dry, sm_cum_ann, sm_cum_jja,sm_cum_calann,sm_cum_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(varname,model,model_list,data_dir,extra_filename=extra_filename)

        #varname='pr'
        #precip_wet, precip_dry, precip_ann, precip_jja,precip_calann,precip_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(varname,model,model_list,data_dir)

        #varname='evspsbl'
        #evap_wet, evap_dry, evap_ann, evap_jja,evap_calann,evap_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(varname,model,model_list,data_dir)
        #varname='mrro'
        #ro_wet, ro_dry, ro_ann, ro_jja,ro_calann,ro_winter,land_sea_trop,land_sea_nh=get_multi_model_data_wintersummer(varname,model,model_list,data_dir)
        sm_wet_start, sm_dry_start, sm_jja_start, sm_winter_start,land_sea=get_antecedent_wintersummer('mrsol',model,data_dir,extra_filename)
        #sm_wet_end, sm_dry_end, sm_jja_end, sm_winter_end=get_seasend_wintersummer(model,data_dir)

        
        #sm_cum_wet=sm_wet_end-sm_wet_start
        #sm_cum_jja=sm_jja_end-sm_jja_start
        #sm_cum_dry=sm_dry_end-sm_dry_start
        #sm_cum_winter=sm_winter_end-sm_winter_start

        #balance_wet=precip_wet-evap_wet-ro_wet
        #balance_jja=precip_jja-evap_jja-ro_jja
        #balance_dry=precip_dry-evap_dry-ro_dry
        #balance_winter=precip_winter-evap_winter-ro_winter

        #precip_anntotal=np.nanmean(precip_calann,axis=0)*86400*365

        #var1_in=copy.deepcopy(precip_wet)
        #var2_in=copy.deepcopy(sm_wet)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #precip_sm_tropics_wet.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(precip_jja)
        #var2_in=copy.deepcopy(sm_jja)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #precip_sm_nh_summer.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(precip_dry)
        #var2_in=copy.deepcopy(sm_dry)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #precip_sm_tropics_dry.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(precip_winter)
        #var2_in=copy.deepcopy(sm_winter)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #precip_sm_nh_winter.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))


        var1_in=copy.deepcopy(sm_wet_start)
        var2_in=copy.deepcopy(sm_wet)
        latmin=copy.deepcopy(latmin_tropics)
        latmax=copy.deepcopy(latmax_tropics)
        sm_start_sm_tropics_wet.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        var1_in=copy.deepcopy(sm_jja_start)
        var2_in=copy.deepcopy(sm_jja)
        latmin=copy.deepcopy(latmin_nh)
        latmax=copy.deepcopy(latmax_nh)
        sm_start_sm_nh_summer.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(sm_dry_start)
        #var2_in=copy.deepcopy(sm_dry)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #sm_start_sm_tropics_dry.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(sm_winter_start)
        #var2_in=copy.deepcopy(sm_winter)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #sm_start_sm_nh_winter.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))


        
        #var1_in=copy.deepcopy(balance_wet)
        #var2_in=copy.deepcopy(sm_cum_wet)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #balance_sm_cum_tropics_wet.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(balance_jja)
        #var2_in=copy.deepcopy(sm_cum_jja)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #balance_sm_cum_nh_summer.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        var1_in=copy.deepcopy(sm_wet)
        var2_in=copy.deepcopy(sm_cum_wet)
        latmin=copy.deepcopy(latmin_tropics)
        latmax=copy.deepcopy(latmax_tropics)
        sm_sm_cum_tropics_wet.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        var1_in=copy.deepcopy(sm_jja)
        var2_in=copy.deepcopy(sm_cum_jja)
        latmin=copy.deepcopy(latmin_nh)
        latmax=copy.deepcopy(latmax_nh)
        sm_sm_cum_nh_summer.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,startyear_early,startyear_late,endyear_early,endyear_late,datastart))


        #var1_in=copy.deepcopy(balance_dry)
        #var2_in=copy.deepcopy(sm_cum_dry)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #balance_sm_cum_tropics_dry.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(balance_winter)
        #var2_in=copy.deepcopy(sm_cum_winter)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #balance_sm_cum_nh_winter.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))
        
        #var1_in=copy.deepcopy(sm_dry)
        #var2_in=copy.deepcopy(sm_cum_dry)
        #latmin=copy.deepcopy(latmin_tropics)
        #latmax=copy.deepcopy(latmax_tropics)
        #sm_sm_cum_tropics_dry.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))

        #var1_in=copy.deepcopy(sm_winter)
        #var2_in=copy.deepcopy(sm_cum_winter)
        #latmin=copy.deepcopy(latmin_nh)
        #latmax=copy.deepcopy(latmax_nh)
        #sm_sm_cum_nh_winter.append(pattern_correlation(var1_in,var2_in,lonmin,lonmax,latmin,latmax,lons,lats,precip_anntotal,startyear_early,startyear_late,endyear_early,endyear_late,datastart))
        
    #model_list_withmmm['precip_sm_tropics_wet']=np.round(precip_sm_tropics_wet,2)
    #model_list_withmmm['precip_sm_nh_summer']=np.round(precip_sm_nh_summer,2)
    #model_list_withmmm['precip_sm_tropics_dry']=np.round(precip_sm_tropics_dry,2)
    #model_list_withmmm['precip_sm_nh_winter']=np.round(precip_sm_nh_winter,2)

    model_list_withmmm['sm_start_sm_tropics_wet']=np.round(sm_start_sm_tropics_wet,2)
    model_list_withmmm['sm_start_sm_nh_summer']=np.round(sm_start_sm_nh_summer,2)
    #model_list_withmmm['sm_start_sm_tropics_dry']=np.round(sm_start_sm_tropics_dry,2)
    #model_list_withmmm['sm_start_sm_nh_winter']=np.round(sm_start_sm_nh_winter,2)

    #model_list_withmmm['balance_sm_cum_tropics_wet']=np.round(balance_sm_cum_tropics_wet,2)
    #model_list_withmmm['balance_sm_cum_nh_summer']=np.round(balance_sm_cum_nh_summer,2)
    #model_list_withmmm['balance_sm_cum_tropics_dry']=np.round(balance_sm_cum_tropics_dry,2)
    #model_list_withmmm['balance_sm_cum_nh_winter']=np.round(balance_sm_cum_nh_winter,2)
    
    model_list_withmmm['sm_sm_cum_tropics_wet']=np.round(sm_sm_cum_tropics_wet,2)
    model_list_withmmm['sm_sm_cum_nh_summer']=np.round(sm_sm_cum_nh_summer,2)
    #model_list_withmmm['sm_sm_cum_tropics_dry']=np.round(balance_sm_cum_tropics_dry,2)
    #model_list_withmmm['sm_sm_cum_nh_winter']=np.round(balance_sm_cum_nh_winter,2)


    model_list_withmmm.to_csv(fileout)
def hstack_pdfs(pdf_files, out_pdf, gap_points=0):
    """
    Horizontally concatenate single-page PDFs into one page.

    pdf_files : list of filenames, in left-to-right order.
    gap_points : horizontal gap between panels (in points, 1 pt = 1/72 inch).
    """
    readers = [PdfReader(fn) for fn in pdf_files]
    pages = [r.pages[0] for r in readers]

    widths  = [float(p.mediabox.width) for p in pages]
    heights = [float(p.mediabox.height) for p in pages]

    total_width  = sum(widths) + gap_points * (len(pages) - 1)
    max_height   = max(heights)

    writer = PdfWriter()
    new_page = writer.add_blank_page(width=total_width, height=max_height)

    x = 0.0
    for p, w, h in zip(pages, widths, heights):
        # place each page at the bottom, left-to-right
        new_page.merge_translated_page(p, tx=x, ty=0)
        x += w + gap_points

    with open(out_pdf, "wb") as f_out:
        writer.write(f_out)


def vstack_pdfs(pdf_files, out_pdf, gap_points=0):
    """
    Vertically stack single-page PDFs into one page (first = top).

    pdf_files : list of filenames, in top-to-bottom order.
    gap_points : vertical gap between panels (in points, 1 pt = 1/72 inch).
    """
    readers = [PdfReader(fn) for fn in pdf_files]
    pages = [r.pages[0] for r in readers]

    widths  = [float(p.mediabox.width) for p in pages]
    heights = [float(p.mediabox.height) for p in pages]

    max_width   = max(widths)
    total_height = sum(heights) + gap_points * (len(pages) - 1)

    writer = PdfWriter()
    new_page = writer.add_blank_page(width=max_width, height=total_height)

    y = total_height
    for p, w, h in zip(pages, widths, heights):
        y -= h  # move down by the panel height
        new_page.merge_translated_page(p, tx=0, ty=y)
        y -= gap_points  # then subtract the gap

    with open(out_pdf, "wb") as f_out:
        writer.write(f_out)

def trop_correlations_mmm(sm_cum_xr, sm_xr, detrend_flag=0, mmm_flag=0, model_ind=None, startyear=1940, endyear=2090):
    """Calculate dominant season and correlation maps for a given model or ensemble mean."""
    if mmm_flag == 1:
        sm_cum_xr = sm_cum_xr.isel(model=slice(1, None)).mean(dim='model').sel(time=slice(startyear, endyear))
        sm_xr = sm_xr.isel(model=slice(1, None)).mean(dim='model').sel(time=slice(startyear, endyear))
    else:
        sm_cum_xr = sm_cum_xr.isel(model=model_ind).sel(time=slice(startyear, endyear))
        sm_xr = sm_xr.isel(model=model_ind).sel(time=slice(startyear, endyear))

    sm_wet_total = sm_xr['var_wet']
    sm_wet_cum = sm_cum_xr['var_wet']
    sm_dry_cum = sm_cum_xr['var_dry']
    
    lons=sm_cum_xr['lon'].values
    lats=sm_cum_xr['lat'].values
    land_sea=sm_cum_xr['land_sea']
    

    if detrend_flag == 1:
        sm_wet_total = detrend_da(sm_wet_total)
        sm_wet_cum = detrend_da(sm_wet_cum)
        sm_dry_cum = detrend_da(sm_dry_cum)
        

    land_sea = sm_cum_xr['land_sea']
    corr_maps = [
        correlation_map_xarray(sm_xr['var_wet'], sm_cum_xr['var_wet'], '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag),
        correlation_map_xarray(sm_xr['var_wet'], sm_cum_xr['var_dry'], '', '', land_sea, lons, lats, figflag=0, detrend_flag=detrend_flag)
    ]
    all_corrs = xr.concat(corr_maps, dim='season')
    all_corrs = all_corrs.assign_coords(season=('season', ['wet', 'dry']))

    all_corrs_safe = all_corrs.fillna(-999)
    season_index = all_corrs_safe.argmax(dim='season')
    season_index = season_index.where(~all_corrs.isnull().all(dim='season')).where(land_sea)


    return xr.Dataset({
        "correlations_all_seasons": all_corrs,
        "land_sea":land_sea
    })

def plot_corr_trop_growingseason(
    ds_out,
    season,
    title=None,
    figname="myplot.png",
    lon_ticks=None,
    lat_ticks=None,
    show_lon_labels=True,
    show_lat_labels=True,
    show_outline=True,
    panel_label=None,
    panel_label_pos=(-0.08, 1.02),
    figsize=(3.44, 3.44),
    fs=6,
):
    # -------------------------------
    # Title
    # -------------------------------
    if title is None:
        title = (
            "Variance Explained of Growing Season Soil Moisture\n"
            f"by {season.upper()} Cumulated Soil Moisture"
        )

    # -------------------------------
    # Collapse models if present
    # -------------------------------
    if "model" in ds_out.dims:
        ds_out = ds_out.mean(dim="model")

    # -------------------------------
    # Compute signed r^2 (%)
    # -------------------------------
    r = ds_out["correlations_all_seasons"].sel(season=season)
    signed_r2 = np.sign(r) * (r ** 2) * 100
    signed_r2 = signed_r2.where(signed_r2 >= 0)

    # tropics-like band (you had -40 to 40 in name, but set ylim -45, 45 later)
    signed_r2_band = signed_r2.sel(lat=slice(-40, 40))

    # coords
    lon = signed_r2_band["lon"].values
    lat = signed_r2_band["lat"].values
    ylim = (-40, 40)

    # -------------------------------
    # Figure and main plot
    # -------------------------------
    fig, ax = plt.subplots(
        figsize=figsize,
        dpi=300,
        subplot_kw={"projection": ccrs.PlateCarree()},
    )

    lon2d, lat2d = np.meshgrid(lon, lat)

    cmap = cm.get_cmap("YlOrRd").copy()
    cmap.set_bad(color="lightgrey")

    mesh = ax.pcolormesh(
        lon2d,
        lat2d,
        signed_r2_band.values,
        cmap=cmap,
        vmin=0,
        vmax=50,
        shading="auto",
        transform=ccrs.PlateCarree(),
    )

    ax.set_ylim(ylim)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf"${abs(int(lab_lon))}^\circ$W")
            elif lab_lon > 0:
                lon_labels.append(rf"${int(lab_lon)}^\circ$E")
            else:
                lon_labels.append(r"$0^\circ$")
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf"${abs(int(lat_val))}^\circ$S")
            elif lat_val > 0:
                lat_labels.append(rf"${int(lat_val)}^\circ$N")
            else:
                lat_labels.append(r"$0^\circ$")
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)

    # -------------------------------
    # Panel label (only if non-empty)
    # -------------------------------
    if panel_label is not None and str(panel_label).strip() != "":
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontweight="bold",
            fontsize=6,
            clip_on=False,
        )

    # -------------------------------
    # Axes position and invisible anchors
    # -------------------------------
    ax.set_position([0.12, 0.25, 0.76, 0.50])
    ax.text(-0.3, 0.5, "X", transform=ax.transAxes, alpha=0.0)
    ax.text(0.9, 0.5, "X", transform=ax.transAxes, alpha=0.0)

    # -------------------------------
    # Colourbar under the map
    # -------------------------------
    cbar = fig.colorbar(
        mesh,
        ax=ax,
        orientation="horizontal",
        pad=0.08,
        fraction=0.03,
    )
    cbar.set_label("Variance Explained (%)", fontsize=6)
    cbar.ax.tick_params(labelsize=6)

    # -------------------------------
    # Geography / regions
    # -------------------------------
    ax.add_feature(cfeature.OCEAN, facecolor="lightblue", zorder=2)
    ax.add_feature(cfeature.COASTLINE, linewidth=1, edgecolor="black", alpha=0.5)
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)

    regions = gpd.read_file(
        "/Users/emily/eggbox/new_documents/drought_paper_2/srx/srx_regions_annotated.shp"
    )
    regions_band = regions[
        (regions.geometry.centroid.y >= ylim[0])
        & (regions.geometry.centroid.y <= ylim[1])
    ]
    regions_band.boundary.plot(
        ax=ax,
        transform=ccrs.PlateCarree(),
        edgecolor="black",
        linewidth=0.8,
        alpha=0.6,
    )
    #for _, row in regions_band.iterrows():
    #    if pd.notnull(row.get("Acronym")):
    #        centroid = row.geometry.centroid
    #        ax.text(
    #            centroid.x,
    #            centroid.y,
    #            row["Acronym"],
    #            fontsize=5,
    #            ha="center",
    #            color="black",
    #        )

    ax.set_title(title, fontsize=fs)
    ax.set_ylim(ylim)

    fig.savefig(figname, dpi=300, bbox_inches="tight", pad_inches=0.0)
    plt.close(fig)
def season_diff_and_masks(varname, precip_ref=None, extra_filename='mrsol', era_flag=0):
    """
    Load seasonal data for varname and compute:
      - Tropics: wet minus dry (growing - non-growing)
      - NH extratropics: JJA minus winter (growing - non-growing)
    Returns dict with fields needed for plotting and masking.
    """
    (var_wet, var_dry, var_ann, var_jja, var_calann, var_winter,
     land_sea_trop, land_sea_nh) = get_multi_model_data_wintersummer(
        varname, model, model_list, data_dir, extra_filename=extra_filename, era_flag=era_flag
    )

    wet_change = np.nanmean(var_wet[startearly:endearly, :, :],   axis=0) - np.nanmean(var_dry[startearly:endearly, :, :],    axis=0)
    jja_change = np.nanmean(var_jja[startearly:endearly, :, :],   axis=0) - np.nanmean(var_winter[startearly:endearly, :, :], axis=0)

    out = {
        "wet_change": wet_change,
        "jja_change": jja_change,
        "ann_mean":   np.nanmean(var_ann,    axis=0),
        "calann_mean":np.nanmean(var_calann, axis=0),
        "lon_nh": lon_nh, "lat_nh": lat_nh,
        "lon_trop": lon_trop, "lat_trop": lat_trop,
    }

    if precip_ref is not None:
        out["precip_ann_mean"]    = precip_ref["ann_mean"]
        out["precip_calann_mean"] = precip_ref["calann_mean"]

    return out


def apply_masks_for_plot(varname, diffs, precip_ref_for_masks=None):
    """
    Apply masks/unit conversions for plotting.
    - For precipitation: convert to mm/day; mask where annual total < 100 mm/yr.
    - For rsds/hurs: mask based on precip annual totals (from precip_ref_for_masks).
    """
    if varname == 'pr':
        # Convert from kg m-2 s-1 to mm/day
        wet_change_plot = 86400.0 * diffs["wet_change"]
        jja_change_plot = 86400.0 * diffs["jja_change"]

        # Annual totals from this precip field
        ann_mm_per_yr    = 86400.0 * 365.0 * diffs["ann_mean"]
        calann_mm_per_yr = 86400.0 * 365.0 * diffs["calann_mean"]

        wet_change_plot[ann_mm_per_yr < 100]    = np.nan
        jja_change_plot[calann_mm_per_yr < 100] = np.nan

        wet_change_plot = np.where(np.isnan(wet_change_plot), 0, wet_change_plot)
        jja_change_plot = np.where(np.isnan(jja_change_plot), 0, jja_change_plot)

        vmin, vmax  = -10, 10
        cmap        = cm_seismic_r
        cbar_label  = 'Difference (mm/day)'

    else:
        if precip_ref_for_masks is None:
            raise ValueError("precip_ref_for_masks must be provided for non-precip variables")

        prec_ann    = precip_ref_for_masks["ann_mean"]
        prec_calann = precip_ref_for_masks["calann_mean"]

        wet_change_plot = copy.deepcopy(diffs["wet_change"])
        jja_change_plot = copy.deepcopy(diffs["jja_change"])

        ann_mm_per_yr    = 86400.0 * 365.0 * prec_ann
        calann_mm_per_yr = 86400.0 * 365.0 * prec_calann

        wet_change_plot[ann_mm_per_yr < 100]    = np.nan
        jja_change_plot[calann_mm_per_yr < 100] = np.nan

        wet_change_plot = np.where(np.isnan(wet_change_plot), 0, wet_change_plot)
        jja_change_plot = np.where(np.isnan(jja_change_plot), 0, jja_change_plot)

        if varname == 'rsds':
            vmin, vmax = -200, 200
            cmap = cm_seismic
            cbar_label = 'Difference (W/m²)'
        elif varname == 'hurs':
            vmin, vmax = -40, 40
            cmap = cm_seismic
            cbar_label = 'Difference (%)'
        else:
            raise ValueError("Unexpected varname")

    return wet_change_plot, jja_change_plot, vmin, vmax, cmap, cbar_label


def plot_two_panels(title_top, tropics_field, nh_field, cmap, vmin, vmax, cbar_label,
                    lon_trop, lat_trop, lon_nh, lat_nh, xlim_in, outname_pair,
                    letter_label='',panel_label_pos=(-0.2,1.1),figsize=(3.44,3.44),
                    colorbar_pad_x=0.45,colorbar_label='Difference'):
    """
    Two stacked panels:
      - top: NH extratropics (40–90) with title
      - bottom: Tropics (−40–40) with horizontal colorbar
    """
    plt.rcParams.update({"font.size": 6})
    just_left_pad=True
    show_lon_labels=False
    show_lat_labels=True
    lon_ticks=np.arange(-180,181,60)
    lat_ticks=np.arange(60,90,30)

    # Top (NH extratropics)
    plt.clf()
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    plt.title(title_top,fontsize=6)
    plt.pcolormesh(lon_nh, lat_nh, nh_field, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.75)
    plt.xlim(xlim_in); plt.ylim(40, 90)
    # finer outline
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)
    panel_label=f'{letter_label.lower()}.'
    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )
    
    
    ax.coastlines(); ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    ax.set_position([0.12, 0.12, 0.76, 0.76])

    
    
    #old colorbar code
    #cbar = fig.colorbar(
    #    pcm,
    #    ax=ax,
    #    orientation='horizontal',
    #    pad=0.1,      # distance between map and bar
     #   fraction=0.03  # thickness: smaller = thinner bar
    #)
    #cbar.set_label(colorbar_label, fontsize=6)
    #cbar.ax.tick_params(labelsize=6)


    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    fig.savefig('nh.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    
    #plt.tight_layout(); plt.savefig('tmp1.png', bbox_inches="tight", pad_inches=0.02)
    
    # Bottom (Tropics)
    show_lon_labels=True
    show_lat_labels=True
    lon_ticks=np.arange(-180,181,60)
    lat_ticks=np.arange(-30,31,30)

    plt.clf()
    fig = plt.figure(figsize=figsize, dpi=300)
    ax = plt.axes(projection=ccrs.PlateCarree())
    plt.pcolormesh(lon_trop, lat_trop, tropics_field, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.75)
    plt.xlim(xlim_in); plt.ylim(-40, 40)
    #plt.colorbar(shrink=0.75, orientation='horizontal', label=cbar_label)
    if 'geo' in ax.spines:
        ax.spines['geo'].set_linewidth(0.1)

    # -------------------------------
    # Longitude / latitude ticks
    # -------------------------------
    if lon_ticks is None:
        lon_min, lon_max = lon.min(), lon.max()
        lon_start = np.ceil(lon_min / 20.0) * 20.0
        lon_end   = np.floor(lon_max / 20.0) * 20.0
        lon_ticks = np.arange(lon_start, lon_end + 1e-6, 20.0)

    if lat_ticks is None:
        lat_min, lat_max = ylim
        lat_start = np.ceil(lat_min / 20.0) * 20.0
        lat_end   = np.floor(lat_max / 20.0) * 20.0
        lat_ticks = np.arange(lat_start, lat_end + 1e-6, 20.0)

    # -------- Longitudes --------
    if show_lon_labels:
        ax.set_xticks(lon_ticks, crs=ccrs.PlateCarree())
        lon_labels = []
        for lon_val in lon_ticks:
            lab_lon = ((lon_val + 180.0) % 360.0) - 180.0
            if lab_lon < 0:
                lon_labels.append(rf'${abs(int(lab_lon))}^\circ$W')
            elif lab_lon > 0:
                lon_labels.append(rf'${int(lab_lon)}^\circ$E')
            else:
                lon_labels.append(r'$0^\circ$')
        ax.set_xticklabels(lon_labels)
    else:
        ax.set_xticks([])
        ax.set_xticklabels([])

    # -------- Latitudes ---------
    if show_lat_labels:
        ax.set_yticks(lat_ticks, crs=ccrs.PlateCarree())
        lat_labels = []
        for lat_val in lat_ticks:
            if lat_val < 0:
                lat_labels.append(rf'${abs(int(lat_val))}^\circ$S')
            elif lat_val > 0:
                lat_labels.append(rf'${int(lat_val)}^\circ$N')
            else:
                lat_labels.append(r'$0^\circ$')
        ax.set_yticklabels(lat_labels)
    else:
        ax.set_yticks([])
        ax.set_yticklabels([])

    # thin ticks + 6pt labels
    ax.tick_params(labelsize=6, width=0.1)
    panel_label='  '
    # panel label (only if non-empty)
    if panel_label is not None and str(panel_label).strip() != '':
        ax.text(
            panel_label_pos[0],
            panel_label_pos[1],
            panel_label,
            transform=ax.transAxes,
            ha='left',
            va='top',
            fontweight='bold',
            fontsize=6,
            clip_on=False,
        )
    
    
    
    
    ax.coastlines(); ax.add_feature(cfeature.OCEAN, facecolor='lightblue', zorder=2)
    
    ax.set_position([0.12, 0.12, 0.76, 0.76])
    ax.text(-0.3, 0.5, 'X', transform=ax.transAxes, alpha=0.0)
    ax.text( 0.9, 0.5, 'X', transform=ax.transAxes, alpha=0.0)

    fig.savefig('trop.pdf', dpi=300, bbox_inches='tight', pad_inches=0.0)
    
    make_change_colorbar(
    'change_colorbar.pdf',
    vmin=vmin,
    vmax=vmax,
    cmap=cmap,
    label=colorbar_label,
    width_in=figsize[0],    # match your panel or row width
    height_in=0.6,   # enough room for bar + ticks + label
    fontsize=6,
    # ticks=np.arange(-20, 21, 10),
    pad_x_in=colorbar_pad_x,   # small left/right pad.
    pad_y_in=0.0,    # no extra vertical pad
    just_left_pad=just_left_pad
    )
    
    vstack_pdfs(['nh.pdf','trop.pdf'],'tmp.pdf')
    vstack_pdfs(['tmp.pdf','change_colorbar.pdf'],f'plot_{letter_label.lower()}.pdf',gap_points=5)

def smcum_load_and_average(extra_filename='mrsol', era_flag=1, use_alt_model_list=False):
    """
    Load sm_cum seasonal data and average over the early window (1980–2000).
    era_flag default=1 here in case your loader needs to include ERA for sm_cum.
    """
    ml_to_use = model_list if not use_alt_model_list else pds.read_csv(
        os.path.join(data_dir, 'model_list_mrros_only.csv'), header=None
    )

    (sm_wet, sm_dry, sm_ann, sm_jja, sm_calann, sm_winter,
     land_sea_trop, land_sea_nh) = get_multi_model_data_wintersummer(
        'sm_cum', model, ml_to_use, data_dir, extra_filename=extra_filename, era_flag=era_flag
    )

    sm_summer_plot = np.nanmean(sm_jja[startearly:endearly, :, :], axis=0)  # NH growing
    sm_wet_plot    = np.nanmean(sm_wet[startearly:endearly, :, :], axis=0)  # Tropics growing
    return sm_summer_plot, sm_wet_plot
