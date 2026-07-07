import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os



def _to_numpy(x):
    import torch
    import polars as pl 
    if  isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    elif isinstance(x, pl.DataFrame):
        x = x.to_numpy()
    return x.squeeze()



def my_binned_statistic(x, y, 
                        func,
                        bins = 10, 
                        include_counts=False
                        ):
    #same as scipy.stats.binned_statistic, but func can return also non scalar
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if np.isscalar(bins):
        bins = np.linspace(x.min(), x.max(), bins+1)
    else:
        bins = np.asarray(bins)
    
    Nbins = len(bins) - 1
    bin_idx = np.digitize(x, bins = bins) - 1
    values = [None for _ in range(Nbins)]
    counts = np.zeros(Nbins, dtype=int)              
    for i in range(Nbins):
        select = bin_idx == i
        if np.any(select):
            values[i] = func(y[select])
            counts[i] = np.sum(select)
        else:
            values[i] = func(np.full(y.shape, np.nan))        
    if include_counts:
        return bins, np.asarray(values), counts
    else:
        return bins, np.asarray(values)
    

def my_binned_statistic_2d(x, y, z, func, 
                           xbins =10, ybins =10,
                           include_counts=False,
                           ):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    if np.isscalar(xbins):
        xedges = np.linspace(x.min(), x.max(), xbins+1)
    else:
        xedges = np.asarray(xbins, dtype=float)

    if np.isscalar(ybins):
        yedges = np.linspace(y.min(), y.max(), ybins+1)
    else:
        yedges = np.asarray(ybins, dtype=float)

    Nx, Ny = len(xedges)-1, len(yedges)-1

    xi = np.digitize(x, bins=xedges) - 1
    yi = np.digitize(y, bins=yedges) - 1

    values = [[None for _ in range(Ny)] for _ in range(Nx)]
    counts = np.zeros((Nx, Ny), dtype=int)

    for i in range(Nx):
        for j in range(Ny):
            select= (xi == i) & (yi == j)
            if np.any(select):
                values[i][j] = func(z[select])
                counts[i, j] = np.sum(select)
            else:
                values[i][j] = func(np.full(z.shape, np.nan))

    if include_counts:
        return xedges, yedges, np.asarray(values), counts
    else:
        return xedges, yedges, np.asarray(values)


def get_binned_quantiles(x, y, 
                         bins = 10, 
                         quantiles = [0.05, 0.16, 0.5, 0.84, 0.95],
                         include_counts=False):
    
    quantile_func = lambda x:  np.quantile(x, quantiles)
    return my_binned_statistic(x, y, func=quantile_func,
                               bins = bins,
                               include_counts=include_counts)



def density_plot_kde(x, 
                 y,
                 levels=(0.68, 0.90),
                 gridsize=200,
                 n_grid_x = None,
                 n_grid_y = None,
                 ax=None,
                 fill_levels = False,
                 ymin = None,
                 ymax  = None,
                 xmin = None, 
                 xmax = None,
                 **kwargs):
    from scipy.stats import gaussian_kde
    x = np.asarray(x)
    y = np.asarray(y)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    
    if ax is None:
        fig, ax = plt.subplots()
    
    levels = np.asarray(levels)
    
    values = np.vstack([x, y])
    kde = gaussian_kde(values)
    n_grid_x = n_grid_x or gridsize
    n_grid_y = n_grid_y or gridsize

    if xmin is None:
        xmin = x.min()
    if xmax is None:
        xmax = x.max()
    if ymin is None:
        ymin = y.min()
    if ymax is None:
        ymax = y.max()
    xx, yy = np.meshgrid(
        np.linspace(xmin, xmax, n_grid_x),
        np.linspace(ymin, ymax, n_grid_y),)
    grid_values = np.vstack([xx.ravel(), yy.ravel()])
    zz = kde(grid_values).reshape(xx.shape)
    z_sorted = np.sort(zz.ravel())[::-1]
    z_cumsum = np.cumsum(z_sorted)
    z_cumsum /= z_cumsum[-1]
    density_levels = []
    for level in levels:
        idx = np.searchsorted(z_cumsum, level)
        density_levels.append(z_sorted[idx])

    density_levels = np.sort(density_levels)

    if fill_levels:
        filled_levels = np.r_[density_levels, zz.max()]
        print(filled_levels)
        ax.contourf(
                xx,
                yy,
                zz,
                levels=filled_levels,
                **kwargs,
        )
    else:
        ax.contour(xx,
                   yy,
                   zz,
                   levels=density_levels,
                   **kwargs,)

    return ax


def density_plot(x,
                y,
                levels=(0.68, 0.90),
                gridsize=200,
                n_grid_x=None,
                n_grid_y=None,
                ax=None,
                ymin=None,
                ymax=None,
                xmin=None,
                xmax=None,
                smoothing=1.5,
                fill_levels = False,
                **kwargs):
    from scipy.ndimage import gaussian_filter
    x = np.asarray(x)
    y = np.asarray(y)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    if ax is None:
        fig, ax = plt.subplots()

    levels = np.asarray(levels)

    n_grid_x = n_grid_x or gridsize
    n_grid_y = n_grid_y or gridsize

    if xmin is None:
        xmin = x.min()
    if xmax is None:
        xmax = x.max()
    if ymin is None:
        ymin = y.min()
    if ymax is None:
        ymax = y.max()
    H, xedges, yedges = np.histogram2d(
        x,
        y,
        bins=(n_grid_x, n_grid_y),
        range=((xmin, xmax), (ymin, ymax)),
    )
    H = gaussian_filter(H, sigma=smoothing)
    zz = H.T

    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
    xx, yy = np.meshgrid(xcenters, ycenters)

    # Convert requested enclosed fractions into density thresholds
    z_sorted = np.sort(zz.ravel())[::-1]
    z_sorted = z_sorted[z_sorted > 0]

    z_cumsum = np.cumsum(z_sorted)
    z_cumsum /= z_cumsum[-1]

    density_levels = []
    for level in levels:
        idx = np.searchsorted(z_cumsum, level)
        idx = min(idx, len(z_sorted) - 1)
        density_levels.append(z_sorted[idx])

    density_levels = np.sort(density_levels)
    
    if fill_levels:
        filled_levels = np.r_[density_levels, zz.max()]
        print(filled_levels)
        ax.contourf(
                xx,
                yy,
                zz,
                levels=filled_levels,
                **kwargs,
        )


    else:
        ax.contour(
                xx,
                yy,
                zz,
                levels=density_levels,
                **kwargs,
    )
    return ax


def get_metric(true, predicted, metric = "completeness"):

    true = _to_numpy(true).astype(bool)
    predicted = _to_numpy(predicted).astype(bool)

    tp = np.logical_and(true, predicted).astype(int).sum()
    fn = np.logical_and(true,  ~predicted).astype(int).sum()
    fp = np.logical_and(~true, predicted).astype(int).sum()

    if metric == "count":
        statistic = tp

    elif metric == "completeness":
        statistic = tp/(tp+fn) if (tp+fn) > 0 else np.nan

    elif metric == "precision":
        statistic = tp/(tp+fp) if (tp+fp) > 0 else np.nan

    elif metric == "count_true":
        statistic = tp + fn
    
    elif metric == "count_predicted":
        statistic = tp + fp

    return statistic
    
