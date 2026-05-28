import numpy as np
import os
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import polars as pl 

from utility import load_utility as lu
from utility import utility
from utility import save_utility as su
from ml import preprocessing




def pair_lowest_correlation(color_list, corr_matrix, use_abs=True):
    """
    Pair each color with the available color having the lowest correlation.

    Parameters
    ----------
    color_list : list[str]
        Color feature names.

    corr_matrix : pl.DataFrame
        Polars correlation matrix.
        Assumes rows and columns follow the same feature order.

    use_abs : bool
        If True, choose correlation closest to zero.
        If False, choose most negative correlation.

    Returns
    -------
    pairs : list[tuple[str, str, float]]
        Each tuple is (color_1, color_2, correlation).
    """

    color_list = list(color_list)


    corr_sub = corr_matrix.select(color_list).to_numpy()

    name_to_idx = {name: i for i, name in enumerate(color_list)}

    remaining = list(color_list)
    pairs = []

    while len(remaining) >= 2:
        color_1 = remaining.pop(0)
        i = name_to_idx[color_1]

        remaining_indices = [name_to_idx[c] for c in remaining]

        corr_values = corr_sub[i, remaining_indices]

        if use_abs:
            best_pos = np.nanargmin(np.abs(corr_values))
        else:
            best_pos = np.nanargmin(corr_values)

        color_2 = remaining[best_pos]
        j = name_to_idx[color_2]

        corr = corr_sub[i, j]

        pairs.append((color_1, color_2))

        remaining.remove(color_2)

    return pairs

def get_axis_lim(values, nsigma = 2.5):
    median = np.nanmedian(values)
    sigma = np.nanstd(values)
    return median - nsigma * sigma, median + nsigma * sigma 


features_to_use = lu.read_ranked_features(Nmax = 70, max_correlation = 0.95,  replace_diff_names=False)[1:]
corr_matrix = pl.read_csv("exploration/output/correlation.csv")

df, features = lu.load_data(extra_columns=["object_id_euclid","TARGETID_desi", "SPECTYPE_desi"])
err_col_name = ["magerr_detection_total_ebv_euclid"]

df = preprocessing.filter_low_SNR(df, err_col_name, snr_min=50)
df = df.with_columns(lu._get_label_column_expr("multilabel"))


agn_mask = (df["label"] ==2).to_numpy()
gal_mask = (df["label"] ==1).to_numpy()
star_mask = (df["label"] ==0).to_numpy()
point_mask = (df["mag_detection_total_ebv_euclid"] <= 22.5).to_numpy()
point_mask = point_mask & (df["mumax_minus_mag_euclid"] <= -2.6).to_numpy()


levels = (0.5, 0.68, 0.90)
nsigma = 2.7

""" for fwhm in (1,2,3,4):

    save_directory = su.get_save_directory(__file__, f"colors_plot/{fwhm}fwhm")
    color_list = [f for f in features if f"{fwhm}fwhm_aper_euclid" in f and "diff" not in f and "err_" not in f]
    pairs = pair_lowest_correlation(color_list, corr_matrix=corr_matrix)

    for i, (color1, color2) in enumerate(pairs):
       

        xmin, xmax = get_axis_lim(df[color1].to_numpy(), nsigma = nsigma)
        ymin, ymax = get_axis_lim(df[color2].to_numpy(), nsigma = nsigma)

        ax = utility.scatter_density_plot(df[color1].to_numpy(), df[color2].to_numpy(),
                                     levels = None, s = 0.0009, color = "k",
                                    )
        ax = utility.scatter_density_plot(df.filter(gal_mask)[color1].to_numpy(), 
                                     df.filter(gal_mask)[color2].to_numpy(),
                                     levels = levels,
                                     ax = ax, 
                                     xmin = xmin, xmax = xmax,
                                     ymin = ymin, ymax = ymax,
                                     s = 0.2, color = "red", 
                                     contour_kwargs= {"colors" : "firebrick",
                                                     "linestyles" : ["--", "-"],
                                                     "linewidths" : 1.5})
        ax = utility.scatter_density_plot(df.filter(star_mask)[color1].to_numpy(), 
                                     df.filter(star_mask)[color2].to_numpy(),
                                     levels = levels,
                                     ax = ax,
                                     xmin = xmin, xmax = xmax,
                                     ymin = ymin, ymax = ymax,
                                     s = 0.3, color = "goldenrod", 
                                     contour_kwargs= {"colors" : "darkgoldenrod",
                                                     "linestyles" : ["--", "-"],
                                                     "linewidths" : 1.5})
        ax = utility.scatter_density_plot(df.filter(agn_mask)[color1].to_numpy(), 
                                     df.filter(agn_mask)[color2].to_numpy(),
                                     levels = levels,
                                     ax = ax,
                                     xmin = xmin, xmax = xmax,
                                     ymin = ymin, ymax = ymax,
                                     s = 0.3, color = "blue", 
                                     contour_kwargs= {"colors" : "navy",
                                                     "linestyles" : ["--", "-"],
                                                     "linewidths" : 1.5})
        

        
        xlabel = color1.replace("_aper_euclid", "").replace(f"_{fwhm}fwhm", "")
        ylabel = color2.replace("_aper_euclid", "").replace(f"_{fwhm}fwhm", "")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(xmin, xmax)

        filename = f"{ylabel}_vs_{xlabel}.png"

        plt.savefig(os.path.join(save_directory, filename), dpi=400, bbox_inches ="tight") """

Ncolors = 5
Ncomb = 5
save_directory = su.get_save_directory(__file__, f"colors_plot/point_like")
color_list = [f for f in features_to_use if f"1fwhm_aper_euclid" in f and "diff" not in f and "err_" not in f]
for i in range(Ncolors):
    print(f"working on color N: {i}", flush = True)
    color1 = color_list[i]
    color2_list = color_list[i+1:]
    for j in range(min(Ncomb, len(color2_list))):
        color2 = color2_list[j]
        xmin, xmax = get_axis_lim(df[color1].to_numpy(), nsigma = nsigma)
        ymin, ymax = get_axis_lim(df[color2].to_numpy(), nsigma = nsigma)

        fig, ax = plt.subplots()
        ax.scatter(df[color1], df[color2],  s = 0.0015, color = "k")
        #ax = utility.density_plot(df.filter(gal_mask)[color1].to_numpy(), 
        #                             df.filter(gal_mask)[color2].to_numpy(),
        #                             levels = levels,
        #                             ax = ax, 
        #                             xmin = xmin, xmax = xmax,
        #                             ymin = ymin, ymax = ymax,
        #                             **{"colors" : "firebrick",
        #                                "linestyles" : [":", "--", "-"],
        #                                "linewidths" : 1.5})
        
        ax = utility.density_plot(df.filter(point_mask)[color1].to_numpy(), 
                                     df.filter(point_mask)[color2].to_numpy(),
                                     levels = levels,
                                     ax = ax,
                                     xmin = xmin, xmax = xmax,
                                     ymin = ymin, ymax = ymax,
                                     **{"colors" : "goldenrod",
                                              "linestyles" : [":", "--", "-"],
                                              "linewidths" : 1.5})
        ax.scatter(df.filter(agn_mask)[color1].to_numpy(), 
                            df.filter(agn_mask)[color2].to_numpy(),
                            s = 0.3, color = "blue")
        
        xlabel = color1.replace("_aper_euclid", "").replace(f"_1fwhm", "")
        ylabel = color2.replace("_aper_euclid", "").replace(f"_1fwhm", "")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        
        ax.set_ylim(ymin, ymax)
        ax.set_xlim(xmin, xmax)

        filename = f"{ylabel}_vs_{xlabel}.png"
        plt.savefig(os.path.join(save_directory, filename), dpi=400, bbox_inches ="tight") 
