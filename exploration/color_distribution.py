import numpy as np 
import polars as pl 
import os
import matplotlib.pyplot as plt
import numpy as np
from ml import preprocessing
from utility import load_utility as lu, save_utility as su



colors = ["u_ext_megacam_1fwhm_aper_euclid-g_ext_hsc_1fwhm_aper_euclid",
        "g_ext_hsc_1fwhm_aper_euclid-r_ext_megacam_1fwhm_aper_euclid",
        "r_ext_megacam_1fwhm_aper_euclid-i_ext_panstarrs_1fwhm_aper_euclid",
        "i_ext_panstarrs_1fwhm_aper_euclid-z_ext_hsc_1fwhm_aper_euclid",
        "z_ext_hsc_1fwhm_aper_euclid-y_1fwhm_aper_euclid",
        "y_1fwhm_aper_euclid-j_1fwhm_aper_euclid",
        "j_1fwhm_aper_euclid-h_1fwhm_aper_euclid",]


config = {"SNR_min": 50,
          "FILL_NAN_VALUES" : False,
          "features_to_use" : colors}

save_directory_plot = su.get_save_directory(__file__, "plot_temporary")
snr_min = 50

df, features = lu.load_data(fwhm_values=(1,), extra_columns=["TARGETID_desi", "SPECTYPE_desi"])


df = preprocessing.clean_data(df, config)
df = df.with_columns(lu._get_label_column_expr("multilabel"))


kwargs_unlabel = {"c" : "k", "s":4}
kwargs_star = {"c" : "gold", "s":5}
kwargs_gal = {"c" : "crimson", "s":5}
kwargs_qso = {"c" : "blue", "s":5}

mean = df.mean()
std = df.std()


for i, (color1, color2) in enumerate(zip(colors[:-1], colors[1:])):
    fig, ax = plt.subplots()
    ax.scatter(df.filter(pl.col("label")==-1).select(color1),df.filter(pl.col("label")==-1).select(color2), **kwargs_unlabel)
    ax.scatter(df.filter(pl.col("label")==0).select(color1),df.filter(pl.col("label")==0).select(color2), **kwargs_star)
    ax.scatter(df.filter(pl.col("label")==1).select(color1),df.filter(pl.col("label")==1).select(color2), **kwargs_gal)
    ax.scatter(df.filter(pl.col("label")==2).select(color1),df.filter(pl.col("label")==2).select(color2), **kwargs_qso)
    ax.set_xlabel(color1)
    ax.set_ylabel(color2)
    xmin = mean.select(color1).row(0)[0]-3*std.select(color1).row(0)[0]
    xmax = mean.select(color1).row(0)[0]+3*std.select(color1).row(0)[0]
    ymin = mean.select(color2).row(0)[0]-3*std.select(color2).row(0)[0]
    ymax = mean.select(color2).row(0)[0]+3*std.select(color2).row(0)[0]
    ax.set_xlim(xmin,xmax)
    ax.set_ylim(ymin, ymax)

    bands = color1.split("-")
    c1, c2 = bands[0][0], bands[1][0]
    name = f"{c1}-{c2}.png"

    plt.savefig(os.path.join(save_directory_plot, name))
  


