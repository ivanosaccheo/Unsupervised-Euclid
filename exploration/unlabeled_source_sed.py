import numpy as np 
import matplotlib.pyplot as plt
import polars as pl 
import os
from utility import load_utility as lu
from utility import save_utility as su
from utility import astro_utility as au
from ml import preprocessing

save_directory_plot = su.get_save_directory(__file__, "plot_temporary")


bands_wavs = [3608.04, 4671., 6141., 7457., 8922., 10688.60, 13422.62, 17410.63]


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


df, features = lu.load_data(fwhm_values=(1,), extra_columns=["SPECTYPE_desi"])
err_mag_cols = [c for c in features if "magerr_" in c]


mag_cols = [i.replace("magerr_","mag_") for i in err_mag_cols]
mag_cols = lu._sort_flux_columns_by_wavelength(mag_cols)
err_mag_cols = lu._sort_flux_columns_by_wavelength(err_mag_cols)


df = preprocessing.clean_data(df, config)
print(len(df))
df = df.with_columns(lu._get_label_column_expr("multilabel"))

colug = colors[0]
colgr = colors[1]
colri = colors[2]

strane = df.filter((pl.col("label")==-1) &
                   (pl.col(colug) > 2) &
                   (pl.col(colgr) > 1.2) &
                   (pl.col(colri) > 0.6))

print(len(strane))
bands_wavs = np.array(bands_wavs)
Nplots = 5
fig, axs = plt.subplots(nrows = Nplots, sharex = True, figsize = (10, 20))

for i in range(5):
    data = strane[i]
    mags = data.select(mag_cols).to_numpy().flatten()
    print(mags)
    errs = data.select(err_mag_cols).to_numpy().flatten()
    flux = au.mag_to_flux(mags)[:-1]
    err_flux = au.err_mag_to_err_flux(errs, mags)[:-1]

    flux = flux*(2.998e18/bands_wavs)
    err_flux =err_flux*(2.998e18/bands_wavs)

    axs[i].errorbar(bands_wavs, flux, err_flux, ls = "none", marker ="o")
    axs[i].set_yscale("log")
    axs[i].set_xscale("log")
    axs[i].set_xlim(3000, 20000)
    
    fig.supylabel("nuFnu")


plt.savefig(os.path.join(save_directory_plot, "sed_strane.png"))



