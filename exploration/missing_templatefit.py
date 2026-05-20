import numpy as np 
import matplotlib.pyplot as plt
import polars as pl 
import os
from utility import load_utility as lu
from utility import save_utility as su
from utility import astro_utility as au
from ml import preprocessing

save_directory_plot = su.get_save_directory(__file__, "plot_temporary")


band_1fwhm = "flux_u_ext_megacam_1fwhm_aper_euclid"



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
