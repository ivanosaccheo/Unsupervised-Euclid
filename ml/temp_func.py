import os
import numpy as np
import polars as pl
from ml import models_library, preprocessing
import torch 
from utility import load_utility as lu 


features_to_use = read_features()
_debug = True


config ={}


df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 _debug = _debug,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )


df = preprocessing.filter_low_SNR(df, ["magerr_detection"], config.get("SNR_min", 0))
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features_to_use) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))


