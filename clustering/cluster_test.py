import numpy as np
import polars as pl 
import matplotlib.pyplot as plt
import torch
import os

from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN

from utility import load_utility as lu 
from utility import save_utility as su 
from ml import preprocessing, load_models, transform_fluxes



save_directory = su.get_save_directory(__file__, "output")
df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi"))


features_to_use =lu.read_ranked_features(Nmax = 50, max_correlation=0.95)




df = preprocessing.filter_low_SNR(df, ["magerr_detection"],50)
print(f"Keeping {df.height} sources after S/N cut")
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))


train_df, validation_df = preprocessing.split_train_test(df, 
                                                         force_label=False,
                                                         split_seed = 26052013)

train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
validation_data, validation_errors, validation_labels = preprocessing.split_data_errors_labels(validation_df, features_to_use)

train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                    data = train_data,
                                                                    validation_data=validation_data)

scaler, train_colors, validation_colors = preprocessing.scale_data(train_colors,validation_colors,
                                                                   scaler = "StandardScaler",
                                                                   return_scaler=True)

ndim = 5
pca = PCA(n_components=None)
colors_reduced = pca.fit_transform(validation_colors)
colors_reduced = colors_reduced[:,:ndim]

hdbscan = HDBSCAN()
predictions = hdbscan.fit_predict(colors_reduced)

columns = columns = [f"PC_{i}" for i in range(1, ndim+1)]
columns.append("label")
columns.append("hdbscan")
save_data = np.column_stack([colors_reduced, validation_labels.to_numpy(), predictions])
save_data = pl.DataFrame(save_data, schema=columns )
save_data.write_parquet(os.path.join(save_directory, f"hdbscan.parquet"))