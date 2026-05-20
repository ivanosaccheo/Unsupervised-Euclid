import os
import polars as pl
import numpy as np
from sklearn.decomposition import PCA

from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing, transform_fluxes

_debug = False
n_components = 5

save_directory = su.get_save_directory(__file__, "data")

features_to_use = lu.read_ranked_features(max_correlation=0.95, replace_diff_names=True)

df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 _debug = _debug,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )

df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
print(f"Keeping {df.height} sources after S/N cut")
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))


data, errors, labels = preprocessing.split_data_errors_labels(df, features_to_use)

flux_1, flux_2 = lu.reconstruct_names_from_colors(features_to_use)
color_pairs = lu.get_color_pairs_indexes(data, flux_1, flux_2)
flux_indexes = lu.get_flux_indexes(data, lu.get_generic_flux_columns(data.columns))


colors = transform_fluxes.replace_fluxes_with_colors(data.to_numpy(), 
                                                    flux_indexes=flux_indexes,
                                                    color_pairs = color_pairs)

colors, = preprocessing.scale_data(colors, 
                            scaler = "StandardScaler",
                            return_scaler=False)

colors_reduced = PCA(n_components=n_components).fit_transform(colors)
save_data = np.concatenate([colors_reduced, labels.to_numpy()], axis = 1)
columns = [f"PC_{i}" for i in range(1, n_components+1)]
columns.append("label")
save_data = pl.DataFrame(save_data, schema = columns)
save_data.write_parquet(os.path.join(save_directory, f"PCA_results_{int(n_components)}_components.parquet"))


