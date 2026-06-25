import numpy as np
import polars as pl 
import os


from utility import load_utility as lu 
from utility import save_utility as su
from utility import astro_utility as au
from utility.survey_data import mag_limits
from ml import preprocessing, transform_fluxes





save_directory = su.get_save_directory(__file__, "data")
features_to_use = lu.read_ranked_features(Nmax = 200, max_correlation=1.1)
flux_df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                      detection_mag=True,
                                      apply_ebv_correction=True,
                                      add_errors=False,
                                      extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                    )
err_col_name = ["magerr_detection"]
flux_df = preprocessing.filter_low_SNR(flux_df, err_col_name, snr_min = 50)
flux_columns = lu.get_generic_flux_columns(features)
flux_df = flux_df.with_columns(lu._get_label_column_expr("multilabel"))
missing_expr = [preprocessing._get_missing_value_expression(flux_df, col ) for col in flux_columns]
masks = flux_df.select(missing_expr)
filled_flux_df  = preprocessing.fill_missing_fluxes(flux_df, flux_columns, seed = 200)

filled_flux_df = filled_flux_df.with_columns([pl.when(masks[col])
                                                .then(pl.col(col))
                                                .otherwise(None) 
                                                for col in flux_columns])

filled_flux_df = filled_flux_df.filter(pl.any_horizontal(
                                [pl.col(col).is_not_null()
                                 for col in flux_columns]))


filled_flux_df = filled_flux_df.with_columns(lu._get_magnitudes_expression(flux_columns))


#filled_flux_df = filled_flux_df.filter(pl.any_horizontal([
#        pl.col(col).is_not_null()
#        for col in filled_columns]))
#print(filled_flux_df.height)
#data, errors, labels, extra = preprocessing.split_data_errors_labels(filled_flux_df, features_to_use, extra = ["object_id_euclid"])
#colors, flux_idx, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use, data = data, as_polars = True)
#
#colors = colors.with_columns(filled_flux_df)
#print(colors.height)
#
#colors.write_parquet(file = os.path.join(save_directory, "EDFN_vis_SNR50_filled_colors.parquet"))