import os
import numpy as np 
import polars as pl 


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
                                 extra_columns=("object_id_euclid", 
                                                "right_ascension_euclid",
                                                "declination_euclid",
                                                "TARGETID_desi","SPECTYPE_desi")
                                 )
err_col_name = ["magerr_detection"]
flux_df = preprocessing.filter_low_SNR(flux_df, err_col_name, snr_min = 50)
flux_columns = lu.get_generic_flux_columns(features)

flux_df =  flux_df.with_columns(
    sum(
        (pl.col(col).is_null()
        | pl.col(col).is_nan()
        | (pl.col(col) <= 0)
        ).cast(pl.Int64)
        for col in flux_columns
        ).alias("N_missing_fluxes")
)



flux_df = flux_df.with_columns(lu._get_label_column_expr("multilabel"))
flux_df = preprocessing.fill_missing_fluxes(flux_df, lu.get_generic_flux_columns(features), seed = 200)

df, features = lu.load_data(fwhm_magnitudes=True, 
                            extra_columns=("object_id_euclid", 
                            "right_ascension_euclid",
                            "declination_euclid",
                            "TARGETID_desi","SPECTYPE_desi"),)
err_col_name = ["magerr_detection_total_ebv_euclid"]
df = preprocessing.filter_low_SNR(df, err_col_name, snr_min = 50)
df = df.with_columns(lu._get_label_column_expr("multilabel"))


assert(len(df) == len(flux_df))
df = df.join(flux_df.select(["object_id_euclid", "N_missing_fluxes"]), on ="object_id_euclid", how = "inner")


labels_df = flux_df.select(["object_id_euclid", "SPECTYPE_desi", "label"])
data, errors, labels = preprocessing.split_data_errors_labels(flux_df, features_to_use)
colors, flux_idx, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use, data = data, as_polars = True)
scaled_colors,  = preprocessing.scale_data(colors.to_numpy(), scaler = "RobustScaler",
                                        return_scaler=False)

scaled_colors = pl.DataFrame(scaled_colors, schema = colors.columns)
scaled_colors = scaled_colors.with_columns(labels_df)
colors = colors.with_columns(labels_df)

metadata = {"SNR_vis_min" : 50,
            "spurious_prob_max" : 0.5,
            "det_quality_flag" : 0,
            "ebv_corrected" : True,
            "vis_detected" : True,
            "scaled" : True}


colors.write_parquet(file = os.path.join(save_directory, "EDFN_vis_SNR50_colors_from_fluxes.parquet"))
#
#scaled_colors.write_parquet(file = os.path.join(save_directory, "EDFN_vis_SNR50_robust_scaled_colors.parquet"))

df.write_parquet(file = os.path.join(save_directory, "EDFN_vis_SNR50_colors.parquet"))