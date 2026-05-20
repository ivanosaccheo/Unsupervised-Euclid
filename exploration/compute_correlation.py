import polars as pl
import os
import matplotlib.pyplot as plt
import numpy as np
from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing 


save_directory = su.get_save_directory(__file__, "output")

morphology_columns = ["mumax_minus_mag_euclid"]
extra_columns =["object_id_euclid", "SPECTYPE_desi"]



df, features = lu.load_data(templatefit_magnitudes = True,
                            fwhm_magnitude_differences=True,
                            fwhm_values=(1,2,3,4),
                            add_errors=True,
                            morphology_columns=morphology_columns,
                            extra_columns=extra_columns)
df = preprocessing.filter_low_SNR(df, ["magerr_detection_total_ebv_euclid"], snr_min = 50)

features_to_use =  [f for  f in features if ("err_"  not in f) and 
                    (("mag_" not in f) or (f=='mumax_minus_mag_euclid'))]

df = df.select(features_to_use)



df_summary = (pl.concat([df.select(pl.all().mean().cast(pl.Float64)),
                         df.select(pl.all().std().cast(pl.Float64)),
                         df.select(pl.all().quantile(0.05).cast(pl.Float64)),
                         df.select(pl.all().quantile(0.16).cast(pl.Float64)),
                         df.select(pl.all().quantile(0.5).cast(pl.Float64)),
                         df.select(pl.all().quantile(0.84).cast(pl.Float64)),
                         df.select(pl.all().quantile(0.95).cast(pl.Float64)),

                         df.select(pl.all().is_not_null().mean().cast(pl.Float64)),
                         df.select(pl.all().is_not_null().sum().cast(pl.Float64))])
                        ).transpose(include_header = True, header_name = "feature",
                                    column_names=["mean", "std", 
                                                   "quant_05", "quant_16", "quant_50", "quant_84", "quant_95",
                                                   "frac_not_nan", "N_not_nan"])

df = preprocessing.drop_nans(df, features_to_use)
correlation = df.corr()


df_summary.write_csv(os.path.join(save_directory, "summary_stats.csv"))
correlation.write_csv(os.path.join(save_directory, "correlation.csv"))