import polars as pl
import argparse
import os
import numpy as np 
from itertools import combinations
from ml import preprocessing, training, models_library, plot_library, transform_fluxes
from utility import load_utility as lu


parser = argparse.ArgumentParser()
parser.add_argument("filename", type=str)
parser.add_argument("--fwhm", type=int, default=4)
parser.add_argument("--snr_min", type=float, default=20)
args = parser.parse_args()



filename = args.filename
fwhm = args.fwhm
vis_snr_min = args.snr_min
debug = False

nord = lu.load_flux_data("nord", collect = False, vis_snr_min = 0, fwhm = (1,2,3,4), debug=debug, 
                         extra_columns = ["FLUX_DETECTION_TOTAL","FLUXERR_DETECTION_TOTAL"])
fornax = lu.load_flux_data("fornax", collect = False, vis_snr_min = 0, fwhm = (1,2,3,4), debug=debug, 
                          extra_columns = ["FLUX_DETECTION_TOTAL","FLUXERR_DETECTION_TOTAL"])
sud = lu.load_flux_data("sud", collect = False, vis_snr_min = 0, fwhm = (1,2,3,4), debug=debug, 
                        extra_columns = ["FLUX_DETECTION_TOTAL","FLUXERR_DETECTION_TOTAL"])


bands = ["g", "r", "i", "z", "vis", "y", "j", "h"] 
color_combinations = [f"{a}-{b}" for a, b in combinations(bands, 2)]


fornax = lu.compute_colors(fornax, "fornax", combinations = color_combinations, fwhm = (fwhm,))
nord  = lu.compute_colors(nord, "nord", combinations = color_combinations,  fwhm = (fwhm,))
sud = lu.compute_colors(sud, "sud", combinations = color_combinations,  fwhm = (fwhm, ))


fornax = fornax.filter(lu._get_snr_boolean_expressions(1, "fornax", fwhm = fwhm) 
                       + lu._get_snr_boolean_expressions(vis_snr_min, "fornax", fwhm = fwhm, bands =["vis"]))
nord = nord.filter(lu._get_snr_boolean_expressions(1, "nord", fwhm = fwhm) 
                   + lu._get_snr_boolean_expressions(vis_snr_min, "nord", fwhm = fwhm, bands =["vis"]))
sud = sud.filter(lu._get_snr_boolean_expressions(1, "sud", fwhm = fwhm) 
                 +  lu._get_snr_boolean_expressions(vis_snr_min, "sud", fwhm = fwhm, bands = ["vis"]))


color_columns = [i for i in nord.collect_schema().names() if f"_{fwhm}fwhm" in i and "err_" not in i ]
nord = preprocessing.drop_nans(nord, color_columns)
fornax = preprocessing.drop_nans(fornax, color_columns)
sud = preprocessing.drop_nans(sud, color_columns)

nord = nord.with_columns(pl.lit(0, dtype=pl.UInt8).alias("field"))
sud = sud.with_columns(pl.lit(1, dtype=pl.UInt8).alias("field"))
fornax = fornax.with_columns(pl.lit(2, dtype=pl.UInt8).alias("field"))

nord_df = nord.collect()
fornax_df = fornax.collect()
sud_df =sud.collect()


df = pl.concat([nord_df, sud_df, fornax_df], how = "diagonal_relaxed")
df = df.with_columns(
    (pl.col("field") == 0).alias("North"),
    (pl.col("field") == 1).alias("South"),
    (pl.col("field") == 2).alias("Fornax"),
    (pl.col("MUMAX_MINUS_MAG") < -2.6).alias("Point"),
    (pl.col("MUMAX_MINUS_MAG") >= -2.6).alias("Extended"),
    )

df.write_parquet(os.path.join(os.path.expanduser("~/WORK/euclid-unsupervised/exploration/data"), filename))

