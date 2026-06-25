import numpy as np 
import polars as pl 
import os

from ml import preprocessing
from utility import utility 
from utility import save_utility as su
from utility import load_utility as lu

directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/embedded_spaces/SCARF")
file = "520.npy"


data = np.load(os.path.join(directory,file))

df, features = lu.load_flux_data(fwhm_fluxes = False,
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
df = df.with_columns(lu._get_label_column_expr("multilabel"))
train_df, validation_df = preprocessing.split_train_test(df, 
                                                         force_label=False,
                                                         split_seed = 26052013)
validation= pl.DataFrame(data)
validation_info = validation_df.select(["object_id_euclid", "mumax_minus_mag_euclid", "label"])
validation = validation.with_columns(validation_info)
name = "~/WORK/euclid-unsupervised/clustering/validation_embeddings_10D.parquet"
validation.write_parquet(name)
