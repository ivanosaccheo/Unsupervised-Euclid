import numpy as np
import polars as pl
import os
import datetime
import torch.nn as nn 
from torch.utils.data import TensorDataset, DataLoader
import torch
import json
import matplotlib.pyplot as plt
import umap
from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing, training, load_models
from ml import models_library, plot_library, transform_fluxes



filename = "SCARF_2026-06-02"
save_directory = su.get_save_directory(__file__, "saved_models")
save_directory_data = su.get_save_directory(__file__, "data")
save_directory_plot = su.get_save_directory(__file__, "plot")

with open(os.path.join(save_directory, filename + ".json"), "r") as f:
     config = json.load(f)
features_to_use = config["features_to_use"]
df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], config["SNR_min"])
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))
preprocessing.print_info(df)


train_df, validation_df = preprocessing.split_train_test(df, 
                                                        test_size = config["TEST_SIZE"],
                                                        force_label=config["FORCE_LABEL"],
                                                        split_seed = config["SPLIT_SEED"])

train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
validation_data, validation_errors, validation_labels = preprocessing.split_data_errors_labels(validation_df, features_to_use)


train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                    data = train_data,
                                                                    validation_data=validation_data)

scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                                   torch.tensor(validation_colors, dtype =torch.float32),
                                                                   scaler = "StandardScaler_torch",
                                                                   return_scaler=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = load_models.load_model(config, model_filename = "SCARF_2026-06-02_best",
                               model_type = "SCARF", device = device)


validation_info = validation_df.select(["object_id_euclid", "mumax_minus_mag_euclid", "label"])
model.eval()
validation_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
validation = pl.DataFrame(validation_embeddings)
validation = validation.with_columns(validation_info)

validation.write_parquet(os.path.join(save_directory_data, "validation_embeddings_2026-06-02.parquet"))

print("finished!")

