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
from ml import preprocessing, training
from ml import models_library, plot_library, transform_fluxes



filename = "SCARFERRORS_2026-05-20"
save_directory = su.get_save_directory(__file__, "saved_models")
save_directory_data = su.get_save_directory(__file__, "data")
save_directory_plot = su.get_save_directory(__file__, "plot")

with open(os.path.join(save_directory, filename + ".json"), "r") as f:
     config = json.load(f)

df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 _debug = False,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )

df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
print(f"Keeping {df.height} sources after S/N cut")
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))


train_df, validation_df = preprocessing.split_train_test(df, 
                                                         test_size=config["TEST_SIZE"],
                                                         force_label=config["FORCE_LABEL"],
                                                         split_seed = config["SPLIT_SEED"])

features_to_use = config["features_to_use"]

train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
validation_data, validation_errors, validation_labels = preprocessing.split_data_errors_labels(validation_df, features_to_use)

flux_1, flux_2 = lu.reconstruct_names_from_colors(features_to_use)
color_pairs = lu.get_color_pairs_indexes(train_data, flux_1, flux_2)
flux_indexes = lu.get_flux_indexes(train_data, lu.get_generic_flux_columns(train_data.columns))

train_colors = transform_fluxes.replace_fluxes_with_colors(train_data.to_numpy(), flux_indexes=flux_indexes,
                                                           color_pairs = color_pairs)
validation_colors = transform_fluxes.replace_fluxes_with_colors(validation_data.to_numpy(), flux_indexes=flux_indexes,
                                                               color_pairs = color_pairs)
scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                torch.tensor(validation_colors, dtype =torch.float32),
                                                scaler = "StandardScaler_torch",
                                                return_scaler=True)

min_values = train_colors.min(dim=0).values
max_values = train_colors.max(dim=0).values

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models_library.SCARF(
              input_dim = config["input_dim"],
              features_low = min_values,
              features_high = max_values,
              encoder_output_dim =  config["encoder_output_dim"],
              pre_train_head_output_dim = config["pre_train_head_output_dim"],
              class_head_output_dim = config["class_head_output_dim"],
              encoder_hidden_dims = config["encoder_hidden_dims"],
              pre_train_head_hidden_dims =  config["pre_train_head_hidden_dims"],
              class_head_hidden_dims = config["class_head_hidden_dims"],
              corruption_rate = config["corruption_rate"],
              dropout = config["dropout"],
              input_dropout = config["input_dropout"],
              batch_norm = config["batch_norm"]).to(device)

state_dict = torch.load(os.path.join(save_directory, filename + ".pt"), map_location=device)
model.load_state_dict(state_dict)


model.eval()
validation_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
train_embeddings = model.get_embeddings(train_colors.to(device)).detach().cpu().numpy()
validation = np.concatenate([validation_embeddings, validation_labels.to_numpy()],axis =1)
train = np.concatenate([train_embeddings, train_labels.to_numpy()],axis =1)

validation = pl.DataFrame(validation)
validation.write_parquet(os.path.join(save_directory_data, "validation_embeddings.parquet"))

train = pl.DataFrame(train)
train.write_parquet(os.path.join(save_directory_data, "train_embeddings.parquet"))

print("finished!")

