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

from scarf.loss import NTXent

from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing, training, models_library, plot_library, transform_fluxes
from ml import datasets


_debug = False

features_to_use = lu.read_ranked_features(kind = "multilabel", Nmax=40, max_correlation=0.95)

config = {
    "SNR_min" : 50,
    "FILL_NAN_VALUES" : True,
    "features_to_use" : features_to_use,
    "LEARNING_RATE" : 0.0001,
    "SPLIT_SEED" : 26052013,
    "FORCE_LABEL" : False, 
    "TEST_SIZE" : 0.3,
    "NEPOCHS" : 1000,
    "BATCH_SIZE" : 200,
    "input_dim" : len(features_to_use),
    "corruption_rate" : 0.3,
    "loss_temperature" : 0.1
     }


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if _debug:
    config["NEPOCHS"] = 2


df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 _debug = _debug,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
print(f"Keeping {df.height} sources based on S/N", flush = True)
df = preprocessing.drop_nans(df, features)
df = preprocessing.drop_nonpositives(df, features)
df = df.with_columns(lu._get_label_column_expr("multilabel"))

print(f"Keeping {df.height} sources with positive fluxes", flush = True)

train_df, validation_df = preprocessing.split_train_test(df, 
                                                         test_size=config["TEST_SIZE"],
                                                         force_label=config["FORCE_LABEL"],
                                                         split_seed = config["SPLIT_SEED"])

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

train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)
train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True)



architectures = [
    {"encoder_hidden_dims": [64, 32], "encoder_output_dim": 5},
    {"encoder_hidden_dims": [128, 64, 32], "encoder_output_dim": 5},
    {"encoder_hidden_dims": [128, 64, 32, 15], "encoder_output_dim": 5},
    {"encoder_hidden_dims": [64, 32], "encoder_output_dim": 10},
    {"encoder_hidden_dims": [128, 64, 32], "encoder_output_dim": 10},
    {"encoder_hidden_dims": [128, 64, 32, 15], "encoder_output_dim": 10},
  
]


values = []

for i, architecture in enumerate(architectures):
    print(f"Starting {i} model")
    model = models_library.SCARF(
                input_dim = config["input_dim"],
                features_low = min_values,
                features_high = max_values,
                encoder_output_dim =  architecture["encoder_output_dim"],
                pre_train_head_output_dim = architecture["encoder_output_dim"],
                class_head_output_dim = 3,
                encoder_hidden_dims = architecture["encoder_hidden_dims"],
                pre_train_head_hidden_dims =  [architecture["encoder_output_dim"]],
                class_head_hidden_dims = [16],
                corruption_rate = config["corruption_rate"],
                dropout = 0.0,
                input_dropout = 0.0,
                batch_norm = True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = config["LEARNING_RATE"], weight_decay=1e-5)
    ntxent_loss = NTXent(temperature = config["loss_temperature"])

    earlystopper = training.EarlyStopper(patience = 50)

    for epoch in range(config["NEPOCHS"]):
    
        train_loss = training.SCARF_epoch_pretraining_no_errors(
                                                    dataloader = train_dataloader,
                                                    model = model,
                                                    loss_fn = ntxent_loss,
                                                    optimizer = optimizer,
                                                    device = device,
                                                    verbose = False,)
        val_loss = training.SCARF_epoch_pretraining_no_errors(
                                                dataloader = validation_dataloader,
                                                model = model, 
                                                loss_fn = ntxent_loss,
                                                device = device, 
                                                verbose = (epoch%10==0))
        
        early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
        if early_stop_flag:
            print(f"Pre-Training early stop at Epoch: {epoch}", flush = True)
            break
    
    result = {
        "loss": earlystopper.min_val_loss,
        "encoder_output_dim": architecture["encoder_output_dim"],
        "encoder_hidden_dims": architecture["encoder_hidden_dims"],
    }
    values.append(result)

print(values, flush = True)

with open("scarf_architecture_sweep.json", "w") as f:
    json.dump(values, f, indent=4)
    
