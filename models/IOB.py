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


print("Training the IOB Model", flush = True)
Nfeat = 180
_debug = False
filename = "IOB"
features_to_use = lu.read_ranked_features(kind = "multilabel", Nmax=Nfeat, max_correlation=1.1,
                        keep_diff_features=False)

config = {
    "SNR_min" : 50,
    "FILL_NAN_VALUES" : True,
    "features_to_use" : features_to_use,
    "LEARNING_RATE" : 0.001,
    "SPLIT_SEED" : 26052013,
    "FORCE_LABEL" : False, 
    "TEST_SIZE" : 0.3,
    "SCALER" : "RobustScaler_torch",
    "NEPOCHS" : 1000,
    "BATCH_SIZE" : 1024,
    "input_dim" : len(features_to_use),
    "latent_dim" : 32,
    "hidden_dims" : [128, 64, 32],
    "batch_norm" : True,
    "dropout" : 0.04,
    "input_dropout" : 0.00,
    "model" : "IOB"
    }


save_directory = su.get_save_directory(__file__, "saved_models")
save_directory_plot = su.get_save_directory(__file__, "plot")
filename = su.get_date_filename(filename)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if _debug:
    config["NEPOCHS"] = 2
else: 
    su.save_config(config, filename + ".json", directory = save_directory)


df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 _debug = _debug,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], config["SNR_min"])
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))
preprocessing.print_info(df)

train_df, validation_df = preprocessing.split_train_test(df, 
                                                        test_size=config["TEST_SIZE"],
                                                        force_label=config["FORCE_LABEL"],
                                                        split_seed = config["SPLIT_SEED"])

train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
validation_data, validation_errors, validation_labels, extra = preprocessing.split_data_errors_labels(validation_df, features_to_use,
                                                                                                      extra = ["object_id_euclid", "label"])


train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                    data = train_data,
                                                                    validation_data=validation_data)

scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                                   torch.tensor(validation_colors, dtype =torch.float32),
                                                                   scaler = config["SCALER"],
                                                                   return_scaler=True)

train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)


train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True, shuffle = False)

model = models_library.IOB(input_dim = config["input_dim"],
                        latent_dim=config["latent_dim"],
                        hidden_dims=config["hidden_dims"],
                        dropout = config["dropout"],
                        input_dropout = config["input_dropout"],
                        batch_norm = config["batch_norm"]).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr = config["LEARNING_RATE"], weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config["NEPOCHS"], eta_min= config["LEARNING_RATE"]*0.01)
ntxent_loss = NTXent(temperature = config["loss_temperature"])
earlystopper = training.EarlyStopper(patience = 200)

history =[]
for epoch in range(config["NEPOCHS"]):
    train_loss = training.IOB_epoch(
                                    dataloader = train_dataloader,
                                    model = model,
                                    optimizer = optimizer,
                                    device = device,
                                    verbose = False,)
    val_loss = training.IOB_epoch(
                                dataloader = validation_dataloader,
                                model = model, 
                                device = device, 
                                verbose = False)
    
    scheduler.step()

    if epoch%20 == 0:
        training.print_results(epoch, val_loss)


    history.append(training.update_history(epoch, train_loss, val_loss))
    early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
    need_saving = ((epoch%200 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
    need_saving = need_saving and (not _debug)
    best_loss = earlystopper.check_best_loss(val_loss = val_loss)
    
    if best_loss & (epoch > 80):
        su.save_training_state(model, 
                               history = history, 
                               filename = filename + "_best",
                               save_directory= save_directory,
                               save_directory_plot=save_directory_plot)

    elif need_saving:
        su.save_training_state(model, 
                               history = history, 
                               filename = filename,
                               save_directory= save_directory,
                               save_directory_plot=save_directory_plot)
    if early_stop_flag:
        print(f"Training early stop at Epoch: {epoch}", flush = True)
        break