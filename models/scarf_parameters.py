import numpy as np
import polars as pl
import os
import datetime
import torch.nn as nn 
from torch.utils.data import TensorDataset, DataLoader
import torch
import json
import matplotlib.pyplot as plt
from itertools import product

from scarf.loss import NTXent

from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing, training, models_library, plot_library, transform_fluxes
from ml import datasets

filename = "SCARF"
Nfeat = 180
_debug = False
features_to_use = lu.read_ranked_features(kind = "multilabel", Nmax=Nfeat, max_correlation=0.9,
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
    "encoder_output_dim" : 32,
    "pre_train_head_output_dim" : 32,
    "class_head_output_dim" : 3,
    "encoder_hidden_dims" : [128, 64],
    "pre_train_head_hidden_dims" : [32],
    "class_head_hidden_dims" : [16],
    "batch_norm" : True,
    "dropout" : 0.04,
    "input_dropout" : 0.00,
    "error_sampling" : False,
    }


loss_temperatures = [0.05, 0.1, 0.3, 0.6]
corruption_rates = [0.05, 0.1, 0.3, 0.6]


save_directory = su.get_save_directory(__file__, "saved_models/SCARF_fine_tuning")
save_directory_plot = su.get_save_directory(__file__, "plot")
filename = su.get_date_filename(filename)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(device, flush = True)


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
min_values = train_colors.min(dim=0).values
max_values = train_colors.max(dim=0).values


label_train_data, label_train_labels, label_train_errors, label_train_colors = preprocessing.get_labeled_dataset(train_data,
                                                                                                                 train_labels["label"],
                                                                                                                 train_colors,
                                                                                                                 errors = train_errors)
label_val_data, label_val_labels, label_val_errors, label_val_colors = preprocessing.get_labeled_dataset(validation_data,
                                                                                                         validation_labels["label"],
                                                                                                         validation_colors,
                                                                                                         errors = validation_errors)

if config["error_sampling"]:
    train_dataset = datasets.AstroDataset(train_data, train_labels, X_errors = train_errors)
    validation_dataset = datasets.AstroDataset(validation_data, validation_labels, X_errors = validation_errors)
    scaler = scaler.to(device)

else:
    train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
    validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)


train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True, shuffle = False)


base_filename = filename
for i,  (loss_temperature, corruption_rate) in enumerate(product(loss_temperatures, corruption_rates)): 
   
    config_i = config.copy()
    config_i["loss_temperature"] = loss_temperature
    config_i["corruption_rate"] = corruption_rate

    filename_i = f"{base_filename}_{i}"

    su.save_config(config_i,filename_i + ".json", directory=save_directory)

    model = models_library.SCARF(
              input_dim = config_i["input_dim"],
              features_low = min_values,
              features_high = max_values,
              encoder_output_dim =  config_i["encoder_output_dim"],
              pre_train_head_output_dim = config_i["pre_train_head_output_dim"],
              class_head_output_dim = config_i["class_head_output_dim"],
              encoder_hidden_dims = config_i["encoder_hidden_dims"],
              pre_train_head_hidden_dims =  config_i["pre_train_head_hidden_dims"],
              class_head_hidden_dims = config_i["class_head_hidden_dims"],
              corruption_rate = config_i["corruption_rate"],
              dropout = config_i["dropout"],
              input_dropout = config_i["input_dropout"],
              batch_norm = config_i["batch_norm"]).to(device)


    optimizer = torch.optim.AdamW(model.parameters(), lr = config["LEARNING_RATE"], weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config_i["NEPOCHS"], eta_min= config_i["LEARNING_RATE"]*0.01)
    ntxent_loss = NTXent(temperature = config_i["loss_temperature"])
    earlystopper = training.EarlyStopper(patience = 200)

    history =[]
    for epoch in range(config["NEPOCHS"]):

        if config["error_sampling"]:
            train_loss = training.SCARF_epoch_pretraining(
                                        dataloader = train_dataloader,
                                        model = model,
                                        flux_indexes = flux_indexes,
                                        color_pairs = color_pairs,
                                        scaler = scaler, 
                                        loss_fn = ntxent_loss,
                                        optimizer = optimizer,
                                        device = device,
                                        verbose = False,
                                        flux_min = 1e-8)
            val_loss = training.SCARF_epoch_pretraining(
                                        dataloader = validation_dataloader,
                                        model = model, 
                                        flux_indexes = flux_indexes,
                                        color_pairs = color_pairs,
                                        scaler = scaler, 
                                        loss_fn = ntxent_loss,
                                        device = device, 
                                        verbose = False)
        
        else:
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
                                                verbose = False)
    
        scheduler.step()

        if epoch%20 == 0:
            training.print_results(epoch, val_loss)
        
        history.append(training.update_history(epoch, train_loss, val_loss))
        early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
        need_saving = ((epoch%500 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
        need_saving = need_saving and (not _debug)
        best_loss = earlystopper.check_best_loss(val_loss = val_loss)
    
        if best_loss & (epoch > 80):
            su.save_training_state(model, 
                               history = history, 
                               filename = filename_i  + "_best",
                               save_directory= save_directory,
                               save_directory_plot=None)

        elif need_saving:
            su.save_training_state(model, 
                               history = history, 
                               filename = filename_i,
                               save_directory= save_directory,
                               save_directory_plot=None)
        if early_stop_flag:
            print(f"Pre-Training early stop at Epoch: {epoch}", flush = True)
            break

