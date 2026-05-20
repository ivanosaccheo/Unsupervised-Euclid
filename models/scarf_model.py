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
filename = "SCARFERRORS"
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
    "input_dim" : 40,
    "encoder_output_dim" : 30,
    "pre_train_head_output_dim" : 30,
    "class_head_output_dim" : 3,
    "encoder_hidden_dims" : [30, 30, 30, 30],
    "pre_train_head_hidden_dims" : [30, 30],
    "class_head_hidden_dims" : [30, 10],
    "batch_norm" : True,
    "dropout" : 0.04,
    "input_dropout" : 0.04,
    "corruption_rate" :  0.3,
    "loss_temperature" :  0.1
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
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
print(f"Keeping {df.height} sources after S/N cut")
df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
df = preprocessing.fill_nans(df, features) #Just for safety 
df = df.with_columns(lu._get_label_column_expr("multilabel"))

Nstars = df.filter(pl.col("label") == 0).height
Ngal = df.filter(pl.col("label") == 1).height
Nqso = df.filter(pl.col("label") == 2).height

print(f"N sources matched with DESI: {Nstars + Ngal + Nqso}")
print(f"N Stars: {Nstars}")
print(f"N Galaxies: {Ngal}")
print(f"N QSOs: {Nqso}")


train_df, validation_df = preprocessing.split_train_test(df)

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




#### TRAIN/VALIDATION DATA, KEEPING ONLY SOURCES WITH DESI COUNTERPART

labeled_train_mask = train_labels["label"] >= 0
labeled_train_data    = torch.as_tensor(train_data.filter(labeled_train_mask).to_numpy(), dtype = torch.float32)
labeled_train_errors  = torch.as_tensor(train_errors.filter(labeled_train_mask).to_numpy(), dtype = torch.float32)
labeled_train_labels  = train_labels.filter(labeled_train_mask).to_numpy()


labeled_validation_mask =  validation_labels["label"] >= 0
labeled_validation_data =  validation_data.filter(labeled_validation_mask).to_numpy()
labeled_validation_errors = validation_errors.filter(labeled_validation_mask).to_numpy()
labeled_validation_labels  = validation_labels.filter(labeled_validation_mask) .to_numpy()
labeled_validation_colors =  validation_colors[torch.as_tensor(labeled_validation_mask.to_numpy(), 
                                                               dtype=torch.bool)]



train_dataset = datasets.AstroDataset(train_data, train_labels, X_errors = train_errors)
validation_dataset = datasets.AstroDataset(validation_data, validation_labels, X_errors = validation_errors)
train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True)

scaler = scaler.to(device)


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


optimizer = torch.optim.Adam(model.parameters(), lr = config["LEARNING_RATE"], weight_decay=1e-5)
ntxent_loss = NTXent(temperature = config["loss_temperature"])

earlystopper = training.EarlyStopper(patience = 100)

history =[]
for epoch in range(config["NEPOCHS"]):
    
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
                                                verbose = (epoch%10==0))
    
    
    train_embeddings = training.SCARF_epoch_embeddings(labeled_train_data, 
                                                        labeled_train_errors,
                                                        model = model,
                                                        flux_indexes = flux_indexes, 
                                                        color_pairs = color_pairs,
                                                        scaler = scaler, 
                                                        device = device,
                                                        )
    model.eval()
    labeled_train_labels = np.asarray(labeled_train_labels).copy()
    labeled_train_labels[-4:] = 0
    validation_embeddings = model.get_embeddings(labeled_validation_colors.to(device)).detach().cpu().numpy()
    
    clf_metrics = training.linear_classification(train_embeddings,labeled_train_labels, 
                                                 validation_embeddings, labeled_validation_labels)
    
    history.append(training.update_history(epoch, train_loss, val_loss, **clf_metrics))

    early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
    
    need_saving = ((epoch%200 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
    need_saving = need_saving and (not _debug)

    if need_saving:
        su.save_training_state(model, 
                               history = history, 
                               filename = filename,
                               save_directory= save_directory,
                               save_directory_plot=save_directory_plot)
    if early_stop_flag:
        print(f"Pre-Training early stop at Epoch: {epoch}", flush = True)
        break


if not _debug:
    model.eval()
    latent_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
    mapper = umap.UMAP(n_components=2,random_state=config["SPLIT_SEED"])
    umap_embeddings =  mapper.fit_transform(latent_embeddings)
    plot_library.plot_umap(umap_embeddings, validation_labels.to_numpy().squeeze(), 
                           filename = filename + "_umap.png",
                           directory = save_directory_plot,
                           s = 5)


########################################
################# Fine tuning with classifier

filename = filename.replace("SCARFERRORS", "SCARFERRORS_finetuned")

train_dataset = datasets.AstroDataset(labeled_train_data, labeled_train_labels, X_errors = labeled_train_errors)
validation_dataset = datasets.AstroDataset(labeled_validation_data, labeled_validation_labels, X_errors = labeled_validation_errors)

train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True)


model.freeze_encoder(unfreeze_last_n=1)

optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr = config["LEARNING_RATE"]/5, weight_decay=1e-5)

earlystopper = training.EarlyStopper(patience = 15)
history =[]
for epoch in range(int(config["NEPOCHS"]/2)):
    train_loss = training.SCARF_epoch_classifier(
                                                dataloader = train_dataloader,
                                                model = model,
                                                flux_indexes = flux_indexes,
                                                color_pairs = color_pairs,
                                                scaler = scaler, 
                                                loss_fn = nn.CrossEntropyLoss(),
                                                optimizer = optimizer,
                                                device = device,
                                                verbose = False,
                                                flux_min = 1e-8
                                                )
    
    val_loss = training.SCARF_epoch_classifier( 
                                                dataloader = validation_dataloader,
                                                model = model,
                                                flux_indexes = flux_indexes,
                                                color_pairs = color_pairs,
                                                scaler = scaler, 
                                                loss_fn = nn.CrossEntropyLoss(),
                                                device = device, 
                                                verbose = (epoch%10==0))
    
    
    model.eval()
    labeled_train_labels = np.asarray(labeled_train_labels).copy()
    labeled_train_labels[-4:] = 0
    validation_embeddings = model.get_embeddings(labeled_validation_colors.to(device)).detach().cpu().numpy()
    
    clf_metrics = training.linear_classification(train_embeddings,labeled_train_labels, 
                                                 validation_embeddings, labeled_validation_labels)
    
    history.append(training.update_history(epoch, train_loss, val_loss, **clf_metrics))


    early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
    
    need_saving = ((epoch%200 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
    need_saving = need_saving and (not _debug)

    if need_saving:
        su.save_training_state(model, 
                               history = history, 
                               filename = filename,
                               save_directory= save_directory,
                               save_directory_plot=save_directory_plot)
    if early_stop_flag:
        print(f"Classification head early stop at Epoch: {epoch}", flush = True)
        break

print(history)

if not _debug:
    model.eval()
    latent_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
    mapper = umap.UMAP(n_components=2,random_state=config["SPLIT_SEED"])
    umap_embeddings =  mapper.fit_transform(latent_embeddings)
    plot_library.plot_umap(umap_embeddings, validation_labels.to_numpy().squeeze(), 
                           filename = filename + "_umap.png",
                           directory = save_directory_plot,
                           s = 5)
