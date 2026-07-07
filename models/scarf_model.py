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


print("Training the SCARF Model", flush = True)
Nfeat = 180
_debug = False
filename = "SCARF_32"
features_to_use = lu.read_ranked_features(kind = "multilabel", Nmax=Nfeat, max_correlation=1.1,
                        keep_diff_features=False)

config = {
    "SNR_min" : 50,
    "FILL_NAN_VALUES" : True,
    "features_to_use" : features_to_use,
    "LEARNING_RATE" : 0.01,
    "SPLIT_SEED" : 26052013,
    "FORCE_LABEL" : False, 
    "TEST_SIZE" : 0.3,
    "SCALER" : "RobustScaler_torch",
    "NEPOCHS" : 2000,
    "BATCH_SIZE" : 1024,
    "input_dim" : len(features_to_use),
    "encoder_output_dim" : 32,
    "pre_train_head_output_dim" : 32,
    "class_head_output_dim" : 3,
    "encoder_hidden_dims" : [256, 128, 64, 32],
    "pre_train_head_hidden_dims" : [],
    "class_head_hidden_dims" : [64, 32, 16],
    "batch_norm" : True,
    "dropout" : 0.04,
    "input_dropout" : 0.00,
    "corruption_rate" :  0.4,
    "loss_temperature" :  0.2,
    "error_sampling" : False,
    }



save_directory = su.get_save_directory(__file__, "saved_models")
save_directory_plot = su.get_save_directory(__file__, "plot")
filename = su.get_date_filename(filename)
#save_directory_embeddings = su.get_save_directory(__file__, f"embedded_spaces/{filename}")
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


optimizer = torch.optim.AdamW(model.parameters(), lr = config["LEARNING_RATE"], weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = config["NEPOCHS"], eta_min= 1e-6)
ntxent_loss = NTXent(temperature = config["loss_temperature"])
earlystopper = training.EarlyStopper(patience = 250)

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

    #train_embeddings = training.SCARF_epoch_embeddings(labeled_train_data, 
    #                                                   labeled_train_errors,
    #                                                    model = model,
    #                                                    flux_indexes = flux_indexes, 
    #                                                    color_pairs = color_pairs,
    #                                                    scaler = scaler, 
    #                                                    device = device,
    #                                                    )
    #model.eval()
    #labeled_train_labels = np.asarray(labeled_train_labels).copy()
    #validation_embeddings = model.get_embeddings(labeled_validation_colors.to(device)).detach().cpu().numpy()
    
    #clf_metrics = training.linear_classification(train_embeddings,labeled_train_labels, 
    #                                             validation_embeddings, labeled_validation_labels)
    
    if epoch%20 == 0:
        training.print_results(epoch, val_loss)
        #model.eval()
        #validation_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
        #validation_embeddings = pl.DataFrame(validation_embeddings)
        #validation_embeddings = validation_embeddings.with_columns(extra)
        #
        #if not _debug:
        #    validation_embeddings.write_parquet(os.path.join(save_directory_embeddings, f"{int(epoch)}.parquet")) 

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


#########################################
################## Fine tuning with classifier
#
#filename = filename.replace("SCARF_128", "SCARF_128_finetuned")
#
#if config["error_sampling"]:
#    train_dataset = datasets.AstroDataset(label_train_data, label_train_labels, X_errors = label_train_errors)
#    validation_dataset = datasets.AstroDataset(label_val_data, label_val_labels, X_errors = label_val_errors)
#
#else:
#    train_dataset = datasets.AstroDataset(label_train_colors, label_train_labels, X_errors = None)
#    validation_dataset = datasets.AstroDataset(label_val_colors, label_val_labels, X_errors = None)
#
#
#train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
#validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True, shuffle = False)
#
#
#model.freeze_encoder(unfreeze_last_n=0)
#
#optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
#                           lr = config["LEARNING_RATE"], weight_decay=1e-5)
#
#
#earlystopper = training.EarlyStopper(patience = 50)
#history =[]
#for epoch in range(max(1,int(config["NEPOCHS"]/3))):
#
#    if config["error_sampling"]:
#        train_loss = training.SCARF_epoch_classifier(
#                                        dataloader = train_dataloader,
#                                        model = model,
#                                        flux_indexes = flux_indexes,
#                                        color_pairs = color_pairs,
#                                        scaler = scaler, 
#                                        loss_fn = nn.CrossEntropyLoss(),
#                                        optimizer = optimizer,
#                                        device = device,
#                                        verbose = False,
#                                        flux_min = 1e-8
#                                        )
#    
#        val_loss = training.SCARF_epoch_classifier( 
#                                        dataloader = validation_dataloader,
#                                        model = model,
#                                        flux_indexes = flux_indexes,
#                                        color_pairs = color_pairs,
#                                        scaler = scaler, 
#                                        loss_fn = nn.CrossEntropyLoss(),
#                                        device = device, 
#                                        verbose = False)
#    else:
#        train_loss = training.SCARF_epoch_classifier_no_errors(train_dataloader, 
#                                                model,
#                                                loss_fn = nn.CrossEntropyLoss(),
#                                                optimizer = optimizer, 
#                                                device = device, 
#                                                verbose = False)
#        val_loss = training.SCARF_epoch_classifier_no_errors(validation_dataloader, 
#                                                model,
#                                                loss_fn = nn.CrossEntropyLoss(),
#                                                device = device, 
#                                                verbose = False)
#    
#    
#    #model.eval()
#    #validation_embeddings = model.get_embeddings(labeled_validation_colors.to(device)).detach().cpu().numpy()
#    #
#    #clf_metrics = training.linear_classification(train_embeddings,labeled_train_labels, 
#    #                                             validation_embeddings, labeled_validation_labels)
#    #
#    history.append(training.update_history(epoch, train_loss, val_loss))
#
#    if epoch%20 == 0:
#        training.print_results(epoch, val_loss)
#
#    early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
#    need_saving = ((epoch%200 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
#    need_saving = need_saving and (not _debug)
#    best_loss = earlystopper.check_best_loss(val_loss = val_loss)
#    
#    if best_loss & (epoch > 10):
#        su.save_training_state(model, 
#                               history = history, 
#                               filename = filename + "_best",
#                               save_directory= save_directory,
#                               save_directory_plot=save_directory_plot)
#    elif need_saving:
#        su.save_training_state(model, 
#                               history = history, 
#                               filename = filename,
#                               save_directory= save_directory,
#                               save_directory_plot=save_directory_plot)
#    if early_stop_flag:
#        print(f"Classification head early stop at Epoch: {epoch}", flush = True)
#        break
#
#
#if not _debug:
#    model.eval()
#    latent_embeddings = model.get_embeddings(validation_colors.to(device)).detach().cpu().numpy()
#    mapper = umap.UMAP(n_components=2,random_state=config["SPLIT_SEED"])
#    umap_embeddings =  mapper.fit_transform(latent_embeddings)
#    plot_library.plot_umap(umap_embeddings, validation_labels.to_numpy().squeeze(), 
#                           filename = filename + "_umap.png",
#                           directory = save_directory_plot,
#                           s = 5)
#