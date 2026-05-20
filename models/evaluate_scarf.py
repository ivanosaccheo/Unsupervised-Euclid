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
from ml import preprocessing, training, models_library, plot_library




filename = "SCARF_2026-05-08"
save_directory = su.get_save_directory(__file__, "saved_models")
save_directory_plot = su.get_save_directory(__file__, "plot")

with open(os.path.join(save_directory, filename + ".json"), "r") as f:
     config = json.load(f)

filename = filename.replace("SCARF_", "SCARF_finetuned_")

df, features =  lu.load_data(extra_columns = ["TARGETID_desi", "SPECTYPE_desi"])
df = preprocessing.clean_data(df, config = config, verbose = True)
df = df.with_columns(lu._get_label_column_expr("multilabel"))

train_data, validation_data = preprocessing.split_train_test(df, 
                                                             test_size=config["TEST_SIZE"],
                                                             split_seed=config["SPLIT_SEED"],
                                                             force_label=config["FORCE_LABEL"])



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_target = train_data.select("label").to_numpy()      
validation_target = validation_data.select("label").to_numpy()           

train_data  = train_data.select(config["features_to_use"])
validation_data  = validation_data.select(config["features_to_use"])
train_data, validation_data = preprocessing.scale_data(train_data, validation_data)

train_target = torch.tensor(train_target, dtype = torch.long).squeeze()
validation_target = torch.tensor(validation_target, dtype = torch.long).squeeze()
train_data = torch.tensor(train_data, dtype = torch.float32).to(device)
validation_data = torch.tensor(validation_data, dtype = torch.float32).to(device)


model = models_library.SCARF(
              input_dim = config["input_dim"],
              features_low = train_data.min(dim=0).values,
              features_high = train_data.max(dim=0).values,
              encoder_output_dim =  config["encoder_output_dim"],
              pre_train_head_output_dim = config["pre_train_head_output_dim"],
              class_head_output_dim = config["class_head_output_dim"],
              encoder_hidden_dims = config["encoder_hidden_dims"],
              pre_train_head_hidden_dims =  config["pre_train_head_hidden_dims"],
              class_head_hidden_dims = config["class_head_hidden_dims"],
              corruption_rate = config["corruption_rate"],
              dropout = config["dropout"],
              batch_norm = config["batch_norm"]).to(device)

state_dict = torch.load(os.path.join(save_directory, filename + ".pt"), map_location=device)
model.load_state_dict(state_dict)


model.eval()
latent_embeddings = model.get_embeddings(validation_data).detach().cpu().numpy()
mapper = umap.UMAP(n_components=2,random_state=config["SPLIT_SEED"])
umap_embeddings =  mapper.fit_transform(latent_embeddings)
plot_library.plot_umap(umap_embeddings, validation_target.numpy(), 
                       filename = filename + "_umap_finale.png",
                       directory = save_directory_plot,
                       s = 5)

