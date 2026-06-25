import numpy as np
import polars as pl 
import matplotlib.pyplot as plt
import torch
import os
import json 

from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN

from utility import load_utility as lu 
from utility import save_utility as su 
from ml import preprocessing, load_models, transform_fluxes

save_directory = su.get_save_directory(__file__, "output")
model_directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/saved_models")

filenames = ["SCARF_2026-06-02", "AE_16D_2026-06-03", "AE_8D_2026-06-03", "AE_32D_2026-06-05"]
modeltypes = ["SCARF", "AE", "AE", "AE"]

for filename, modeltype in zip(filenames, modeltypes):
    with open(os.path.join(model_directory, filename + ".json"), "r") as f:
         config = json.load(f)
    features_to_use = config["features_to_use"]
    df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                     detection_mag=True,
                                     apply_ebv_correction=True,
                                     extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                     )
    df = preprocessing.filter_low_SNR(df, ["magerr_detection"], config["SNR_min"])
    df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
    df = preprocessing.fill_nans(df, features) 
    df = df.with_columns(lu._get_label_column_expr("multilabel"))

    train_df, validation_df = preprocessing.split_train_test(df, 
                                                            test_size = config["TEST_SIZE"],
                                                            force_label=config["FORCE_LABEL"],
                                                            split_seed = config["SPLIT_SEED"])
    
    train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
    validation_data, validation_errors, validation_labels, validation_extra = preprocessing.split_data_errors_labels(validation_df, features_to_use, extra = ["object_id_euclid","label"])
    
    train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                        data = train_data,
                                                                        validation_data=validation_data)
    
    scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                                       torch.tensor(validation_colors, dtype =torch.float32),
                                                                       scaler = config["SCALER"],
                                                                       return_scaler=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model = load_models.load_model(config, model_filename = filename+"_best",
                                   model_type = modeltype, device = device)
    
    model.eval()
    embeddings = model.get_embeddings(validation_colors.to(device)).cpu().numpy()
    ndim = embeddings.shape[1]
    
    columns = columns = [f"embedded_{i}" for i in range(1, ndim+1)]

    save_data = pl.DataFrame(embeddings, schema=columns )
    save_data = pl.concat([validation_extra, save_data], how = "horizontal")
    save_data.write_parquet(os.path.join(save_directory, f"{filename}.parquet"))
    print(f"{filename} Saved")