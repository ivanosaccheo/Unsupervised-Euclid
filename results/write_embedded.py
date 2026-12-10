import sys 
import matplotlib.pyplot as plt
import numpy as np 
import polars as pl 
import json
import argparse 
import torch 
import os
import joblib
from utility import load_utility as lu 
from utility import save_utility as su 
from ml import models_library, preprocessing, load_models


parser = argparse.ArgumentParser()
parser.add_argument("filename", type = str)
parser.add_argument("--debug", action="store_true", help="Enable debug mode")


args = parser.parse_args()
filename = args.filename
debug = args.debug



save_directory = su.get_saved_models_directory(subdir = "scarf")
save_directory_config = su.get_saved_models_directory(subdir = "scarf/config")


with open(os.path.join(save_directory_config, filename + ".json"), "r") as f:
    config = json.load(f)

fwhm = config["FWHM"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

nord = lu.load_flux_data("nord", collect = False, vis_snr_min = 0, debug=debug, fwhm = (fwhm,))
fornax = lu.load_flux_data("fornax", collect = False, vis_snr_min = 0, debug=debug, fwhm = (fwhm,) )
sud = lu.load_flux_data("sud", collect = False, vis_snr_min = 0, debug=debug, fwhm = (fwhm,))

fornax = fornax.filter(lu._get_snr_boolean_expressions(1, "fornax", fwhm = fwhm) 
                       + lu._get_snr_boolean_expressions(config["SNR_MIN"], "fornax", fwhm = fwhm, bands =["vis"]))
nord = nord.filter(lu._get_snr_boolean_expressions(1, "nord", fwhm = fwhm) 
                    + lu._get_snr_boolean_expressions(config["SNR_MIN"], "nord", fwhm = fwhm, bands =["vis"]))
sud = sud.filter(lu._get_snr_boolean_expressions(1, "sud", fwhm = fwhm) 
                   + lu._get_snr_boolean_expressions(config["SNR_MIN"], "sud", fwhm = fwhm, bands = ["vis"]))


fornax = lu.compute_colors(fornax, "fornax", fwhm = (fwhm,))
nord  = lu.compute_colors(nord, "nord",  fwhm = (fwhm,))
sud = lu.compute_colors(sud, "sud",  fwhm = (fwhm,))

color_columns = [i for i in nord.collect_schema().names() if f"_{fwhm}fwhm" in i and "err_" not in i ]

nord = preprocessing.drop_nans(nord, color_columns)
fornax = preprocessing.drop_nans(fornax, color_columns)
sud = preprocessing.drop_nans(sud, color_columns)

nord = nord.with_columns((pl.col("MUMAX_MINUS_MAG") >= -2.6).cast(pl.Int8).alias("label"))
sud = sud.with_columns((pl.col("MUMAX_MINUS_MAG") >= -2.6).cast(pl.Int8).alias("label"))
fornax = fornax.with_columns((pl.col("MUMAX_MINUS_MAG") >= -2.6).cast(pl.Int8).alias("label"))

nord = nord.with_columns(pl.lit(0, dtype=pl.UInt8).alias("field"))
sud = sud.with_columns(pl.lit(1, dtype=pl.UInt8).alias("field"))
fornax = fornax.with_columns(pl.lit(2, dtype=pl.UInt8).alias("field"))



flow_model_directory = su.get_saved_models_directory(subdir = "flow")
scaler_directory = "/scratch/extra/ELSA/ivano.saccheo2/various/flow"
flow_model_name = 'flow_model_hsc_mixed_colors_best.pt'
keep = [i for i in color_columns if "err_" not in i]
keep.append("GAL_EBV")
condition_cols = [f'y-j_{fwhm}fwhm', f'j-h_{fwhm}fwhm', 'GAL_EBV']
data_cols = [i for  i in keep if i not in condition_cols]


nord_condition = nord.select(condition_cols)
nord_data = nord.select(data_cols)

flowmodel  = models_library.conditionedflowMLP(8, 3, Nhidden = 4)
flowmodel.load_state_dict(torch.load(os.path.join(flow_model_directory, flow_model_name),
                          weights_only = True,
                          map_location = device))
flowmodel.to(device);

scalers = [] 
for name in ["nord", "sud", "condition"]:
    scaler = joblib.load(os.path.join(scaler_directory, flow_model_name.replace("_best.pt", f"_{name}.save")))
    scalers.append(scaler)

nord_condition_scaled = scalers[2].transform(nord_condition.collect().to_numpy())
nord_data_scaled = scalers[0].transform(nord_data.collect().to_numpy())
sud_data = scalers[1].inverse_transform(flowmodel.euler_integrate(nord_data_scaled, nord_condition_scaled, nsteps =100))

nord_df = nord.collect()
sud_df = sud.collect()
fornax_df  = fornax.collect()
nord_df[data_cols] = sud_data



df = pl.concat([nord_df, sud_df, fornax_df], how = "diagonal_relaxed").select(color_columns + ["label", "GAL_EBV", "OBJECT_ID"])
color_corrections = lu.get_color_mw_ebv_corrections(df["GAL_EBV"].to_numpy())
df = df.with_columns([pl.col(col) - pl.Series(color_corrections[:, i]) for i, col in enumerate(color_columns)])


train, validation = preprocessing.split_train_test(df, test_size = config["TEST_SIZE"], split_seed = config["SPLIT_SEED"])
train_colors, train_labels, train_id = train.select(color_columns), train.select(["label"]), train.select(["OBJECT_ID"])

validation_colors, validation_labels, validation_id = validation.select(color_columns), validation.select(["label"]), validation.select(["OBJECT_ID"])

scaler, train_colors, validation_colors = preprocessing.scale_data(torch.as_tensor(train_colors.to_numpy(), dtype =torch.float32), 
                                                              torch.as_tensor(validation_colors.to_numpy(), dtype =torch.float32),
                                                              scaler = config["SCALER"],
                                                              return_scaler=True)
min_values = train_colors.min(dim=0).values
max_values = train_colors.max(dim=0).values



scarf_model = load_models.load_model(config, 
               model_filename = filename,
               model_type = "SCARF",
               load_params = True,
               save_directory = save_directory,
               min_values = None,
               max_values = None,
               device = device,
               )

train_embedded = scarf_model.get_embeddings(train_colors).detach().cpu().numpy()
validation_embedded = scarf_model.get_embeddings(validation_colors).detach().cpu().numpy()

embedded_schema = [f"dim_{i}" for i in range(train_embedded.shape[1])]
scaled_schema = [f"{i}_scaled" for i in color_columns]

train_data = np.hstack([train_colors.detach().cpu().numpy(), train_embedded])
validation_data = np.hstack([validation_colors.detach().cpu().numpy(), validation_embedded])

train_data = pl.DataFrame(train_data, schema = scaled_schema + embedded_schema)
validation_data = pl.DataFrame(validation_data, schema = scaled_schema + embedded_schema)


train_data = train_data.with_columns([train_id.to_series(), pl.lit(True).alias("Train"), pl.lit(False).alias("Validation")])
validation_data = validation_data.with_columns([validation_id.to_series(), pl.lit(False).alias("Train"), pl.lit(True).alias("Validation")])
data = pl.concat([train_data, validation_data], how = "vertical")

save_embedded_directory = os.path.expanduser("~/WORK/euclid-unsupervised/exploration/data")

if not debug:
    data.write_parquet(os.path.join(save_embedded_directory, filename + "_embedded.parquet"))
    print("saved")