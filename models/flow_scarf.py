import numpy as np 
import polars as pl 
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import os
from scarf.loss import NTXent
from utility import load_utility as lu
from utility import save_utility as su
import json
from ml import preprocessing, training, models_library, plot_library, transform_fluxes
from ml import datasets
import joblib
import torch
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("filename", type=str)
parser.add_argument("--debug", action="store_true", help="Enable debug mode")
parser.add_argument("--fwhm", type=int, default=4)
args = parser.parse_args()




debug = args.debug
filename = args.filename
fwhm = args.fwhm

config = {
    "SNR_MIN" : 20,
    "FWHM" : fwhm,
    "LEARNING_RATE" : 0.01,
    "SPLIT_SEED" : 26052013,
    "TEST_SIZE" : 0.3,
    "SCALER" : "RobustScaler_torch",
    "NEPOCHS" : 2000,
    "BATCH_SIZE" : 1024,
    "error_sampling" : False,
    "input_dim" : 10,
    "encoder_output_dim": 8,
    "pre_train_head_output_dim" : 8,
    "class_head_output_dim" : 2,
    "encoder_hidden_dims" : [8, 8, 8],
    "pre_train_head_hidden_dims" : [8],
    "class_head_hidden_dims" : [8, 8, 8],
    "reference_data_size" : 100_000,
    "batch_norm" : True,
    "dropout" : 0.04,
    "input_dropout" : 0.00,
    "corruption_rate" :  0.2,
    "loss_temperature" :  0.6,
    }
if debug:
    config["NEPOCHS"] = 2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

save_directory = su.get_saved_models_directory(subdir = "scarf")
save_directory_plot = su.get_saved_models_directory(subdir = "scarf/plot")
save_directory_config = su.get_saved_models_directory(subdir = "scarf/config")

os.makedirs(save_directory, exist_ok = True)
os.makedirs(save_directory_plot, exist_ok = True)
os.makedirs(save_directory_config, exist_ok = True)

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

df = pl.concat([nord_df, sud_df, fornax_df], how = "diagonal_relaxed").select(color_columns + ["label", "GAL_EBV"])
color_corrections = lu.get_color_mw_ebv_corrections(df["GAL_EBV"].to_numpy())
df = df.with_columns([pl.col(col) - pl.Series(color_corrections[:, i]) for i, col in enumerate(color_columns)])


train, validation = preprocessing.split_train_test(df, test_size = config["TEST_SIZE"], split_seed = config["SPLIT_SEED"])
train_colors, train_labels = train.select(color_columns), train.select(["label"])
validation_colors, validation_labels = validation.select(color_columns), validation.select(["label"])


scaler, train_colors, validation_colors = preprocessing.scale_data(torch.as_tensor(train_colors.to_numpy(), dtype =torch.float32), 
                                                              torch.as_tensor(validation_colors.to_numpy(), dtype =torch.float32),
                                                              scaler = config["SCALER"],
                                                              return_scaler=True)





train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)

train_dataloader = DataLoader(train_dataset, batch_size= config["BATCH_SIZE"], shuffle = True, pin_memory=True)
validation_dataloader = DataLoader(validation_dataset, batch_size = config["BATCH_SIZE"], pin_memory = True, shuffle = False)


generator = torch.Generator(device=train_colors.device)
generator.manual_seed(config["SPLIT_SEED"])
reference_data_indices = torch.randperm(len(train_colors),generator=generator,device=train_colors.device)[:config["reference_data_size"]]
reference_data =


model = models_library.SCARF(
              input_dim = config["input_dim"],
              encoder_output_dim =  config["encoder_output_dim"],
              pre_train_head_output_dim = config["pre_train_head_output_dim"],
              class_head_output_dim = config["class_head_output_dim"],
              encoder_hidden_dims = config["encoder_hidden_dims"],
              pre_train_head_hidden_dims =  config["pre_train_head_hidden_dims"],
              class_head_hidden_dims = config["class_head_hidden_dims"],
              corruption_rate = config["corruption_rate"],
              reference_data = reference_data, 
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


    if epoch%20 == 0:
        training.print_results(epoch, val_loss)

    history.append(training.update_history(epoch, train_loss, val_loss))
    early_stop_flag = earlystopper.check_early_stopping(val_loss=val_loss)
    need_saving = ((epoch%200 == 0) or (epoch == config["NEPOCHS"]-1) or early_stop_flag)
    need_saving = need_saving and (not debug)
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

su.save_config(config, filename + ".json", directory = save_directory_config)
