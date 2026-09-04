import os
import torch
import numpy as np
from functools import partial
import argparse


import torch.nn as nn
from torch.utils.data import DataLoader
import optuna
from optuna.trial import TrialState
from scarf.loss import NTXent

from ml import models_library, datasets, training, preprocessing, transform_fluxes
from utility import load_utility as lu
from utility import save_utility as su
from utility.runtime_utility import configure_runtime
from optimization import optimization_utility as ou


def objective(
    trial,
    *,
    Ninput,
    Nlatent,
    features_low,
    features_high,
    train_dataloader,
    validation_dataloader,
    device,
    Nepochs=1000,
    initial_lr=1e-3,
    minimum_lr=1e-6,
    base_prune_epoch=300,
    extra_prune_epochs_per_layer=50,
    prune_interval=50,
    ):

    Nlayer_min, Nlayer_max = ou.get_Nmin_Nmax_layers(Nlatent)
    
    hidden_layer_sizes = ou.get_hidden_layers_simple(trial,
                                                     Nneurons_min=Nlatent,
                                                     Nneurons_max=Ninput-1,
                                                     Nlayer_min=Nlayer_min,
                                                     Nlayer_max=Nlayer_max,
                                                     neurons_step=2)

    corruption_rate = trial.suggest_float("corruption_rate", low = 0.1, high = 0.7, step = 0.05)
    temperature = trial.suggest_float("temperature", low = 0.05, high =1, step = 0.05)
     

    model = models_library.SCARF(
        input_dim = Ninput,
        features_low = features_low,
        features_high= features_high,
        encoder_output_dim= Nlatent,
        pre_train_head_output_dim = Nlatent, 
        class_head_output_dim = 2, #useless
        encoder_hidden_dims = hidden_layer_sizes,
        pre_train_head_hidden_dims = [Nlatent, Nlatent],
        class_head_hidden_dims = [2], #useless pt2 
        corruption_rate  = corruption_rate,
        dropout = 0.0,
        input_dropout = 0.0,
        batch_norm = False).to(device)


    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=initial_lr,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=Nepochs,
        eta_min=minimum_lr,
    )



    n_hidden_layers = len(hidden_layer_sizes)

    # Two-layer networks: first pruning check from epoch 300.
    # Three-layer networks: epoch 350.
    # Four-layer networks: epoch 400.
    # Five-layer networks: epoch 450.
    trial_prune_epoch = (
        base_prune_epoch
        + extra_prune_epochs_per_layer * (n_hidden_layers - 2)
    )
    ntxent_loss = NTXent(temperature = temperature)
    trial.set_user_attr("hidden_layer_sizes", hidden_layer_sizes)
    trial.set_user_attr("first_prune_epoch", trial_prune_epoch)

    best_val_loss = float("inf")
    best_val_loss_epoch = 0
    
    best_f1_score = -float("inf")
    best_f1_epoch = 0
    last_f1_score = None
    best_f1_score_list = None

    for epoch in range(Nepochs):
        train_loss = training.SCARF_epoch_pretraining_no_errors(
                                    train_dataloader,
                                    model,
                                    loss_fn=ntxent_loss,
                                    optimizer=optimizer,
                                    device=device,
                                    verbose=False,
                                )

        val_loss = training.SCARF_epoch_pretraining_no_errors(
                                    validation_dataloader,
                                    model,
                                    loss_fn=ntxent_loss,
                                    optimizer=None,
                                    device=device,
                                    verbose=False,
                                )

        scheduler.step()

        completed_epochs = epoch + 1
        val_loss = float(val_loss)

        if not np.isfinite(val_loss):
            raise optuna.TrialPruned(
                f"Non-finite validation loss at epoch {completed_epochs}: "
                f"{val_loss}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_loss_epoch = completed_epochs

        is_pruning_checkpoint = (
            completed_epochs % prune_interval == 0
            or completed_epochs == Nepochs
            )

        if not is_pruning_checkpoint:
            continue
        
        probe_result  = ou.evaluate_linear_probe(model,
                                                train_dataloader=train_dataloader,
                                                validation_dataloader=validation_dataloader,
                                                device=device,
                                                )

        if isinstance(probe_result, tuple):
            last_f1_score, last_f1_score_list = probe_result
            last_f1_score = float(last_f1_score)
            last_f1_score_list = [float(score) for score in last_f1_score_list]

        else:
            last_f1_score = float(probe_result)
            last_f1_score_list = None
        

        if not np.isfinite(last_f1_score):
           raise optuna.TrialPruned(f"Non-finite linear-probe F1 at epoch {completed_epochs}: "f"{last_f1_score}")

        if ((last_f1_score_list is not None) and (not np.all(np.isfinite(last_f1_score_list)))):
            raise optuna.TrialPruned(f"Non-finite per-class F1 scores at epoch {completed_epochs}: "f"{last_f1_score_list}")

        
        if last_f1_score > best_f1_score:
            best_f1_score = last_f1_score
            best_f1_epoch = completed_epochs
            best_f1_score_list = (last_f1_score_list.copy() if last_f1_score_list is not None else None)


        trial.report(last_f1_score, step=completed_epochs)

        current_lr = optimizer.param_groups[0]["lr"]

        trial.set_user_attr("last_completed_epoch", completed_epochs)
        trial.set_user_attr("last_learning_rate", float(current_lr))

        trial.set_user_attr("best_val_loss_epoch", best_val_loss_epoch)
        trial.set_user_attr("best_val_loss", float(best_val_loss))

        trial.set_user_attr("last_f1_score", last_f1_score)
        trial.set_user_attr("last_f1_score_list", last_f1_score_list)

        trial.set_user_attr("best_f1_epoch", best_f1_epoch)
        trial.set_user_attr("best_f1_score", best_f1_score)
        trial.set_user_attr("best_f1_score_list", best_f1_score_list)

        
        if (completed_epochs >= trial_prune_epoch and trial.should_prune()):
            raise optuna.TrialPruned(
                f"Pruned at epoch {completed_epochs}; "
                f"linear-probe F1={last_f1_score:.6f}; "
                f"validation loss={val_loss:.6e}; "
                f"best F1={best_f1_score:.6f} "
                f"at epoch {best_f1_epoch}")

    return best_f1_score

if __name__ ==  "__main__":

    device = configure_runtime()
    print(f"Using device: {device}", flush = True)
    print("Launching scarf finetuning", flush = True)

    parser = ou.create_parser()
    args = parser.parse_args()

    Nlatent = args.Ndimensions
    verbose = args.verbose
    Nepochs = args.Nepochs
    initial_lr = args.initial_lr
    minimum_lr = args.minimum_lr
    base_prune_epoch = args.prune_start
    prune_interval = args.prune_interval
    number_of_trials = args.Ntrials

    database_name = f"optuna_SCARF_{Nlatent}.db"
    study_name = f"SCARF_multilabel_{Nlatent}"
    storage = su.get_optuna_storage(database_name=database_name)
    

    save_directory = su.get_save_directory(__file__, "saved_data_deep")
     
    
    
    batchsize_train = 1024
    batchsize_validation = 1024

    features_to_use = lu.read_ranked_features(kind = "1fwhm", Nmax=120, max_correlation=1.2,
                        keep_diff_features=False)
    
    Ninput = len(features_to_use)

    df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                fwhm_values = (1,),
                                detection_mag=True,
                                apply_ebv_correction=True,
                                extra_columns=("object_id_euclid", "SPECTYPE_desi",  "phz_star_prob_euclid" )
                                 )

    df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
    features_required = np.unique(lu.reconstruct_names_from_colors(features_to_use)).tolist()
    df = preprocessing.drop_nans(df, features_required) #Just for safety 
    df = preprocessing.drop_nonpositives(df, features_required)

    df = df.with_columns((lu._get_label_column_expr("QSO", label_name = "qso_label"), 
                          lu._get_label_column_expr("GALAXY", label_name = "galaxy_label"),
                          lu._get_label_column_expr("STAR", label_name = "star_label")))
    preprocessing.print_info(df)
    

    train_df, validation_df = preprocessing.split_train_test(df, 
                                                        test_size=0.3,
                                                        force_label=False,
                                                        split_seed = 26052013)

    train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use, 
                                                                                    label_column =["qso_label","galaxy_label","star_label"])
    validation_data, validation_errors, validation_labels, extra = preprocessing.split_data_errors_labels(validation_df, features_to_use,
                                                                                     label_column =["qso_label","galaxy_label","star_label"],
                                                                                      extra = ["object_id_euclid"])
    
    train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                    data = train_data,
                                                                    validation_data=validation_data)

    
    scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                                   torch.tensor(validation_colors, dtype =torch.float32),
                                                                   scaler = "RobustScaler_torch",
                                                                   return_scaler=True)
    
    features_low= train_colors.min(dim=0).values
    features_high = train_colors.max(dim=0).values


    train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
    validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)


    train_dataloader = DataLoader(train_dataset, batch_size= batchsize_train, shuffle = True, pin_memory=True, num_workers=0)
    validation_dataloader = DataLoader(validation_dataset, batch_size = batchsize_validation, pin_memory = True, shuffle = False, num_workers=0)
    


    pruner = optuna.pruners.MedianPruner(n_startup_trials=10,
                                         n_warmup_steps=0,
                                         interval_steps=1,
                                         n_min_trials=5,)

    study = optuna.create_study(study_name = study_name, 
                                storage= storage,
                                direction = "maximize", 
                                pruner = pruner,
                                load_if_exists=True)

    objective_func = partial(
                            objective,
                            Ninput=Ninput,
                            Nlatent=Nlatent,
                            features_low=features_low,
                            features_high = features_high,
                            train_dataloader=train_dataloader,
                            validation_dataloader=validation_dataloader,
                            Nepochs=Nepochs,
                            initial_lr=initial_lr,
                            minimum_lr=minimum_lr,
                            base_prune_epoch=base_prune_epoch,
                            extra_prune_epochs_per_layer=50,
                            prune_interval=prune_interval,
                            device=device)
    
    print(f"Starting Nlatent = {Nlatent}", flush = True)
    study.optimize(objective_func, n_trials = number_of_trials, gc_after_trial = True)
    
    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])

    if verbose:
        print("\nStudy statistics: ", flush = True)
        print("  Number of finished trials: ", len(study.trials), flush = True)
        print("  Number of pruned trials: ", len(pruned_trials), flush = True)
        print("  Number of complete trials: ", len(complete_trials), flush = True)    
        
        trial = study.best_trial
        print("Best trial:", flush = True)
        print("  Value: ", trial.value, flush = True)
        print("  Params: ")
        for key, value in trial.params.items():
            print(" {}: {}".format(key, value), flush = True)


    result_df = study.trials_dataframe()  
    result_df = result_df.sort_values("value",ascending=False,na_position="last")     
    result_df.to_csv(os.path.join(save_directory, study_name + ".csv"), 
                     index=False) 
