import os
import torch
import numpy as np
from functools import partial
import argparse



import torch.nn as nn
from torch.utils.data import DataLoader
import optuna
from optuna.trial import TrialState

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
    hidden_layer_sizes = ou.get_hidden_layers(
        trial,
        Nneurons_min=Nlatent,
        Nneurons_max=Ninput,
        Nlayer_min=2,
        Nlayer_max=5,
        neurons_step=2,
        strictly_decreasing=True,
    )

    model = models_library.AE(
        input_dim=Ninput,
        latent_dim=Nlatent,
        hidden_dims=hidden_layer_sizes,
        batch_norm=False,
        dropout=0.0,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=initial_lr,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=Nepochs,
        eta_min=minimum_lr,
    )

    best_val_loss = float("inf")
    best_epoch = 0

    n_hidden_layers = len(hidden_layer_sizes)

    # Two-layer networks: first pruning check from epoch 300.
    # Three-layer networks: epoch 350.
    # Four-layer networks: epoch 400.
    # Five-layer networks: epoch 450.
    trial_prune_epoch = (
        base_prune_epoch
        + extra_prune_epochs_per_layer * (n_hidden_layers - 2)
    )

    trial.set_user_attr("hidden_layer_sizes", hidden_layer_sizes)
    trial.set_user_attr("first_prune_epoch", trial_prune_epoch)

    for epoch in range(Nepochs):
        train_loss = training.AE_epoch_no_errors(
            train_dataloader,
            model,
            optimizer=optimizer,
            device=device,
            verbose=False,
        )

        val_loss = training.AE_epoch_no_errors(
            validation_dataloader,
            model,
            optimizer=None,
            device=device,
            verbose=False,
        )

        scheduler.step()
        completed_epochs = epoch + 1

        val_loss = float(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = completed_epochs

        

        is_pruning_checkpoint = (
            completed_epochs % prune_interval == 0
            or completed_epochs == Nepochs
        )

        if is_pruning_checkpoint:
            trial.report(val_loss,step=completed_epochs,)

            current_lr = optimizer.param_groups[0]["lr"]
            
            trial.set_user_attr("last_completed_epoch", completed_epochs)
            trial.set_user_attr("last_learning_rate", current_lr)
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("best_val_loss", best_val_loss)

            if (
                completed_epochs >= trial_prune_epoch
                and trial.should_prune()
            ):
                raise optuna.TrialPruned(
                f"Pruned at epoch {completed_epochs}; "
                f"current validation loss={val_loss:.6e}; "
                f"best validation loss={best_val_loss:.6e} "
                f"at epoch {best_epoch}"
            )
    return best_val_loss

if __name__ ==  "__main__":

    device = configure_runtime()
    print(f"Using device: {device}", flush = True)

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

    database_name = f"optuna_AE_{Nlatent}.db"
    study_name = f"AE_{Nlatent}"
    storage = su.get_optuna_storage(database_name=database_name)
    

    save_directory = su.get_save_directory(__file__, "saved_data_deep")
     
    
    
    batchsize_train = 512
    batchsize_validation = 1024

    features_to_use = lu.read_ranked_features(kind = "1fwhm", Nmax=120, max_correlation=1.2,
                        keep_diff_features=False)
    
    Ninput = len(features_to_use)

    df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 fwhm_values = (1,),
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )

    df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
    features_required = np.unique(lu.reconstruct_names_from_colors(features_to_use)).tolist()
    df = preprocessing.drop_nans(df, features_required) #Just for safety 
    df = preprocessing.drop_nonpositives(df, features_required)

    df = df.with_columns(lu._get_label_column_expr("multilabel"))
    preprocessing.print_info(df)
    
    train_df, validation_df = preprocessing.split_train_test(df, 
                                                        test_size=0.3,
                                                        force_label=False,
                                                        split_seed = 26052013)

    train_data, train_errors, train_labels = preprocessing.split_data_errors_labels(train_df, features_to_use)
    validation_data, validation_errors, validation_labels, extra = preprocessing.split_data_errors_labels(validation_df, features_to_use,
                                                                                                    extra = ["object_id_euclid", "label"])

    train_colors, validation_colors, flux_indexes, color_pairs = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                    data = train_data,
                                                                    validation_data=validation_data)

    scaler, train_colors, validation_colors = preprocessing.scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                                   torch.tensor(validation_colors, dtype =torch.float32),
                                                                   scaler = "RobustScaler_torch",
                                                                   return_scaler=True)


    train_dataset = datasets.AstroDataset(train_colors, train_labels, X_errors = None)
    validation_dataset = datasets.AstroDataset(validation_colors, validation_labels, X_errors = None)


    train_dataloader = DataLoader(train_dataset, batch_size= batchsize_train, shuffle = True, pin_memory=True, num_workers=0)
    validation_dataloader = DataLoader(validation_dataset, batch_size = batchsize_validation, pin_memory = True, shuffle = False, num_workers=0)
    


    pruner = optuna.pruners.MedianPruner(n_startup_trials=10,
                                         n_warmup_steps=0,
                                         interval_steps=1,
                                         n_min_trials=5,)

    study = optuna.create_study(study_name = study_name, storage= storage,
                                direction = "minimize", pruner = pruner)

    objective_func = partial(
                            objective,
                            Ninput=Ninput,
                            Nlatent=Nlatent,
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
    result_df = result_df.sort_values('value')       
    result_df.to_csv(os.path.join(save_directory, study_name + ".csv"), 
                     index=False) 
