import os
import torch
import numpy as np

import torch.nn as nn
from torch.utils.data import DataLoader
import optuna
from optuna.trial import TrialState

from ml import models_library, datasets, training, preprocessing, transform_fluxes
from utility import load_utility as lu
from utility import save_utility as su

def objective(trial):
    N_hidden_layers = trial.suggest_int("N_hidden_layers", 2, 4)
    hidden_layer_sizes = []
    previous_size = Ninput
    for i in range(N_hidden_layers):
        size = trial.suggest_int(
            f"hidden_layer_{i}",
            Nlatent,
            previous_size,
            step=4,
        )
        hidden_layer_sizes.append(size)
        previous_size = size
    
    
    
    model = models_library.AE(input_dim = Ninput, 
                              latent_dim = Nlatent,
                              hidden_dims=hidden_layer_sizes,
                              batch_norm=False,
                              dropout = 0.0,
                              ).to(device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr =0.001)

    best_val_loss = float("inf")
    
    for epoch in range(Nepochs):
        train_loss = training.AE_epoch_no_errors(train_dataloader, 
                                    model,
                                    optimizer = optimizer,
                                    device = device,
                                    verbose =False)
        val_loss = training.AE_epoch_no_errors(validation_dataloader, 
                                    model,
                                    optimizer = None,
                                    device = device,
                                    verbose =False)
        
        val_loss = float(val_loss)
        best_val_loss = min(best_val_loss, val_loss)
        trial.report(val_loss, step = epoch)
       

        if trial.should_prune():
            raise optuna.TrialPruned()
        
        
    return best_val_loss


if __name__ ==  "__main__":

    save_directory = su.get_save_directory(__file__, "saved_data")
    Nepochs = 250
    batchsize_train = 256
    batchsize_validation = 1024
    number_of_trials = 150
    
    features_to_use = lu.read_ranked_features(kind = "test", Nmax=120, max_correlation=0.95,
                        keep_diff_features=False)
    
    Ninput = len(features_to_use)
    Nlatent = 16
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, features = lu.load_flux_data(fwhm_fluxes = True, 
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )

    df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
    #df = preprocessing.fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
    #df = preprocessing.fill_nans(df, features) #Just for safety 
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


    train_dataloader = DataLoader(train_dataset, batch_size= batchsize_train, shuffle = True, pin_memory=True)
    validation_dataloader = DataLoader(validation_dataset, batch_size = batchsize_validation, pin_memory = True, shuffle = False)
    
    study = optuna.create_study(direction = "minimize")
    study.optimize(objective, n_trials = number_of_trials)

    pruned_trials = study.get_trials(deepcopy=False, states=[TrialState.PRUNED])
    complete_trials = study.get_trials(deepcopy=False, states=[TrialState.COMPLETE])


    print("\nStudy statistics: ")
    print("  Number of finished trials: ", len(study.trials))
    print("  Number of pruned trials: ", len(pruned_trials))
    print("  Number of complete trials: ", len(complete_trials))

    trial = study.best_trial
    print("Best trial:")
    print("  Value: ", trial.value)
    print("  Params: ")
    for key, value in trial.params.items():
        print("    {}: {}".format(key, value))


    df = study.trials_dataframe()  
    df = df.sort_values('value')       
    df.to_csv(os.path.join(save_directory, "AE_16D_optuna_results_no_u.csv"), index=False) 


    most_important_parameters = optuna.importance.get_param_importances(study, target=None)


    print('\nMost important hyperparameters:')
    for key, value in most_important_parameters.items():
        print('  {}:{}{:.2f}%'.format(key, (15-len(key))*' ', value*100))



    
    
