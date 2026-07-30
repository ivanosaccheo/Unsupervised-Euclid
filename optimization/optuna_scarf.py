import os
import torch
import numpy as np
import copy

import torch.nn as nn
from torch.utils.data import DataLoader
import optuna
from optuna.trial import TrialState

from ml import models_library, datasets, training, preprocessing, transform_fluxes
from utility import load_utility as lu
from utility import save_utility as su
from optimization import optuna_utility as ou 



EVAL_EVERY = 50

best_val_loss = np.inf
best_state = None

def objective_function(trial, 
                       train_dataloader, 
                       test_dataloader,):
    
    
    hidden_layers = ou.get_hidden_layers()

    
    for epoch in range(config["NEPOCHS"]):

    train_loss = training.SCARF_epoch_pretraining_no_errors(
        dataloader=train_dataloader,
        model=model,
        loss_fn=ntxent_loss,
        optimizer=optimizer,
        device=device,
        verbose=False,
    )

    val_loss = training.SCARF_epoch_pretraining_no_errors(
        dataloader=validation_dataloader,
        model=model,
        loss_fn=ntxent_loss,
        device=device,
        verbose=False,
    )

    scheduler.step()

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

    
    need_evaluation = (
        (epoch + 1) % EVAL_EVERY == 0
        or epoch == config["NEPOCHS"] - 1
    )

    if need_evaluation:

        f1 = evaluate_linear_probe(
            model=model,

            train_X=label_train_colors,
            train_y=label_train_labels,

            validation_X=label_val_colors,
            validation_y=label_val_labels,

            device=device,
        )

        trial.report(
            f1,
            step=epoch + 1,
        )

        if trial.should_prune():
            raise optuna.TrialPruned()


    # ========================================================
    # Early stopping based on SCARF validation loss
    # ========================================================

    early_stop_flag = earlystopper.check_early_stopping(
        val_loss=val_loss
    )

    if early_stop_flag:
        break





