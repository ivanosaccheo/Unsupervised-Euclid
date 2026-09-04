import numpy as np
import torch
from ml import training 
import argparse



def get_labeled_embeddings(model, dataloader, device ="cpu"):
    all_embeddings = []
    all_labels = []

    for data, labels in dataloader:
        if labels.ndim  == 1:
            labels = labels.reshape(-1)
            select = labels >= 0

        elif labels.ndim == 2 and labels.shape[1] == 1:
            labels = labels[:, 0]
            select = labels >= 0

        elif labels.ndim == 2:
            select = (labels >= 0).all(dim=1)

        else:
            raise ValueError(f"Unsupported label shape: {tuple(labels.shape)}")

        if not select.any():
            continue

        data = data[select].to(device)
        labels = labels[select]

        embeddings = model.get_embeddings(data)

        all_embeddings.append(embeddings.cpu())
        all_labels.append(labels.cpu())


    X = torch.cat(all_embeddings, dim=0).numpy()
    y = torch.cat(all_labels, dim=0).numpy()
    return X, y


def evaluate_linear_probe(model,
                        train_dataloader,
                        validation_dataloader,
                        device = "cpu"):
    
    train_X, train_y = get_labeled_embeddings(model, train_dataloader, device = device)
    validation_X, validation_y = get_labeled_embeddings(model, validation_dataloader, device = device)

    if train_y.ndim == 1:
        return training.logistic_classification(train_X, train_y,
                                            validation_X, validation_y, **{"average":"macro"})
    elif train_y.ndim == 2:
        f1_scores = []
        for i in range(train_y.shape[1]):
            f1_score = training.logistic_classification(train_X, train_y[:,i],
                                            validation_X, validation_y[:,i], **{"average":"binary", "pos_label": 1})
            f1_scores.append(f1_score)
        return float(np.mean(f1_scores)), f1_scores
        


def get_hidden_layers(
    trial,
    Nneurons_min,
    Nneurons_max,
    Nlayer_min=2,
    Nlayer_max=4,
    neurons_step=4,
    strictly_decreasing=False,):

    if Nneurons_min > Nneurons_max:
        raise ValueError("Nneurons_min must be smaller than or equal to Nneurons_max.")

    if neurons_step <= 0:
        raise ValueError("neurons_step must be greater than zero.")

    if strictly_decreasing:
        max_possible_layers = (
            (Nneurons_max - Nneurons_min) // neurons_step + 1
        )

        if Nlayer_min > max_possible_layers:
            raise ValueError(
                "A strictly decreasing architecture is impossible with the "
                "given neuron limits, step, and minimum number of layers."
            )

        effective_Nlayer_max = min(Nlayer_max, max_possible_layers)
    else:
        effective_Nlayer_max = Nlayer_max

    N_hidden_layers = trial.suggest_int(
        "N_hidden_layers",
        Nlayer_min,
        effective_Nlayer_max,
    )

    hidden_layer_sizes = []
    previous_size = None

    for i in range(N_hidden_layers):
        if strictly_decreasing:
            remaining_layers = N_hidden_layers - i - 1
            lower_bound = Nneurons_min + remaining_layers * neurons_step

            if previous_size is None:
                upper_bound = Nneurons_max
            else:
                upper_bound = previous_size - neurons_step
        else:
            lower_bound = Nneurons_min
            upper_bound = (
                Nneurons_max
                if previous_size is None
                else previous_size
            )
        size = trial.suggest_int(
            f"hidden_layer_{i}",
            lower_bound,
            upper_bound,
            step=neurons_step,
        )

        hidden_layer_sizes.append(size)
        previous_size = size

    return hidden_layer_sizes


def get_hidden_layers_simple(trial,
                            Nneurons_min,
                            Nneurons_max,
                            Nlayer_min=2,
                            Nlayer_max=4,
                            neurons_step=2,
                            ):
    if Nneurons_min > Nneurons_max:
        raise ValueError(
            "Nneurons_min must be smaller than or equal to Nneurons_max."
        )

    if neurons_step <= 0:
        raise ValueError("neurons_step must be greater than zero.")

    max_possible_layers = (
        (Nneurons_max - Nneurons_min) // neurons_step + 1
    )

    if Nlayer_min > max_possible_layers:
        raise ValueError(
            "The minimum number of layers is incompatible with the "
            "neuron limits and neurons_step."
        )

    effective_Nlayer_max = min(Nlayer_max, max_possible_layers)

    N_hidden_layers = trial.suggest_int(
        "N_hidden_layers",
        Nlayer_min,
        effective_Nlayer_max,
    )

    return [Nneurons_max - i * neurons_step
            for i in range(N_hidden_layers)]



def get_Nmin_Nmax_layers(Nlatent):
    """Return the minimum and maximum number of hidden layers, based on AE finetuning"""
    if Nlatent < 5:
        return 4, 5
    elif Nlatent <= 7:
        return 3, 5
    else:
        return 2, 3

def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Ndimensions", "-D", type=int, required=True)
    parser.add_argument("--verbose", "-v", action = "store_true")

    parser.add_argument("--Nepochs", "-N", type=int,default=1000)
    parser.add_argument("--Ntrials", "-T", type=int,default=150)
    parser.add_argument("--initial-lr",type=float,default=1e-3)
    parser.add_argument("--minimum-lr",type=float,default=1e-6)
    parser.add_argument("--prune-start", type=int,default=300,)
    parser.add_argument("--prune-interval",type=int,default=50)
    return parser 
    
