import numpy as np 
import polars as pl
import torch 



def compute_colors(fluxes_array, pairs):
    """
    Compute colors between pairs of fluxes:
    pairs has the flux_array column indexes for which compute to compute the colors.
    e.g. pairs = [(0,1), (0,6), (2,3)]

    Returns the same array type as fluxes_array:
    - np.ndarray input -> np.ndarray output
    - torch.Tensor input -> torch.Tensor output
    """
    if isinstance(fluxes_array, torch.Tensor):
        pairs = torch.as_tensor(pairs, device=fluxes_array.device, dtype=torch.long)
        log10 = torch.log10
    elif isinstance(fluxes_array, np.ndarray):
        pairs = np.asarray(pairs, dtype=int)
        log10 = np.log10
    else:
        raise TypeError("fluxes_array must be either a numpy.ndarray or a torch.Tensor")

    ratio = fluxes_array[:, pairs[:, 0]] / fluxes_array[:, pairs[:, 1]]

    return -2.5 * log10(ratio)


def sample_from_errors(fluxes_array, flux_errors_array, flux_min = 1e-8):
    if isinstance(fluxes_array, torch.Tensor):
        sampled_fluxes = torch.normal(mean = fluxes_array, std = flux_errors_array)
        sampled_fluxes = torch.clamp(sampled_fluxes, min = flux_min)
    elif isinstance(fluxes_array, np.ndarray):
        sampled_fluxes = np.random.normal(loc = fluxes_array, scale = flux_errors_array)
        sampled_fluxes = np.clip(sampled_fluxes, a_min = flux_min)
    else:
        raise TypeError("fluxes_array must be either a numpy.ndarray or a torch.Tensor")
    
    return sampled_fluxes


def replace_fluxes_with_colors(data, flux_indexes, color_pairs):
    colors = compute_colors(data, color_pairs)
    flux_indexes = set(flux_indexes)
    keep_indexes = [i for i in range(data.shape[1]) if i not in flux_indexes]
    data_no_fluxes = data[:, keep_indexes]
    if isinstance(data, torch.Tensor):
        return torch.cat([data_no_fluxes, colors], dim=1)
    elif isinstance(data, np.ndarray):
        return np.concatenate([data_no_fluxes, colors], axis=1)
    else:
        raise TypeError("data must be either a torch.Tensor or a numpy.ndarray")



def transform_data(data : torch.Tensor,
                   errors : torch.Tensor,
                   flux_indexes : list,
                   color_pairs : list,
                   scaler = None,
                   sample = True,
                   flux_min : float = 1e-8
                   ):
    if sample:
        data = sample_from_errors(data, errors,
                              flux_min=flux_min)
        
    data = replace_fluxes_with_colors(data, flux_indexes, color_pairs)
    
    if scaler is not None:
        data = scaler.transform(data)
    return data
    
