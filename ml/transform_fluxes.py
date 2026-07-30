import numpy as np 
import polars as pl
import torch 

from utility import load_utility as lu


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


def sample_from_errors(fluxes_array, flux_errors_array, 
                       sample_seed = None,
                       flux_indexes = None,
                       flux_min = 1e-8,):
    if isinstance(fluxes_array, torch.Tensor):
        generator = None
        if sample_seed is not None:
            generator = torch.Generator(device=fluxes_array.device)
            generator.manual_seed(sample_seed)

        sampled_fluxes = torch.normal(mean = fluxes_array, std = flux_errors_array, generator=generator)
        if flux_indexes is None:
            sampled_fluxes = torch.clamp(sampled_fluxes, min=flux_min)
        else:
            sampled_fluxes[:, flux_indexes] = torch.clamp(sampled_fluxes[:, flux_indexes], min=flux_min,)

    
    elif isinstance(fluxes_array, np.ndarray):
        rng = np.random.default_rng(sample_seed)
        sampled_fluxes = rng.normal(loc = fluxes_array, scale = flux_errors_array)
        if flux_indexes is None:
            sampled_fluxes = np.clip(sampled_fluxes, a_min = flux_min, a_max = None)
        else:
            sampled_fluxes[:, flux_indexes] = np.clip(sampled_fluxes[:,flux_indexes], a_min = flux_min, a_max = None)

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
                   flux_min : float = 1e-8,
                   sample_seed = None,
                   ):
    if sample:
        data = sample_from_errors(data, errors,
                                flux_min=flux_min,
                                flux_indexes = flux_indexes,
                                sample_seed = sample_seed)
        
    data = replace_fluxes_with_colors(data, flux_indexes, color_pairs)
    
    if scaler is not None:
        data = scaler.transform(data)
    return data



def get_colors_pipeline(features_to_use, data, validation_data = None, as_polars = False):
    """Utility function which given the names of the features return the colors, the flux_indexes and 
    the color pairs. 
    data must be a polars Dataframe"""
    flux_1, flux_2 = lu.reconstruct_names_from_colors(features_to_use)
    color_pairs = lu.get_color_pairs_indexes(data, flux_1, flux_2)
    flux_indexes = lu.get_flux_indexes(data, lu.get_generic_flux_columns(data.columns))
    colors = replace_fluxes_with_colors(data.to_numpy(), 
                                        flux_indexes=flux_indexes,
                                        color_pairs = color_pairs)
    
    if as_polars:
        flux_indexes = set(flux_indexes)
        kept_feature_names = [col for i, col in enumerate(data.columns) if i not in flux_indexes]
        color_feature_names =lu.get_color_names_from_features(features_to_use)
        columns = kept_feature_names + color_feature_names
        if colors.shape[1] != len(columns):
            raise ValueError(
                "Mismatch between transformed data and recovered column names: "
                f"colors has {colors.shape[1]} columns, but got "
                f"{len(columns)} column names."
            )

        colors = pl.DataFrame(colors, schema=columns)


    if validation_data is not None:
        validation_colors = replace_fluxes_with_colors(validation_data.to_numpy(), 
                                                          flux_indexes=flux_indexes,
                                                            color_pairs = color_pairs)
        if as_polars:
            validation_colors = pl.DataFrame(validation_colors, schema = columns)

        return colors, validation_colors, flux_indexes, color_pairs
    

    
    return colors, flux_indexes, color_pairs

           