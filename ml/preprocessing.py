from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
import numpy as np 
import polars as pl
import torch

from utility import astro_utility as au 
from utility import load_utility as lu
from utility.survey_data import mag_limits

class StandardScaler_torch:
    """Standard scaler usable with both torch tensors and numpy arrays
       Need to find a way to move always mu and std to gpu"""
    
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mu = None
        self.std = None

    def fit(self, X):
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32)
            
        self.mu = X.mean(dim=0, keepdim=True).detach()
        self.std = X.std(dim=0, unbiased=False, keepdim=True).detach()
        self.std = torch.clamp(self.std, min=self.eps)

        return self

    def transform(self, X):
        if self.mu is None or self.std is None:
            raise RuntimeError("Scaler has not been fitted yet.")

        if isinstance(X, torch.Tensor):
            mu = self.mu.to(device=X.device, dtype=X.dtype)
            std = self.std.to(device=X.device, dtype=X.dtype)
            return (X - mu) / std

        elif isinstance(X, np.ndarray):
            mu = self.mu.detach().cpu().numpy()
            std = self.std.detach().cpu().numpy()
            return (X - mu) / std

        else:
            raise TypeError(f"Unsupported type: {type(X)}")

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def inverse_transform(self, X):
        if self.mu is None or self.std is None:
            raise RuntimeError("Scaler has not been fitted yet.")

        if isinstance(X, torch.Tensor):
            mu = self.mu.to(device=X.device, dtype=X.dtype)
            std = self.std.to(device=X.device, dtype=X.dtype)
            return X * std + mu

        elif isinstance(X, np.ndarray):
            mu = self.mu.detach().cpu().numpy()
            std = self.std.detach().cpu().numpy()
            return X * std + mu

        else:
            raise TypeError(f"Unsupported type: {type(X)}")
    
    def to(self, device):
        if self.mu is not None:
            self.mu = self.mu.to(device)
        if self.std is not None:
            self.std = self.std.to(device)
        return self


class RobustScaler_torch:

    def __init__(self, eps = 1e-8, quantile_range = (0.25, 0.75)):
        self.eps = eps
        self.quantile_range = torch.as_tensor(quantile_range, dtype = torch.float32)
        self.IQR = None
        self.median = None
    
    def fit(self, X):
        if isinstance(X, np.ndarray):
            X = torch.as_tensor(X, dtype=torch.float32)
        quantiles = torch.quantile(X, self.quantile_range, dim = 0)
        self.IQR = (quantiles[1] - quantiles[0]).detach()
        self.median = torch.median(X, dim = 0).values.detach()
        return self
    
    def transform(self, X):
        if self.IQR is None or self.median is None:
            raise RuntimeError("Scaler has not been fitted yet.")

        if isinstance(X, torch.Tensor):
            median = self.median.to(device=X.device, dtype=X.dtype)
            IQR = self.IQR.to(device=X.device, dtype=X.dtype)
            return (X - median) / IQR

        elif isinstance(X, np.ndarray):
            median = self.median.detach().cpu().numpy()
            IQR= self.IQR.detach().cpu().numpy()
            return (X - median) / IQR
        else:
            raise TypeError(f"Unsupported type: {type(X)}")

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
    

    def inverse_transform(self, X):
        if self.median is None or self.IQR is None:
            raise RuntimeError("Scaler has not been fitted yet.")

        if isinstance(X, torch.Tensor):
            median = self.median.to(device=X.device, dtype=X.dtype)
            IQR = self.IQR.to(device=X.device, dtype=X.dtype)
            return X * IQR + median

        elif isinstance(X, np.ndarray):
            median = self.median.detach().cpu().numpy()
            IQR = self.IQR.detach().cpu().numpy()
            return X * IQR + median

        else:
            raise TypeError(f"Unsupported type: {type(X)}")
    
    def to(self, device):
        if self.median is not None:
            self.median = self.median.to(device)
        if self.IQR is not None:
            self.IQR = self.IQR.to(device)
        return self
    
   
    
_SCALERS = {"StandardScaler" : StandardScaler,
            "MinMaxScaler" : MinMaxScaler,
            "RobustScaler" : RobustScaler,
            "StandardScaler_torch" : StandardScaler_torch,
            "RobustScaler_torch" : RobustScaler_torch
            }

def replace_infs(df, columns_required):
    return df.with_columns([pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(float("nan")) for c in columns_required])

def drop_nans(df, columns_required):
    return  df.fill_nan(None).drop_nulls(subset = columns_required)

def drop_nonpositives(df, columns_required):
    flux_columns = [col for col in columns_required if "flux_" in col]
    return df.filter(pl.all_horizontal(pl.col(flux_columns) > 0))

def fill_nans(df, columns_required):
    return df.fill_nan(None).with_columns([pl.col(c).fill_null(pl.col(c).mean()) for c in columns_required])

def fill_missing_fluxes(df, columns_required, seed = None):
    flux_columns = [col for col in columns_required if "flux_" in col]
    flux_limits =  {name : au.mag_to_flux(mag) for (name, mag) in mag_limits.items()}
    flux_limit_dictionary = get_column_flux_limits(flux_columns, flux_limits)

    df = _fill_missing_with_uniform(df = df, flux_limit_dict = flux_limit_dictionary, 
                                    seed = seed)
    return df

def filter_low_SNR(df, err_mag_columns, snr_min = 3):
    if snr_min <= 0:
        return df 
    factor = 2.5/np.log(10) 
    expression = [pl.col(e) <= (factor/snr_min) for e in err_mag_columns]
    return df.filter(pl.all_horizontal(expression))


def scale_data(training_data, *args, 
               scaler = "StandardScaler",
               return_scaler = False):
    scaler_obj = _SCALERS[scaler]()
    scaler_obj.fit(training_data)
    scaled_training = scaler_obj.transform(training_data)
    scaled_args = [scaler_obj.transform(arg) for arg in args]
    if return_scaler:
        return (scaler_obj, scaled_training, *scaled_args)
    return (scaled_training, *scaled_args)


def get_column_flux_limits(flux_columns, flux_limits):
    """Restituisce un dizionario in cui per ogni colonna viene dato il corrispondente flux limit"""
    flux_dictionary = {}
    for col in flux_columns:
        matched = False 
        for key in flux_limits.keys():
            if f"flux_{key}" in col:
                flux_dictionary[col] = flux_limits[key]
                matched = True
                break
        if not matched:
            raise KeyError(f"Could not find a flux limit match for {col}")
    return flux_dictionary


def _fill_missing_with_uniform(df, flux_limit_dict, seed=None):
    rng = np.random.default_rng(seed)
    n = df.height

    expressions = []

    for col, limiting_flux in flux_limit_dict.items():
        random_values = pl.Series(
            name=col,
            values=rng.uniform(0, limiting_flux, size=n),
        )
        
        missing = _get_missing_value_expression(df, col)

        expr = (
            pl.when(missing)
            .then(random_values)
            .otherwise(pl.col(col))
            .alias(col)
        )
        expressions.append(expr)

    return df.with_columns(expressions)


def get_to_fill_masks(df, columns):
    """Restituisce una serie di colonne in cui sono True i flussi > 0"""
    masks = [_get_missing_value_expression(df, col)
             for col in columns]
    return masks

def _get_missing_value_expression(df, col):
        if df.schema[col].is_float():
            missing = (pl.col(col).is_null() | 
                       pl.col(col).is_nan() | 
                       (pl.col(col) <= 0))
        else:
            missing = pl.col(col).is_null()
        
        return missing




def split_train_test(df, 
                    test_size = 0.3,
                    force_label = False, 
                    has_label_expression = pl.col("TARGETID_desi") > 0,
                    split_seed = 26052013):
    """          
    Split sample into test and train samples using sklearn. 
    df = polars.DataFrame()
    force_desi : if True all sources with label (from DESI) are moved into the validation sample
    """
    if not force_label:
        return train_test_split(df, test_size=test_size, random_state=split_seed)
    n = len(df)
    n_test = int(np.ceil(test_size*n)) if test_size < 1 else int(test_size)
    

    df_label = df.filter(has_label_expression)
    df_no_label = df.filter(~has_label_expression)

    n_labeled = len(df_label)
    n_extra = n_test - n_labeled
    
    if n_extra < 0:  
        #Some labeled sources are moved into the train sample
        labeled_train, labeled_test = train_test_split(
                                        df_label,
                                        test_size=n_test,
                                        random_state=split_seed,)

        train_df = pl.concat([df_no_label, labeled_train], how="vertical")
        test_df = labeled_test

    elif n_extra == 0:
        train_df = df_no_label
        test_df = df_label

    else:
        no_label_train, no_label_test = train_test_split(
                                          df_no_label,
                                          test_size=n_extra,
                                          random_state=split_seed,)

        train_df = no_label_train
        test_df = pl.concat([df_label, no_label_test], how="vertical")
    
    return train_df, test_df


def split_data_errors_labels(df, features_to_use, extra = None, label_column = "label"):
    fluxes_1, fluxes_2 = lu.reconstruct_names_from_colors(features_to_use)
    fluxes = lu.get_generic_flux_columns(df.columns)
    fluxes_to_keep = [f for f in fluxes if (f in fluxes_1) or f in fluxes_2]
    other_features = [f for f in features_to_use if ("fwhm_aper_euclid" not in f) and ("-" not in f)]
    err_fluxes_to_keep = [f.replace("flux_", "fluxerr_") for f in fluxes_to_keep]
    err_other_features = [f"err_{f}" for f in other_features]
    for col in err_other_features:
        if col not in df.columns:
            df = df.with_columns(pl.lit(0.0).alias(col))
    
    data = df.select(fluxes_to_keep+other_features)
    errors = df.select(err_fluxes_to_keep+err_other_features)
    labels = df.select(label_column)

    if extra is not None:
        extra_df = df.select(extra)
        return data, errors, labels, extra_df

    return data, errors, labels

def _apply_mask(data, mask):
    if data is None:
        return None
    if isinstance(data, pl.DataFrame) or isinstance(data, pl.Series):
        return data.filter(mask)
    elif isinstance(data, torch.Tensor):
        mask_torch = torch.as_tensor(mask, dtype=torch.bool, device=data.device)
        return data[mask_torch]
    else:
        return data[mask, ...]

def get_labeled_dataset(X, labels, *args, errors = None):
    """negative labels are not labeled"""
    if isinstance(labels, pl.Series):
        mask = (labels.is_finite() & (labels >= 0)).to_numpy()

    elif isinstance(labels, torch.Tensor):
        mask = (torch.isfinite(labels) & (labels >= 0)).detach().cpu().numpy()

    else:
        labels_arr = np.asarray(labels)
        mask = np.isfinite(labels_arr) & (labels_arr >= 0)
    
    labeled_X = _apply_mask(X, mask)
    labeled_labels = _apply_mask(labels, mask)
    labeled_args = tuple(_apply_mask(arg, mask) for arg in args)

    if errors is not None:
        labeled_errors = _apply_mask(errors, mask)
        return labeled_X, labeled_labels, labeled_errors, *labeled_args

    return labeled_X, labeled_labels, *labeled_args


def print_info(df):
    print(f"N sources: {df.height}", flush = True)
    try:
        Nstars = df.filter(pl.col("label") == 0).height
        Ngal = df.filter(pl.col("label") == 1).height
        Nqso = df.filter(pl.col("label") == 2).height
        print(f"N sources matched with DESI: {Nstars + Ngal + Nqso}", flush = True)
        print(f"N Stars: {Nstars}", flush = True)
        print(f"N Galaxies: {Ngal}", flush = True)
        print(f"N QSOs: {Nqso}", flush = True)
    except pl.exceptions.ColumnNotFoundError:
        pass


def clean_data(df, config, verbose = True):
    snr_min = config.get("SNR_min", None)
    if snr_min is not None:
        len_in = df.height
        err_mag_columns = [c for c in df.columns if "magerr_" in c]
        df = filter_low_SNR(df, err_mag_columns, snr_min = snr_min)
        if verbose:
            print(f"Keeping {df.height} sources with SNR >= {snr_min}")
            print(f"Removed {len_in - df.height} sources with SNR < {snr_min}")
            print("-----")
    columns_required = config.get("features_to_use", df.columns)
    len_in = df.height
    df = replace_infs(df, columns_required)
    if config.get("FILL_NAN_VALUES", False):
        df = fill_nans(df, columns_required)
    else:
        df = drop_nans(df, columns_required)
        if verbose:
            print(f"Keeping {df.height} sources without NaN values")
            print(f"Removed {len_in - df.height} sources with NaN values")
            print("-----")

    return df



def data_pipeline(df, features, config, 
                  extra = None,
                  fill_nan = True,
                  return_scaler = False,
                  verbose = True):
    
    """Restituisce solo colori e labels e extra, eventualmente, prima per training, poi validation"""
    from ml import transform_fluxes
    features_to_use = config["features_to_use"]
    df = filter_low_SNR(df, ["magerr_detection"], config["SNR_min"])
    if fill_nan:
        df = fill_missing_fluxes(df, lu.get_generic_flux_columns(features), seed = 200)
        df = fill_nans(df, features) 
    else:
        features_required = np.unique(lu.reconstruct_names_from_colors(features_to_use)).tolist()
        df = drop_nans(df, features_required) 
        df = drop_nonpositives(df, features_required)

    df = df.with_columns(lu._get_label_column_expr("multilabel"))
    if verbose:
        print_info(df)
    train_df, validation_df = split_train_test(df, 
                                            test_size = config["TEST_SIZE"],
                                            force_label=config["FORCE_LABEL"],
                                            split_seed = config["SPLIT_SEED"])
    train_split = split_data_errors_labels(train_df, features_to_use, extra=extra)
    validation_split = split_data_errors_labels(validation_df, features_to_use, extra=extra)

    
    train_colors, validation_colors, _, _ = transform_fluxes.get_colors_pipeline(features_to_use=features_to_use,
                                                                        data = train_split[0],
                                                                        validation_data=validation_split[0])
    scaler, train_colors, validation_colors = scale_data(torch.tensor(train_colors, dtype =torch.float32), 
                                                torch.tensor(validation_colors, dtype =torch.float32),
                                                scaler = config["SCALER"],
                                                return_scaler=True)
    if return_scaler:
            return (train_colors, *train_split[1:]), (validation_colors, *validation_split[1:]), scaler

    return (train_colors, *train_split[1:]), (validation_colors, *validation_split[1:])








