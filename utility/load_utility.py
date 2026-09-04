import os
import polars as pl 
from itertools import combinations
from collections import defaultdict
import numpy as np



BAND_ORDER = [
    "u", "g", "r", "i", "z",
    "VIS",
    "Y", "J", "H", "NIR",
    "W1", "W2", "W3", "W4" ]


def _get_basic_filter_expressions():
    filter_expressions =((pl.col("spurious_flag_euclid") <= 0.5) & 
                        (pl.col("det_quality_flag_euclid") == 0) &
                        (pl.col("vis_det_euclid") == 1) &
                        (pl.col("flag_h_euclid") <=0) &
                        (pl.col("flag_j_euclid") <=0) &
                        (pl.col("flag_y_euclid") <=0) &
                        (pl.col("flag_vis_euclid") <=0) &
                        (pl.col("flag_nir_stack_euclid") <=0) &
                        (pl.col("flag_i_ext_panstarrs_euclid") <=0) &
                        (pl.col("flag_i_ext_decam_euclid") <=0) &
                        (pl.col("flag_z_ext_hsc_euclid") <=0) &
                        (pl.col("flag_z_ext_decam_euclid") <=0) &
                        (pl.col("flag_g_ext_hsc_euclid") <=0) &
                        (pl.col("flag_g_ext_decam_euclid") <=0) &
                        (pl.col("flag_u_ext_megacam_euclid") <=0) &
                        (pl.col("flag_r_ext_megacam_euclid") <=0)&
                        (pl.col("flag_r_ext_decam_euclid")<=0)
                        ) 
    return filter_expressions

def _get_old_filter_expressions():
    filter_expressions =((pl.col("spurious_flag_euclid") <= 0.5) & 
                        (pl.col("det_quality_flag_euclid") == 0) &
                        (pl.col("vis_det_euclid") == 1)) 
    return filter_expressions


def _get_magnitudes_expression(flux_columns, prefix = "mag"):
    magnitude_names = get_magnitudes_names(flux_columns, prefix = prefix)
    expression = [(-2.5 * pl.col(f).log10() + 23.9).alias(m) 
                  for (f,m) in zip(flux_columns, magnitude_names)]
    return expression, magnitude_names

def _get_errors_magnitudes_expression(flux_columns, error_columns, prefix = "magerr"):
    error_names = get_magnitudes_names(flux_columns, prefix = prefix)
    expression = [(((2.5/np.log(10)) * pl.col(err) / pl.col(f)).abs()).alias(m) 
                  for (f, err, m) in zip(flux_columns, error_columns, error_names)]
    return expression, error_names


def _get_color_expression(pairs, color_names):
    expressions = [
    (pl.when((pl.col(f1) > 0) & (pl.col(f2) > 0))
       .then(-2.5 * (pl.col(f1) / pl.col(f2)).log10())
       .otherwise(None)
       .alias(name))
    for (f1, f2), name in zip(pairs, color_names)]
    return expressions


def _get_errors_color_expression(pairs, err_pairs, err_names):
    """pairs refer to flux columns pairs"""
    err_expressions = [(2.5/np.log(10)*(
                    (pl.col(err1) / pl.col(f1)).pow(2) + 
                    (pl.col(err2) / pl.col(f2)).pow(2)
                    ).sqrt()).alias(name)
                    for (f1, f2), (err1,err2), name in zip(pairs, err_pairs, err_names)]
    return err_expressions


def _get_ebv_correction_expression(ebv_corrected_columns, non_ebv_corrected_columns, prefix = "delta_mag_ebv"):
    names = get_ebv_delta_mag_names(ebv_corrected_columns, prefix = prefix)
    expression = [(-2.5*(pl.col(non_corrected)/pl.col(corrected)).log10()).alias(name)
                  for (corrected, non_corrected, name) in zip(ebv_corrected_columns, non_ebv_corrected_columns, names)]
    return expression

def _get_ebv_color_correction_expression(color_pairs, colors_names):
    #Requires magnitude correction to be already computed
    #Color corrected = Color - (delta_mag1 -delta_mag2)
    columns_1 = get_ebv_delta_mag_names([i[0] for i in color_pairs])
    columns_2 = get_ebv_delta_mag_names([i[1] for i in color_pairs])
    ebv_correction_expr = ([((pl.col(name) - (pl.col(col_1)-pl.col(col_2))).alias(name)) 
                           for (name, col_1, col_2) in zip(colors_names, columns_1, columns_2)])
    return ebv_correction_expr


def _get_ebv_flux_correction_expression(flux_columns, delta_ebv_names = None):
    #Requires magnitude correction to be already computed
    if delta_ebv_names is None:
        delta_ebv_names =  get_ebv_delta_mag_names(flux_columns)
    ebv_correction_expr = ([(pl.col(flux_col) * (10 ** (0.4 * pl.col(delta_ebv_name)))).alias(flux_col) 
                            for flux_col, delta_ebv_name in zip(flux_columns, delta_ebv_names)]) 
    return ebv_correction_expr


def get_ebv_delta_mag_names(flux_columns, prefix = "delta_mag_ebv"):
    names = [_replace_flux_prefix(col, prefix) for col in flux_columns]
    names = [name.split("_total_")[0] if '_total_' in name else name for name in names]
    names = [name.split('fwhm_')[0][:-2] if 'fwhm_' in name else name for name in names] 
    names = [name.replace("_ext_", "_") for name in names]
    names = [name.replace("_detection", "_vis") if name.endswith("_detection") else name for name in names]
    return names

def _replace_flux_prefix(name, prefix):
    if not name.startswith("flux_"):
        raise ValueError(f"Unexpected column name: {name}")
    if prefix == "":
        return name[len("flux_"):]  # rimuove solo "flux_"
    return name.replace("flux_", f"{prefix}_", 1)

def _band_key(col, band_order=BAND_ORDER):
    for i, band in enumerate(band_order):
        if f'_{band.lower()}_' in col.lower():
            return i
    return len(band_order)

def _sort_flux_columns_by_wavelength(flux_columns, band_order=BAND_ORDER):
    
    return sorted(flux_columns, key=lambda col: _band_key(col, band_order))


def _get_label_column_expr(classifier_type, pstar_min  = 0.9, pstar_max = 0.1, label_name ="label"):

    if classifier_type in ["GALAXY", "STAR", "QSO"]:
        expression = (pl.when(pl.col("SPECTYPE_desi") == classifier_type).then(1)
                      .when(pl.col("SPECTYPE_desi").is_in(["GALAXY", "STAR", "QSO"]))
                      .then(0)
                      .otherwise(-1).alias(label_name))
    elif classifier_type == "multilabel":
        
        expression = (pl.when(pl.col("SPECTYPE_desi") == "STAR").then(0)
                        .when(pl.col("SPECTYPE_desi") == "GALAXY").then(1)
                        .when(pl.col("SPECTYPE_desi") == "QSO").then(2)
                        .otherwise(-1).alias(label_name))
    elif classifier_type == "binary":

        expression = (pl.when((pl.col("phz_star_prob_euclid") > pstar_min) & (pl.col("mumax_minus_mag_euclid") < -2.6)).then(0)
                        .when((pl.col("phz_star_prob_euclid") < pstar_max) & (pl.col("mumax_minus_mag_euclid") > -2.6)).then(1)
                        .otherwise(-1).alias(label_name))
                             
    else:
        raise ValueError("Wrong classifier specified")
    
    return expression


def get_color_pairs(flux_columns1, flux_columns2=None, band_order=BAND_ORDER):
    if flux_columns2 is None:
        flux_columns1 = _sort_flux_columns_by_wavelength(
            flux_columns1, band_order=band_order
        )
        return list(combinations(flux_columns1, r=2))

    return [
        tuple(sorted((f1, f2), key=lambda col: _band_key(col, band_order=band_order)))
        for f1, f2 in zip(flux_columns1, flux_columns2)
    ]

def get_ebv_magnitude_correction(lf):
    """For a given band returns the EBV correction in magnitudes"""
    schema = lf.collect_schema()
    ebv_corrected_columns = get_templatefit_flux_columns(schema, ebv_corrected=True)
    non_ebv_corrected_columns = [col.replace("_ebv_","_") for col in ebv_corrected_columns]
    expression = _get_ebv_correction_expression(ebv_corrected_columns, non_ebv_corrected_columns)
    return lf.with_columns(expression)


def get_magnitudes(lf, flux_columns, 
                   error_columns = None, 
                   prefix = "mag", 
                   return_names = True):
    if isinstance(flux_columns, str):
        flux_columns =[flux_columns]
    expression, names  = _get_magnitudes_expression(flux_columns, prefix = prefix)
    if error_columns is not None:
        expression_err, names_err = _get_errors_magnitudes_expression(flux_columns, 
                                                                      error_columns, 
                                                                      prefix =prefix+"err")
        expression = expression + expression_err
        names = names + names_err
    if return_names:
        return lf.with_columns(expression), names
    return lf.with_columns(expression)

def get_colors(lf, flux_columns1, 
               flux_columns2 = None, 
               err_flux_columns1 = None,
               err_flux_columns2 = None,
               return_names = True,
               prefix = "", 
               apply_ebv_correction = True,
               band_order = BAND_ORDER):
    
    pairs = get_color_pairs(flux_columns1,flux_columns2=flux_columns2,
                            band_order=band_order,)
    names = get_color_names_from_pairs(pairs, prefix=prefix)
    
    expressions = _get_color_expression(pairs, names)
    
    lf = lf.with_columns(expressions)

    if apply_ebv_correction:
        ebv_expressions = _get_ebv_color_correction_expression(pairs, names)
        lf = lf.with_columns(ebv_expressions)
    
    if err_flux_columns1 is not None:
        err_pairs = get_color_pairs(err_flux_columns1, flux_columns2 = err_flux_columns2,
                                    band_order = band_order)
        err_names = ["err_" + name for name in names]
        err_expressions = _get_errors_color_expression(pairs, err_pairs, err_names)
        lf = lf.with_columns(err_expressions)
        names.extend(err_names)

    if return_names:
        return lf, names
    return lf


def get_magnitudes_names(flux_columns, prefix="mag"):
    return [_replace_flux_prefix(col, prefix) for col in flux_columns]


def get_color_names_from_pairs(pairs, prefix=""):
    return [
        f"{_replace_flux_prefix(f1, prefix)}-{_replace_flux_prefix(f2, prefix)}"
        for f1, f2 in pairs
    ]


def get_float_columns(schema):
    return [name for name, dtype in schema.items() if dtype.is_float()]

def get_numeric_columns(schema):
    return [name for name, dtype in schema.items() if dtype.is_numeric()]

def get_error_columns(schema):
    return [name for name in schema.keys() if "err_" in name]

def get_generic_flux_columns(column_names):
    return [col for col in column_names if col.startswith("flux_")]


def get_templatefit_flux_columns(schema, ebv_corrected=True, add_vis = True):
    cols = []

    for name in schema.names():
        if (
            "flux_" in name
            and "_euclid" in name
            and "_templfit_" in name
            and "_total_" in name
        ):
            if ebv_corrected and "_ebv_" in name:
                cols.append(name)
            elif not ebv_corrected and "_ebv_" not in name:
                cols.append(name)
    
    if add_vis:
        name = "flux_detection_total_euclid" if not ebv_corrected else "flux_detection_total_ebv_euclid"
        if name in schema.names():
            cols.append(name)
    return cols


def get_fwhm_flux_columns(schema, fwhm_values=None,
                          excluded_cols = ("_g_ext_jpcam", "_u_ext_decam", "z_ext_panstarrs")):
    cols = []

    for name in schema.names():
        if (
            "flux_" in name
            and "_euclid" in name
            and "_total_" not in name
            and "_nir_stack_" not in name
            and all(excluded not in name for excluded in excluded_cols)
        ):
            if fwhm_values is None:
                if "fwhm_aper_" in name:
                    cols.append(name)
            else:
                for f in fwhm_values:
                    if f"{f}fwhm_aper_" in name:
                        cols.append(name)
                        break
    return cols

def get_fluxerror_columns(schema, flux_columns):
    error_columns = [f.replace("flux_", "fluxerr_") for f in flux_columns]
    missing = [col for col in error_columns if col not in schema.names()]
    if missing:
        raise KeyError(f"Missing column in the schems: {missing}")
    return error_columns


def _group_fwhm_columns_by_band(fwhm_columns):
    """Returns a dictionary where each key is a band and the items are the names 
    of the columns with different apertures for that same band """
    grouped = defaultdict(list)
    for col in fwhm_columns:
        parts = col.split("_")
        if len(parts) < 2 or (parts[0] not in ("flux", "fluxerr", "mag", "magerr")):
            continue
        fwhm_idx = None
        for i, part in enumerate(parts):
            if part.endswith("fwhm"):
                fwhm_idx = i
                break
        if fwhm_idx is None:
            continue
        band_key = "_".join(parts[1:fwhm_idx])
        grouped[band_key].append(col)
    return dict(grouped)


def _retrieve_fwhm_number(col):
    for part in col.split("_"):
        if part.endswith("fwhm"):
            return int(part.replace("fwhm", ""))
    return None

def _get_fwhm_pairs(fwhm_columns, 
                    fwhm_values = (1,2,3,4),
                    prefix = "diff"
                    ):
    grouped_apertures = _group_fwhm_columns_by_band(fwhm_columns)
    pairs = [] 
    names = []
    for band in sorted(grouped_apertures):
        cols = grouped_apertures[band]
        cols_by_fwhm = {_retrieve_fwhm_number(col): col for col in cols}
        for fwhm_1, fwhm_2 in zip(fwhm_values[:-1], fwhm_values[1:]):
            if fwhm_1 not in cols_by_fwhm or fwhm_2 not in cols_by_fwhm:
                continue
            aper_1 = cols_by_fwhm[fwhm_1]
            aper_2 = cols_by_fwhm[fwhm_2]
            name = f"{prefix}_{band}_{fwhm_1}fwhm_{fwhm_2}fwhm"
            pairs.append((aper_1, aper_2))
            names.append(name)
            
    return pairs, names

def parse_color_into_bands(color_name):
     parts = color_name.split("-")
     return parts
    
def reconstruct_names_from_colors(color_names):
    fluxes_1, fluxes_2 = [], []
    for name in color_names:
        if ("fwhm_aper_euclid" in name) and ("-" in name):
            parts = parse_color_into_bands(name)
            fluxes_1.append("flux_" + parts[0])
            fluxes_2.append("flux_" + parts[1])
    return fluxes_1, fluxes_2

def reconstruct_bands_from_colors(color_names):
    bands_1, bands_2 = [], []
    for name in color_names:
        if ("fwhm_aper_euclid" in name) and ("-" in name):
            parts = name.split("-")
            bands_1.append(parts[0])
            bands_2.append(parts[1])
    return bands_1, bands_2


def get_color_names_from_features(features_list):
    """Data una lista di features con lo schema dei nomi di ranked features, 
       restituisce la lista di quelle che sono colori"""
    colors_features = [name for name in features_list if ("fwhm_aper_euclid" in name) and ("-" in name)]
    return colors_features
    

def get_flux_indexes(df, fluxes):
    return [df.get_column_index(f) for f in fluxes]

def get_color_pairs_indexes(df, fluxes_1, fluxes_2):
    """Restituisce gli indici in coppia da utilizzare per generare i colori
    secondo le combianzoni previste"""
    pairs = []
    for f1, f2 in zip(fluxes_1, fluxes_2):
        idx1 = df.get_column_index(f1)
        idx2 = df.get_column_index(f2)
        pairs.append((idx1, idx2))
    return pairs


def _replace_diff_name(name):
    if not name.startswith("diff_"):
        return name
    part1, part2 = name.split("fwhm_")
    part1 = part1.replace("diff_", "")
    band_name = part1[:-1]
    part1 = part1 + "fwhm_aper_euclid"
    part2 = band_name + part2 + "_aper_euclid"
    return f"{part1}-{part2}"


def read_ranked_features(kind = "multilabel", 
                        Nmax = 40,
                        max_correlation = 1,
                        replace_diff_names = True,
                        keep_diff_features = True,
                  directory = "exploration/output"):
    filename = f"ranked_features_{kind}.dat"
    features = pl.read_csv(os.path.join(directory, filename), separator=" ")
    features = features.filter(pl.col("max_abs_correlation")<=max_correlation)
    features = features[:Nmax]
    features = features["Name"].to_list()
    if not keep_diff_features:
       features = [f for f in features if not f.startswith("diff_")]
       return features
    if replace_diff_names:
        features = [_replace_diff_name(name) for name in features]
    return features


####This is just a convenient function
def load_data(
    file_path = "/scratch/extra/ELSA/ivano.saccheo2/DR1/EDFN_teresa_parquet",
    *,
    templatefit_magnitudes = True,
    fwhm_magnitudes = False,
    fwhm_colors= True,
    fwhm_values = (1,2,3,4),
    fwhm_magnitude_differences = True,
    add_errors = True,
    filter_expressions = _get_basic_filter_expressions(),
    extra_columns = ("object_id_euclid",),
    morphology_columns = ("mumax_minus_mag_euclid",),
    apply_ebv_correction = True,
    _debug = False, 
    ):
    
    filename = "catalogue_tile102157951_final.parquet" if _debug else "*.parquet"
    lf = pl.scan_parquet(os.path.join(file_path, filename))
    schema = lf.collect_schema()

    features = []
    
    if filter_expressions is not None:
        lf = lf.filter(filter_expressions)
   
    if templatefit_magnitudes:
        flux_columns = get_templatefit_flux_columns(schema)
        error_columns = None
        if add_errors:
            error_columns = get_fluxerror_columns(schema, flux_columns)
        lf, mag_names = get_magnitudes(lf, flux_columns, error_columns=error_columns)
        features.extend(mag_names)
    
    if apply_ebv_correction:
        lf = get_ebv_magnitude_correction(lf)

    
    if fwhm_magnitudes:
        fwhm_flux_columns = get_fwhm_flux_columns(schema, fwhm_values=fwhm_values)
        fwhm_error_columns = None
        if add_errors:
            fwhm_error_columns = get_fluxerror_columns(schema, fwhm_flux_columns)
        lf, mag_names = get_magnitudes(lf, fwhm_flux_columns, error_columns=fwhm_error_columns)
        features.extend(mag_names)
        if apply_ebv_correction:
            delta_ebv_names =  get_ebv_delta_mag_names(fwhm_flux_columns)
            ebv_correction_expr = ([(pl.col(mag_name) - pl.col(delta_ebv_name)).alias(mag_name)
                                  for (mag_name, delta_ebv_name) in zip(mag_names, delta_ebv_names)])
            lf = lf.with_columns(ebv_correction_expr)

    if fwhm_colors:
        for fwhm in fwhm_values:
            fwhm_flux_columns = get_fwhm_flux_columns(schema,fwhm_values=[fwhm])
            error_fwhm_flux_columns = None
            if add_errors:
                error_fwhm_flux_columns = get_fluxerror_columns(schema, fwhm_flux_columns)
            lf, names = get_colors(lf, fwhm_flux_columns, 
                                   err_flux_columns1= error_fwhm_flux_columns,
                                   apply_ebv_correction = apply_ebv_correction)
            features.extend(names)
    
    if fwhm_magnitude_differences:
        fwhm_flux_columns = get_fwhm_flux_columns(schema,fwhm_values=fwhm_values)
        fwhm_pairs, difference_names = _get_fwhm_pairs(fwhm_flux_columns, fwhm_values = fwhm_values)
        difference_expressions = _get_color_expression(fwhm_pairs, difference_names)
        lf = lf.with_columns(difference_expressions)
        features.extend(difference_names)
        if add_errors:
            error_fwhm_flux_columns = get_fluxerror_columns(schema, fwhm_flux_columns)
            err_fwhm_pairs, err_difference_names = _get_fwhm_pairs(error_fwhm_flux_columns, 
                                                    fwhm_values = fwhm_values,
                                                    prefix = "err_diff")
            err_difference_expressions = _get_errors_color_expression(fwhm_pairs, 
                                                                      err_fwhm_pairs,
                                                                      err_difference_names)
            lf = lf.with_columns(err_difference_expressions)
            features.extend(err_difference_names)
    
    morphology_columns = list(morphology_columns or [])
    extra_columns = list(extra_columns or [])

    feature_columns = features + morphology_columns
    
    df = lf.select(extra_columns +  feature_columns).collect()
    null_counts = df.fill_nan(None).null_count()
    df = df.select((c for c in df.columns if null_counts[c][0]<df.height)) 
    feature_columns = [f for f in feature_columns if f in df.columns]

    return df, feature_columns


def load_flux_data(
    file_path = "/scratch/extra/ELSA/ivano.saccheo2/DR1/EDFN_teresa_parquet",
    *,
    templatefit_fluxes = False,
    fwhm_fluxes = True,
    fwhm_values = (1,2,3,4),
    add_errors = True,
    filter_expressions = _get_basic_filter_expressions(),
    extra_columns = ("object_id_euclid",),
    morphology_columns = ("mumax_minus_mag_euclid",),
    detection_mag = True,
    apply_ebv_correction = True,
    _debug = False, 
    ):

    filename = "catalogue_tile102157951_final.parquet" if _debug else "*.parquet"
    lf = pl.scan_parquet(os.path.join(file_path, filename))
    schema = lf.collect_schema()


    morphology_columns = list(morphology_columns or [])
    extra_columns = list(extra_columns or [])

    if filter_expressions is not None:
        lf = lf.filter(filter_expressions)
    
    if detection_mag:
        flux_col = "flux_detection_total_ebv_euclid"
        err_col = "fluxerr_detection_total_ebv_euclid"
        expressions = ((-2.5 * pl.col(flux_col).log10() + 23.9).alias("mag_detection"),
                       (((2.5/np.log(10)) * pl.col(err_col) / pl.col(flux_col)).abs()).alias("magerr_detection"))
        lf = lf.with_columns(expressions)
        extra_columns.extend(["mag_detection", "magerr_detection"])

    features = []

    if apply_ebv_correction:
        lf = get_ebv_magnitude_correction(lf)
    
    if templatefit_fluxes:
        flux_columns = get_templatefit_flux_columns(schema)
        features.extend(flux_columns)
        if add_errors:
            error_columns = get_fluxerror_columns(schema, flux_columns)
            features.extend(error_columns)
    
    if fwhm_fluxes:    
        fwhm_flux_columns = get_fwhm_flux_columns(schema, fwhm_values=fwhm_values)
        features.extend(fwhm_flux_columns)
        if apply_ebv_correction:
            delta_ebv_names =  get_ebv_delta_mag_names(fwhm_flux_columns)
            ebv_correction_expr = _get_ebv_flux_correction_expression(fwhm_flux_columns,delta_ebv_names = delta_ebv_names)
            lf = lf.with_columns(ebv_correction_expr)

        if add_errors:
            fwhm_error_columns = get_fluxerror_columns(schema, fwhm_flux_columns)
            features.extend(fwhm_error_columns)
            if apply_ebv_correction:
                ebv_correction_expr_errors = _get_ebv_flux_correction_expression(fwhm_error_columns, delta_ebv_names = delta_ebv_names)
                lf = lf.with_columns(ebv_correction_expr_errors)
                                             

    feature_columns = features + morphology_columns
    df = lf.select(extra_columns +  feature_columns).collect()
    null_counts = df.fill_nan(None).null_count()
    df = df.select((c for c in df.columns if null_counts[c][0]<df.height)) 
    feature_columns = [f for f in feature_columns if f in df.columns]

    return df, feature_columns
