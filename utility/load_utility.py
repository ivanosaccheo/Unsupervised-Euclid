import os
import polars as pl 
from itertools import combinations
from collections import defaultdict
import numpy as np
from my_functions.astro_utility import filtro as Filtro
from utility import astro_utility as au 


BAND_ORDER = [
    "u", "g", "r", "i", "z",
    "VIS",
    "Y", "J", "H", "NIR",
    "W1", "W2", "W3", "W4" ]



def _get_basic_filter_expressions(field = None):
    filter_expressions =((pl.col("SPURIOUS_FLAG") == 0) & 
                        (pl.col("DET_QUALITY_FLAG") == 0) &
                        (pl.col("VIS_DET") == 1) &
                        (pl.col("FLAG_H") ==0) &
                        (pl.col("FLAG_J") ==0) &
                        (pl.col("FLAG_Y") ==0) &
                        (pl.col("FLAG_VIS") ==0) &
                        (pl.col("FLAG_NIR_STACK") ==0) &
                        (pl.col("FLAG_I_EXT_PANSTARRS") ==0) &
                        (pl.col("FLAG_I_EXT_DECAM") ==0) &
                        (pl.col("FLAG_Z_EXT_HSC") ==0) &
                        (pl.col("FLAG_Z_EXT_DECAM") ==0) &
                        (pl.col("FLAG_G_EXT_HSC") ==0) &
                        (pl.col("FLAG_G_EXT_DECAM") ==0) &
                        (pl.col("FLAG_U_EXT_MEGACAM") ==0) &
                        (pl.col("FLAG_R_EXT_MEGACAM") ==0) &
                        (pl.col("FLAG_R_EXT_DECAM")==0)
                        )
    if field is not None and ((field.lower() == "nord") or field.lower() =="north"):
        filter_expressions = (filter_expressions & (pl.col("FLAG_I2_EXT_HSC")==0) &  (pl.col("FLAG_R2_EXT_HSC")==0))
    return filter_expressions.fill_null(True)


def _get_flux_columns_dictionary(field, fwhm):
    _band_dictionary_nord = {"g" : f"FLUX_G_EXT_HSC_{fwhm}FWHM_APER",
                             "r" : f"FLUX_R2_EXT_HSC_{fwhm}FWHM_APER",
                             "i" : f"FLUX_I2_EXT_HSC_{fwhm}FWHM_APER",
                             "z" : f"FLUX_Z_EXT_HSC_{fwhm}FWHM_APER"
                               } 
    _band_dictionary_sud = {"g" : f"FLUX_G_EXT_DECAM_{fwhm}FWHM_APER",
                             "r" : f"FLUX_R_EXT_DECAM_{fwhm}FWHM_APER",
                             "i" : f"FLUX_I_EXT_DECAM_{fwhm}FWHM_APER",
                             "z" : f"FLUX_Z_EXT_DECAM_{fwhm}FWHM_APER"
                             } 
    
    _band_dictionary_euclid = {"vis" : f"FLUX_VIS_{fwhm}FWHM_APER",
                               "y" : f"FLUX_Y_{fwhm}FWHM_APER",
                               "j" : f"FLUX_J_{fwhm}FWHM_APER",
                               "h" : f"FLUX_H_{fwhm}FWHM_APER"
                              }
    if field in ["south", "sud", "fornax"]: 
        band_dict = _band_dictionary_sud | _band_dictionary_euclid
    elif field in ["nord", "north"]:
        band_dict = _band_dictionary_nord | _band_dictionary_euclid

    return band_dict


def get_filter_name_dictionary(field):
    _filter_dictionary_nord = {"g" : "hsc.g",
                               "r" : "hsc.r",
                               "i" : "hsc.i",
                               "z" : "hsc.z",
                               } 
    _filter_dictionary_sud =  {"g" : "decam.g",
                               "r" : "decam.r",
                               "i" : "decam.i",
                               "z" : "decam.z",
                               } 
    
    _filter_dictionary_euclid = {"vis" : "vis.vis",
                               "y" : "nisp.y",
                               "j" : "nisp.j",
                               "h" : "nisp.h",
                              }
    if field in ["south", "sud", "fornax"]: 
        filter_dict = _filter_dictionary_sud | _filter_dictionary_euclid
    elif field in ["nord", "north"]:
        filter_dict = _filter_dictionary_nord | _filter_dictionary_euclid

    return filter_dict
    


def _get_flux_columns_names(field, fwhm,  bands = ["g", "r", "i", "z", "vis", "y", "j", "h"]):
    band_dict = _get_flux_columns_dictionary(field, fwhm)
    return [band_dict[band] for band in bands]


def _get_color_expression(f1, f2, color_name):
    expression = (pl.when((pl.col(f1) > 0) & (pl.col(f2) > 0))
       .then(-2.5 * (pl.col(f1) / pl.col(f2)).log10())
       .otherwise(None)
       .alias(color_name))
    return expression


def _get_errors_color_expression(f1, f2, err1, err2,  error_name):
    err_expression = ((2.5/np.log(10)*(
                    (pl.col(err1) / pl.col(f1)).pow(2) + 
                    (pl.col(err2) / pl.col(f2)).pow(2)
                    ).sqrt()).alias(error_name))
    return err_expression


def compute_colors(df, 
           field,
           combinations = ["g-r", "r-i", "i-z", "z-y", "y-j", "j-h", "g-vis", "r-y", "i-j", "z-h"],
           add_errors = True,
           fwhm = (4, )):
    color_expressions = []
    color_error_expressions = []
    for f in fwhm:
        band_dict = _get_flux_columns_dictionary(field, f)
        for combination in combinations:
            band1, band2 = combination.split("-")
            f1, f2 = band_dict[band1], band_dict[band2]
            color_name = f"{combination}_{f}fwhm"
            color_expressions.append(_get_color_expression(f1, f2, color_name))
            if add_errors:
                error_name = f"err_{combination}_{f}fwhm"
                err1 = f1.replace("FLUX_", "FLUXERR_")
                err2 = f2.replace("FLUX_", "FLUXERR_")                 
                color_error_expressions.append(_get_errors_color_expression(f1, f2, err1, err2, error_name))
               
    return df.with_columns(color_expressions + color_error_expressions)



def get_color_mw_ebv_corrections(mw_ext_values, 
                                 field = "sud",
                                 combinations=['g-r', 'r-i', 'i-z', 'z-y', 'y-j', 'j-h', 'g-vis', 'r-y', 'i-j', 'z-h'],
                                 bb_temperature = 10000,):
    filter_dictionary = get_filter_name_dictionary(field)
    ebv = np.linspace(0,0.25, 200)
    filter_corrections = {}
    for i, (key, name) in enumerate(filter_dictionary.items()):
        filtro = Filtro(name)
        wav = filtro.transmission[:,0]
        transmission = filtro.transmission[:,1]
        a_filter = au.get_mw_extinction(wav, transmission, ebv, temperature = bb_temperature)
        filter_corrections[key] = a_filter

    correction_total = []
    for combination in combinations:
        band1, band2 = combination.split("-")
        correction_1, correction_2 = filter_corrections[band1], filter_corrections[band2]
        correction_total.append(np.interp(mw_ext_values, ebv, correction_1) - np.interp(mw_ext_values, ebv, correction_2) )
    
    correction_total = np.asarray(correction_total).T

    return correction_total



def _get_snr_boolean_expressions(snr_min, field, fwhm, bands = ("g", "r", "i", "z", "vis", "y", "j", "h") ):
    if isinstance(bands, str):
        bands = [bands]
    columns_names = _get_flux_columns_names(field, fwhm,  bands = bands)
    expressions = []
    for col_name in columns_names:
        expressions.append((pl.col(col_name) /pl.col(col_name.replace("FLUX_", "FLUXERR_")) > snr_min))
    return expressions
    

def load_schema(field):
    maindir = "/scratch/extra/ELSA/ivano.saccheo2/DR1"
    if field in ["north", "nord"]:
        directory = "EDFN_DEEP"
    elif field in ["south", "sud"]:
        directory = "EDFS_DEEP"
    elif field == "fornax":
        directory = "EDFF_DEEP"

    fname = os.path.join(maindir,directory)
    lf = pl.scan_parquet(fname)
    return lf.collect_schema()


def match_with_desi(df, max_sep = 1, max_rank =1, 
                    max_n_matches = 1,
                    columns = ["SPECTYPE_desi", "Z_desi"]):
    desi_name = "/scratch/extra/ELSA/ivano.saccheo2/DR1/DESI_matched_EDFN_DEEP.parquet"
    desi_df = pl.read_parquet(desi_name).filter((pl.col("separation_arcsec") <= max_sep,
                                                 pl.col("match_rank") <= max_rank,
                                                 pl.col("n_matches") <= max_n_matches,))
    desi_df = desi_df.select(columns + ["OBJECT_ID"])
    return df.join(desi_df, on = "OBJECT_ID", how = "left")


def load_flux_data(field, fwhm = (4,), 
              default_columns = ["OBJECT_ID", "RIGHT_ASCENSION", "DECLINATION", "MUMAX_MINUS_MAG", "GAL_EBV", "FWHM"],
              extra_columns = [],
              vis_snr_min = 3,
              add_errors = True,
              debug = False,
              keep_all_columns = False,
              collect = True):
    maindir = "/scratch/extra/ELSA/ivano.saccheo2/DR1"
    if field in ["north", "nord"]:
        directory = "EDFN_DEEP"
        tile_name = "tile_101836934.parquet"
    elif field in ["south", "sud"]:
        directory = "EDFS_DEEP"
        tile_name = "tile_101293166.parquet"
    elif field == "fornax":
        directory = "EDFF_DEEP"
        tile_name  = "tile_101377080.parquet"

    fname = os.path.join(maindir,directory, tile_name) if debug else os.path.join(maindir,directory)
    lf = pl.scan_parquet(fname, extra_columns='ignore')
    lf = lf.filter(_get_basic_filter_expressions(field = field))

    lf = lf.filter(pl.col("FLUX_DETECTION_TOTAL")/pl.col("FLUXERR_DETECTION_TOTAL") >= vis_snr_min)

    flux_columns = []
    fluxerror_columns = []
    for f in fwhm:
        flux_columns.extend(_get_flux_columns_names(field, f,))
    
    if add_errors:
        fluxerror_columns = [col.replace("FLUX_", "FLUXERR_") for col in flux_columns]

    if not keep_all_columns:
        columns_to_keep = default_columns + extra_columns + flux_columns + fluxerror_columns
        lf = lf.select(columns_to_keep)

    return lf.collect() if collect else lf