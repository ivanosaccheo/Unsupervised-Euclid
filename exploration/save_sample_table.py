####Saing the as a table used for tlimiting
import os
import numpy as np 
import polars as pl 


from utility import load_utility as lu 
from utility import save_utility as su
from ml import preprocessing


save_directory = su.get_save_directory(__file__, "data")



df, features = lu.load_data(extra_columns=["object_id_euclid","TARGETID_desi", "SPECTYPE_desi"])
err_col_name = ["magerr_detection_total_ebv_euclid"]

df = preprocessing.filter_low_SNR(df, err_col_name, snr_min=50)
df = df.with_columns(lu._get_label_column_expr("multilabel"))

metadata = {"SNR_vis_min" : 50,
            "spurious_prob_max" : 0.5,
            "det_quality_flag" : 0,
            "ebv_corrected" : True,
            "vis_detected" : True}
df.write_parquet(file = os.path.join(save_directory, "EDFN_vis_SNR50_colors.parquet"))


