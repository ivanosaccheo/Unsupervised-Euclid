import polars as pl
import pandas as pd
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, precision_score
from catboost import CatBoostClassifier
import numpy as np
from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing 


save_directory = su.get_save_directory(__file__, "output")

morphology_columns = ["mumax_minus_mag_euclid"]
extra_columns =["object_id_euclid", "SPECTYPE_desi"]
Nsteps = 500
remove_missing = False


df, features = lu.load_data(templatefit_magnitudes = True,
                            fwhm_magnitude_differences=True,
                            fwhm_values=(1,2,3,4),
                            add_errors=True,
                            morphology_columns=morphology_columns,
                            extra_columns=extra_columns)
df = preprocessing.filter_low_SNR(df, ["magerr_detection_total_ebv_euclid"], snr_min = 50)
df = df.with_columns(lu._get_label_column_expr(classifier_type="multilabel"))
df = df.filter(pl.col("label")>=0)

features_to_use =  [f for  f in features if ("err_"  not in f) and 
                    (("mag_" not in f) or (f=='mumax_minus_mag_euclid'))]



if remove_missing:
    df = preprocessing.drop_nans(df, features_to_use)

print(f"Using {len(df)} sources")

for classifier_type in ["QSO", "STAR", "GALAXY", "multilabel"]:

    df = df.with_columns(lu._get_label_column_expr(classifier_type=classifier_type))
    y = df["label"].to_numpy()
    x = df[features_to_use].to_numpy()
    scaler = StandardScaler()
    scaler.fit(x)
    x = scaler.transform(x)
    
    rows = []

    for step in range(Nsteps):
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.3, random_state=step)
        clf = CatBoostClassifier()
        clf.fit(x_train, y_train, verbose=False)
        predictions = clf.predict(x_test).squeeze()
        recall = recall_score(y_test, predictions, average = None)
        precision = precision_score(y_test, predictions, average = None)

        row = dict(zip(features_to_use, clf.get_feature_importance()))   
        for i, (r, p) in enumerate(zip(recall, precision)):
            row[f"recall_class_{i}"] = r
            row[f"precision_class_{i}"] = p

        rows.append(row)
        if step % 100 == 0:
            print(f"Step {step} done", flush=True)

    result_df = pd.DataFrame(rows)

    savename = f"feature_importance_{classifier_type}"
    if remove_missing:
        savename = savename + "_no_NaN.csv"
    else:
        savename = savename + "_all_sources.csv"

    result_df.to_csv(os.path.join(save_directory, savename), index = False)
    
    print(f"{classifier_type} done", flush=True)

