import json 
import os
import numpy as np 
import polars as pl 
import hdbscan

from utility import load_utility as lu 
from ml import load_models, preprocessing


def get_summary_df(truth, predicted):
    df = pl.DataFrame({"truth" : truth,
                       "cluster" : predicted})
    summary_df = df.group_by(["cluster", "truth"]).agg(pl.len().alias("n")).fill_null(0).pivot(on = "truth", index = "cluster", values = "n").sort("cluster")
    return summary_df.fill_null(0)

def get_star_metrics(df):
    noise_fraction = df.filter(pl.col("cluster") == -1 ).height / df.height
    star_clusters = df.filter((pl.col("1")> pl.col("0")) & (pl.col("cluster") != -1))["cluster"]
    if len(star_clusters) >0:
        star_clusters_df = df.filter(pl.col("cluster").is_in(star_clusters.implode()))
        n_star_in_star_clusters = star_clusters_df["1"].sum()
        n_total_in_star_clusters = star_clusters_df.select(["0", "1"]).sum_horizontal().sum()
        n_total_stars = df["1"].sum()

        precision = n_star_in_star_clusters / n_total_in_star_clusters
        completeness = n_star_in_star_clusters / n_total_stars
        N_star_clusters = star_clusters.len()
    else:
        completeness = 0
        precision = 0
        N_star_clusters = 0
        

    return noise_fraction, precision, completeness, N_star_clusters


model_directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/saved_models/SCARF_fine_tuning")
filenames = [i for i in os.listdir(model_directory) if i.endswith(".json")]
filenames = [i.replace(".json", "") for i in filenames]
with open(os.path.join(model_directory, filenames[0] + ".json"), "r") as f:
        config = json.load(f)

df, features = lu.load_flux_data(extra_columns = ["object_id_euclid", "SPECTYPE_desi", "phz_star_prob_euclid"],
                                 filter_expressions=lu._get_old_filter_expressions())
train_split,  validation_split = preprocessing.data_pipeline(df, features, 
                                                             config, 
                                                             extra = ["object_id_euclid",
                                                                    "phz_star_prob_euclid",
                                                                    "mumax_minus_mag_euclid",
                                                                    "SPECTYPE_desi"])
extra_df = validation_split[-1]

is_star = (extra_df["mumax_minus_mag_euclid"]<-2.6) & (extra_df["phz_star_prob_euclid"]>0.9)
not_star = (extra_df["mumax_minus_mag_euclid"]>-2.6) & (extra_df["phz_star_prob_euclid"]<0.1)
truth = -1*np.ones(len(extra_df), dtype = int)
truth[is_star] = 1
truth[not_star] =0


dictionary = {}
print("Finished loading data")

for i, filename in enumerate(filenames):
    print(f'Starting {i}', flush = True)
    temp_dict = {}
    with open(os.path.join(model_directory, filename + ".json"), "r") as f:
        config = json.load(f)

    temp_dict["loss_temperature"] = config["loss_temperature"]
    temp_dict["corruption_rate"] = config["corruption_rate"]
    model = load_models.load_model(config, model_filename=filename, model_type="SCARF",
                                    save_directory=model_directory)
    model.eval()
    embeddings = model.get_embeddings(validation_split[0]).detach().cpu().numpy()

    clusterer = hdbscan.HDBSCAN(min_samples = 100, min_cluster_size = 500)
    clusterer.fit(embeddings)

    summary_df = get_summary_df(truth, predicted=clusterer.labels_)
    noise_fraction, precision, completeness,  N_star_clusters = get_star_metrics(summary_df)
    temp_dict["noise_fraction"] = float(noise_fraction)
    temp_dict["N_star_clusters"] = int(N_star_clusters)
    temp_dict["completeness"] = float(completeness)
    temp_dict["precision"] = float(precision)
    dictionary[filename] = temp_dict
    

with open(os.path.expanduser("~/WORK/euclid-unsupervised/clustering/finetuning_results.json"), "w") as f:
     json.dump(dictionary, f, indent = 4)
          

    
    

    
    
