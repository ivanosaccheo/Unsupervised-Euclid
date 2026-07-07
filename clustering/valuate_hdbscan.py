import numpy as np 
import polars as pl
from itertools import product
import os
import json
import hdbscan
from sklearn.decomposition import PCA
import umap

from utility import load_utility  as lu
from utility import utility
from ml import load_models, preprocessing


def get_binar_star_label(df):
    is_star = (df["mumax_minus_mag_euclid"]<-2.6) & (df["phz_star_prob_euclid"]>0.9)
    not_star = (df["mumax_minus_mag_euclid"]>-2.6) & (df["phz_star_prob_euclid"]<0.1)
    truth = -1*np.ones(len(df), dtype = int)
    truth[is_star] = 0
    truth[not_star] = 1
    return truth

def get_results(true_values, predictions, as_polars = True, **kwargs):
    
    keep =  true_values >=0
    true_values = true_values[keep]
    predictions = predictions[keep]

    unclustered = predictions == -1
    frac_unclustered = unclustered.sum()/len(unclustered)
    
    classes = np.unique(true_values)
    clusters = np.unique(predictions[~unclustered])
    Nclusters = len(clusters)

    cluster_labels = []
    for cluster in clusters:
        select = predictions == cluster
        values, counts = np.unique(true_values[select], return_counts=True)
        cluster_label = values[np.argmax(counts)]
        cluster_labels.append(cluster_label)
    
    cluster_labels = np.asarray(cluster_labels)
    
    completeness, precision = [], []
    for label in classes:
        true = true_values == label
        pred = np.isin(predictions, clusters[cluster_labels == label])
        completeness.append(utility.get_metric(true, pred))
        precision.append(utility.get_metric(true, pred, metric = "precision"))

    if as_polars:
        dizionario = {"Nclusters" : Nclusters,
                      "Frac_unclustered" : frac_unclustered,
                      "cluster_labels" : [cluster_labels.tolist()],
        }
        for i, label in enumerate(classes):
            dizionario[f"completeness_{label}"] = completeness[i]
            dizionario[f"precision_{label}"] = precision[i]
        dizionario.update(kwargs)
        return pl.DataFrame(dizionario)
    
    return Nclusters, frac_unclustered, cluster_labels, completeness, precision  

                  
model_directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/saved_models")
model_name = "SCARF_32_2026-07-06"
model_type = "SCARF"

with open(os.path.join(model_directory, model_name +".json"), "r") as f:
    config = json.load(f)



cluster_selection_epsilon_list= [0.0]
min_samples_list  = [15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 130, 140]
min_cluster_size_list= [100, 150, 200, 250, 300, 350, 400]

df, features = lu.load_flux_data(extra_columns = ["object_id_euclid", "SPECTYPE_desi", "phz_star_prob_euclid"])
train_split,  validation_split = preprocessing.data_pipeline(df, features, 
                                                             config, 
                                                             extra = ["object_id_euclid",
                                                                     "phz_star_prob_euclid",
                                                                     "mumax_minus_mag_euclid",
                                                                     "label",
                                                                     "SPECTYPE_desi"])

model = load_models.load_model(config=config, model_filename = model_name + "_best", model_type=model_type)

embedded = model.get_embeddings(validation_split[0]).detach().cpu().numpy()

true_values = get_binar_star_label(validation_split[-1])

#pca = PCA()
#embedded_pca = pca.fit_transform(embedded)
#embedded_pca = embedded_pca[:,:10]

mapper = umap.UMAP(n_components = 10)
embedded_umap = mapper.fit_transform(embedded)


grid = product(min_samples_list, min_cluster_size_list, cluster_selection_epsilon_list)


results =[]

for min_samples, min_cluster_size, cluster_selection_epsilon in grid:
    print(min_samples, min_cluster_size, cluster_selection_epsilon, flush =True)
    clusterer = hdbscan.HDBSCAN(min_cluster_size = min_cluster_size, 
                                min_samples = min_samples, 
                                cluster_selection_epsilon = cluster_selection_epsilon)
    clusterer.fit(embedded_umap)
    predictions = clusterer.labels_
    
    result = get_results(true_values, predictions, 
                          **{"min_cluster_size" : min_cluster_size, 
                            "min_samples" : min_samples, 
                            "cluster_selection_epsilon" : float(cluster_selection_epsilon)}
                          )

    results.append(result)

save_df = pl.concat(results, how = "diagonal_relaxed")
save_df.write_parquet(f"Hdbscan_results_{model_name}_UMAP.parquet")