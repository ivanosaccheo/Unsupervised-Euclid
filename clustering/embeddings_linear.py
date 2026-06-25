import json 
import os
import numpy as np 
import polars as pl 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import recall_score, precision_score, confusion_matrix



from utility import load_utility as lu 
from ml import load_models, preprocessing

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
                                                                    "label",
                                                                    "SPECTYPE_desi"])
extra_df = validation_split[-1]


is_star = (extra_df["mumax_minus_mag_euclid"]<-2.6) & (extra_df["phz_star_prob_euclid"]>0.9)
not_star = (extra_df["mumax_minus_mag_euclid"]>-2.6) & (extra_df["phz_star_prob_euclid"]<0.1)
truth = -1*np.ones(len(extra_df), dtype = int)
truth[is_star] = 0
truth[not_star] = 1

extra_df = extra_df.with_columns(pl.Series("star_label", truth))
colors, errors, labels, temp_df = validation_split
train_colors, test_colors, train_df, test_df = train_test_split(colors, extra_df, random_state = config["SPLIT_SEED"],
                                                                test_size = 0.3)

train_star_labels = train_df["star_label"].to_numpy().flatten()
train_labels = train_df["label"].to_numpy().flatten()


test_star_labels = test_df["star_label"].to_numpy().flatten()
test_labels = test_df["label"].to_numpy().flatten()

is_labeled_train = train_labels >=0
is_labeled_test = test_labels >= 0


rows = []
for i, filename in enumerate(filenames):
    print(f'Starting {i}', flush = True)
    row = {}
    with open(os.path.join(model_directory, filename + ".json"), "r") as f:
        config = json.load(f)
    
    row["filename"] = filename
    row["loss_temperature"] = config["loss_temperature"]
    row["corruption_rate"] = config["corruption_rate"]
    model = load_models.load_model(config, model_filename=filename, model_type="SCARF",
                                    save_directory=model_directory)
    model.eval()
    train_embeddings = model.get_embeddings(train_colors).detach().cpu().numpy()
    test_embeddings = model.get_embeddings(test_colors).detach().cpu().numpy()

    clf = SGDClassifier()

    clf.fit(train_embeddings[is_labeled_train],train_labels[is_labeled_train])


    predictions_labeled = clf.predict(test_embeddings[is_labeled_test])

    recall = recall_score(test_labels[is_labeled_test],predictions_labeled,average=None,zero_division=0,)
    precision = precision_score(test_labels[is_labeled_test],predictions_labeled,average=None,zero_division=0,)

    row["recall_star_multiclass"] = recall[0]
    row["recall_galaxy_multiclass"] = recall[1]
    row["recall_qso_multiclass"] = recall[2]

    row["precision_star_multiclass"] = precision[0]
    row["precision_galaxy_multiclass"] = precision[1]
    row["precision_qso_multiclass"] = precision[2]


    predictions_all = clf.predict(test_embeddings)

    is_star_labeled_test = test_star_labels != -1

    true_star = test_star_labels[is_star_labeled_test] == 0
    pred_star = predictions_all[is_star_labeled_test] == 0

    star_recall = recall_score(
        true_star,
        pred_star,
        zero_division=0,
    )

    star_precision = precision_score(
        true_star,
        pred_star,
        zero_division=0,
    )

    tn, fp, fn, tp = confusion_matrix(true_star, pred_star).ravel()

    row["star_binary_recall"] = star_recall
    row["star_binary_precision"] = star_precision

    row["star_binary_TP"] = tp
    row["star_binary_FP"] = fp
    row["star_binary_FN"] = fn
    row["star_binary_TN"] = tn

    row["n_known_star_labels_test"] = is_star_labeled_test.sum()
    row["n_true_stars_test"] = true_star.sum()
    row["n_predicted_stars_known_truth"] = pred_star.sum()
    row["n_true_stars_selected"] = tp

    unknown_star_truth = test_star_labels == -1

    row["n_predicted_stars_unknown_truth"] = (
        (predictions_all == 0) & unknown_star_truth
    ).sum()

    rows.append(row)

results_df = pl.DataFrame(rows)
results_df.write_csv(os.path.expanduser("~/WORK/euclid-unsupervised/clustering/scarf_supervised_results.csv"))


 


