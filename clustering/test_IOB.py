import os
import numpy as np
import json
import torch
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from utility import load_utility as lu
from utility import save_utility as su
from ml import preprocessing, load_models


def MSE_torch(x, xhat_all):
    mse_list = [((x-xhat)**2).sum() for xhat in xhat_all]
    mse_list = [mse/x.shape[0] for mse in mse_list]
    return torch.stack(mse_list, dim =0)

def MSE_numpy(x, xhat):
    mse = ((x-xhat)**2).sum()
    mse = mse/x.shape[0]
    return mse
    

model_directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/saved_models")
model_name = 'IOB_2026-06-30'

with open(os.path.join(model_directory, model_name + ".json"), "r") as f:
        config = json.load(f)


df, features = lu.load_flux_data(extra_columns = ["object_id_euclid", "SPECTYPE_desi", "phz_star_prob_euclid"])
train_split,  validation_split = preprocessing.data_pipeline(df, features, 
                                                             config, 
                                                             extra = ["object_id_euclid",
                                                                     "phz_star_prob_euclid",
                                                                     "mumax_minus_mag_euclid",
                                                                     "label",
                                                                     "SPECTYPE_desi"])

model = load_models.load_model(config = config, model_filename = model_name+"_best")
with torch.no_grad():
    model.eval()
    reconstructions = model.forward_all(validation_split[0])


mse_list = MSE_torch(validation_split[0], reconstructions).detach().cpu().numpy()

colors = validation_split[0].detach().cpu().numpy()
pca_mse = []
for ncomponents in range(1, 33):
    pca = PCA(n_components=ncomponents)
    pca.fit(train_split[0].detach().cpu().numpy())
    embedded = pca.transform(colors)
    reco = pca.inverse_transform(embedded)
    pca_mse.append(MSE_numpy(colors, reco))


fig, ax = plt.subplots()
ax.plot(mse_list, c="b", label ="IOB")
ax.plot(np.arange(1, 33,1), pca_mse, c="r", label = "PCA")
ax.set_xlabel("N components")
ax.set_ylabel("MSE")
ax.legend()
plt.savefig(os.path.expanduser("~/WORK/euclid-unsupervised/clustering/IOB_test.png"))


    


                                                                    