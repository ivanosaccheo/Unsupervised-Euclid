import polars as pl 
import os
import matplotlib.pyplot as plt
import numpy as np

from ml import preprocessing
from utility import load_utility as lu, save_utility as su


save_directory_plot = su.get_save_directory(__file__, "plot_temporary")
snr_min = 50

df, features = lu.load_data(fwhm_values=(1,), extra_columns=["right_ascension_euclid", "declination_euclid"])



uband_col = [c for c in features if (f"mag_u_" in c)][0]
uband_err = uband_col.replace("mag_", "magerr_")

df  = preprocessing.filter_low_SNR(df, [uband_err], snr_min = snr_min)

bins = np.arange(16, 25, 0.25)
bands = ["g", "r", "i", "z", "y", "h"]

ncols = 3
nrows = int(np.ceil(len(bands)/ncols))
fig, ax = plt.subplots(nrows = nrows, ncols = ncols, figsize = (14,10), 
                       gridspec_kw = {"wspace": 0.05, "hspace":0.05}, sharex=True)
for i, band in enumerate(bands):
    err_band_col = [c for c in features if (f"magerr_{band}_" in c)][0]
    band_col = err_band_col.replace("magerr_", "mag_")
    row = i//ncols
    col = i % ncols
    name = band_col.split("_total_")[0]


    temp_df  = preprocessing.filter_low_SNR(df, [err_band_col], snr_min = snr_min)
    clean_df = preprocessing.drop_nans(temp_df, [uband_col, band_col])
    ax[row, col].hist(temp_df.select(band_col), bins = bins, color = "b")
    ax[row, col].hist(clean_df.select(band_col), bins = bins, color = "r", histtype = "step", label = "no NaN")
    ax[row,col].annotate(name, (0.1, 0.85), xycoords = "axes fraction")
    if col !=0:
        ax[row,col].set_yticklabels([])
for j in range(i + 1, nrows * ncols):
    row = j // ncols
    col = j % ncols
    ax[row, col].set_axis_off()
ax[0,0].legend()
fig.supylabel("N sources")
fig.supxlabel("AB mag")
fig.subplots_adjust(left=0.08, bottom=0.08)

plt.savefig(os.path.join(save_directory_plot, f"SNR_50_u_effect.png"), bbox_inches = "tight")

model.eval()
latent_embeddings = model.get_embeddings(validation_data).detach().cpu().numpy()
mapper = umap.UMAP(n_components=2,random_state=config["SPLIT_SEED"])
umap_embeddings =  mapper.fit_transform(latent_embeddings)
plot_library.plot_umap(umap_embeddings, validation_target.numpy(), 
                       filename = filename + "_umap.png",
                       directory = save_directory_plot,
                       s = 5)

