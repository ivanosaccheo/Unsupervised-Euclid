import numpy as np 
import os
import polars as pl 
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from ml import preprocessing
from utility import utility 
from utility import save_utility as su
from utility import load_utility as lu



def read_file(filename):
    df = pl.read_parquet(filename)
    labels = df["label"].to_numpy()
    data = df.drop("label").to_numpy()
    return data, labels


directory = os.path.expanduser("~/WORK/euclid-unsupervised/models/embedded_spaces/SCARF_2026-05-28")
files = os.listdir(directory)
files = sorted(files, key=lambda f: int(f.replace(".parquet", "")))


df, features = lu.load_flux_data(fwhm_fluxes = False,
                                 detection_mag=True,
                                 apply_ebv_correction=True,
                                 extra_columns=("object_id_euclid", "SPECTYPE_desi")
                                 )
df = preprocessing.filter_low_SNR(df, ["magerr_detection"], 50)
df = df.with_columns(lu._get_label_column_expr("multilabel"))
train_df, validation_df = preprocessing.split_train_test(df, 
                                                         force_label=False,
                                                         split_seed = 26052013)
labels = validation_df["label"].to_numpy()
gal = ((validation_df["mumax_minus_mag_euclid"]>-2.6) & (validation_df["mag_detection"]<22.5)).to_numpy()
star = ((validation_df["mumax_minus_mag_euclid"]<=-2.6) & (validation_df["mag_detection"]<22.5)).to_numpy()
qso = labels == 2

data0, new_labels = read_file(os.path.join(directory, files[0]))
print(f"stai facendo le cose per bene: {np.all(labels == new_labels)}")

def make_animation(xdim, ydim, save_path):
    fig, ax = plt.subplots()

    data0, _ = read_file(os.path.join(directory, files[0]))

    scat = ax.scatter(data0[:, xdim], data0[:, ydim], s=0.001, c="k")
    scat_gal = ax.scatter(data0[gal, xdim], data0[gal, ydim], c="r", s=0.01)
    scat_star = ax.scatter(data0[star, xdim], data0[star, ydim], c="goldenrod", s=0.08)
    scat_qso = ax.scatter(data0[qso, xdim], data0[qso, ydim], c="b", s=0.08)

    title = ax.set_title(f"Epoch = {files[0].replace('.parquet', '')} | dim {xdim} vs {ydim}")
    ax.set_xlabel(f"dim {xdim}")
    ax.set_ylabel(f"dim {ydim}")

    def update(i):
        file = files[i]
        name = file.replace(".parquet", "")
        data,_  = read_file(os.path.join(directory, file))

        scat.set_offsets(data[:, [xdim, ydim]])
        scat_gal.set_offsets(data[gal][:, [xdim, ydim]])
        scat_star.set_offsets(data[star][:, [xdim, ydim]])
        scat_qso.set_offsets(data[qso][:, [xdim, ydim]])

        title.set_text(f"Epoch = {name} | dim {xdim} vs {ydim}")

        return scat, scat_gal, scat_star, scat_qso, title

    anim = FuncAnimation(
        fig,
        update,
        frames=len(files),
        interval=300,
        blit=True
    )

    anim.save(save_path, writer="pillow", fps=5)
    plt.close(fig)


pairs = [(i, i + 1) for i in range(0, 30, 2)]
save_directory = su.get_save_directory(__file__, "embedded_gif")


for xdim, ydim in pairs:
    save_path = os.path.join(save_directory, f"{xdim}{ydim}.gif")
    make_animation(xdim, ydim, save_path)