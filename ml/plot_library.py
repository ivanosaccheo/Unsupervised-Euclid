import os
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
from utility import survey_data 
from utility import load_utility as lu

def plot_latent_space(
    mu,
    labels,
    dims=(0, 1, 2, 3, 4),
    unlabeled_value=-1,
    colors=("goldenrod", "crimson", "blue"),
    names=("Star", "Galaxy", "QSO"),
    gridsize=100,
    mincnt=1,
    scatter_size=2,
    scatter_alpha=0.25,
    contour_levels=4,
):
    mu = np.asarray(mu)
    labels = np.asarray(labels)

    z = mu[:, dims]
    n_dim = len(dims)

    # compact grid: (n_dim-1) x (n_dim-1)
    fig, axes = plt.subplots(n_dim-1, n_dim-1, figsize=(10, 10))

    classes = [c for c in np.unique(labels) if c != unlabeled_value]
    unlabeled_mask = labels == unlabeled_value

    for i in range(1, n_dim):
        for j in range(i):

            row = i - 1
            col = j

            ax = axes[row, col]

            # background (hexbin)
            bg_mask = unlabeled_mask if np.any(unlabeled_mask) else np.ones(len(z), dtype=bool)

            ax.hexbin(
                z[bg_mask, j],
                z[bg_mask, i],
                gridsize=gridsize,
                mincnt=mincnt,
                norm=LogNorm(),
                cmap="Greys",
                rasterized=True,
            )

            # labeled overlay
            for c, color, name in zip(classes, colors, names):
                mask = labels == c

                ax.scatter(
                    z[mask, j],
                    z[mask, i],
                    s=scatter_size,
                    alpha=scatter_alpha,
                    color=color,
                    rasterized=True,
                )

                if np.sum(mask) > 50:
                    sns.kdeplot(
                        x=z[mask, j],
                        y=z[mask, i],
                        ax=ax,
                        levels=contour_levels,
                        color=color,
                        linewidths=1.2,
                    )

            # labels only on edges
            if row == n_dim - 2:
                ax.set_xlabel(f"$z_{dims[j]}$")
            else:
                ax.set_xticklabels([])

            if col == 0:
                ax.set_ylabel(f"$z_{dims[i]}$")
            else:
                ax.set_yticklabels([])

    # hide unused upper-right panels
    for i in range(n_dim-1):
        for j in range(n_dim-1):
            if j > i:
                axes[i, j].axis("off")

    # legend
    handles = [
        plt.Line2D([], [], color=color, label=name)
        for color, name in zip(colors, names)
    ]
    fig.legend(handles=handles, loc="upper right")

    fig.subplots_adjust(
        left=0.07, right=0.97,
        bottom=0.07, top=0.97,
        wspace=0.05, hspace=0.05
    )

    return fig

def plot_training(train_loss, val_loss, filename, directory=None, **kwargs):
    if directory is not None:
        filename = os.path.join(directory, filename)

    fig, ax = plt.subplots()
    ax.plot(train_loss, label = "train")
    ax.plot(val_loss, label = "validation", **kwargs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    plt.savefig(filename, bbox_inches="tight")
    plt.close(fig)


def plot_umap(embeddings, labels, filename, directory = None, **kwargs):
    if directory is not None:
        filename = os.path.join(directory, filename)
    colors =["gold", "crimson", "blue"]
    labels_names = ["Star", "Galaxy", "QSO"]
    fig, ax = plt.subplots()
    ax.set_xlabel("Dim_1")
    ax.set_ylabel("Dim_1")
    ax.scatter(embeddings[:,0], embeddings[:,1], s=1, c="k")
    for label_idx in (0,1,2):
        mask = labels == label_idx
        ax.scatter(embeddings[mask,0], embeddings[mask,1], 
                   c = colors[label_idx], label = labels_names[label_idx], 
                   **kwargs)
    ax.legend()
    plt.savefig(filename, bbox_inches="tight")
    plt.close(fig)
    

def _get_edges(values):

    values = np.asarray(values, dtype=float)

    if len(values) == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5])

    mids = 0.5 * (values[1:] + values[:-1])
    first = values[0] - (mids[0] - values[0])
    last = values[-1] + (values[-1] - mids[-1])

    return np.concatenate([[first], mids, [last]])


def plot_metric_grid(
    x,
    y,
    z,
    ax=None,
    xlabel="",
    ylabel="",
    plot_cbar = True,
    cbar_label="metric",
    cmap="viridis",
    annotate=False,
    fmt=".3f",
    **kwargs,
):

    x = np.asarray(x)
    y = np.asarray(y)
    z = np.asarray(z)

    if not (len(x) == len(y) == len(z)):
        raise ValueError("x, y and z must have the same length.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    else:
        fig = ax.figure

    x_unique = np.sort(np.unique(x))
    y_unique = np.sort(np.unique(y))

    grid = np.full((len(y_unique), len(x_unique)), np.nan)

    for xx, yy, zz in zip(x, y, z):
        i = np.where(y_unique == yy)[0][0]
        j = np.where(x_unique == xx)[0][0]
        grid[i, j] = zz

    x_edges = _get_edges(x_unique)
    y_edges = _get_edges(y_unique)

    mesh = ax.pcolormesh(
        x_edges,
        y_edges,
        grid,
        cmap=cmap,
        shading="auto",
        **kwargs,
    )
    if plot_cbar:
        cbar = fig.colorbar(mesh, ax=ax)
        cbar.set_label(cbar_label)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    if annotate:
        for i, yy in enumerate(y_unique):
            for j, xx in enumerate(x_unique):
                if not np.isnan(grid[i, j]):
                    ax.text(
                        xx,
                        yy,
                        format(grid[i, j], fmt),
                        ha="center",
                        va="center",
                        color="white",
                    )

    return fig, ax, grid

def get_source(df, index,  key):
    if key == "index":
        return df[index]
    else:
        return df.filter(df[key] == index)
    


def plot_sed(idx, df, 
             flux_type = "1fwhm", 
             key = "object_id_euclid", 
             ax = None, 
             set_ylims = True,
             set_xlims = True,
             units = "cgs",
             **kwargs,):
    allowed_flux_types = ("templatefit", "1fwhm", "2fwhm", "3fwhm", "4fwhm")
    if flux_type not in allowed_flux_types:
        raise KeyError(f"flux_type must be one of {allowed_flux_types}")


    if "c" not in kwargs:
       kwargs["c"] = "k"
    if "ls" not in kwargs:
       kwargs["ls"] = "none"
    if "marker" not in kwargs:
       kwargs["marker"] = "o"
    
    
    source = get_source(df, idx, key) 

    if flux_type =="templatefit":
        flux_columns = lu.get_templatefit_flux_columns(source.schema)
    else:
        aper = int(flux_type.split("fwhm")[0])
        flux_columns = lu.get_fwhm_flux_columns(source.schema, fwhm_values = (aper,))
    flux_error_columns = lu.get_fluxerror_columns(source.schema, flux_columns)
    
    filternames = [i.replace("flux_","") for i in flux_columns]
    if flux_type =="templatefit":
        filternames = [i.split("_total")[0].replace("ext_","") for i in filternames]
    else:
        filternames = [i.split(f"_{aper}fwhm")[0].replace("ext_","") for i in filternames]
    wavlens = np.asarray([survey_data._FILTER_WAVELENGHTS[filtername] for filtername in filternames])
    fluxes = source[flux_columns].to_numpy().squeeze()
    errors = source[flux_error_columns].to_numpy().squeeze()


    upperlimits = errors >= fluxes
    detections = ~upperlimits

    const =  1e-29 * 2.998e18 / wavlens if units == "cgs" else 1
    fluxes = const * fluxes
    errors = const * errors
    if ax is None:
        fig, ax = plt.subplots()
    
    ax.errorbar(wavlens[detections],fluxes[detections],yerr=errors[detections],
                **kwargs)

    ax.errorbar(wavlens[upperlimits],errors[upperlimits], yerr=0.3 * errors[upperlimits], 
                uplims=True, **kwargs)

    ax.set_xscale("log")
    ax.set_yscale("log")

    if set_ylims:
        ymax = np.nanmax(fluxes[detections] + errors[detections])
        ymin =  np.nanmin(fluxes[detections] - errors[detections])
        ax.set_ylim(ymin/3, ymax*3)
    if set_xlims:
        xmax = np.nanmax(wavlens)
        xmin =  np.nanmin(wavlens)
        ax.set_xlim(xmin/3, xmax*3)

    
    return ax



