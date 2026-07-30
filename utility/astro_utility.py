import numpy as np
from collections import defaultdict, deque

def flux_to_mag(flux):
    return -2.5 * np.log10(flux) + 23.9

def fluxes_to_color(flux1, flux2):
    return -2.5 * np.log10(flux1/flux2)

def get_SNR(err_mag):
    return (2.5/np.log(10))/err_mag

def err_flux_to_err_mag(err_flux, flux):
    return  ((2.5/np.log(10))/flux)*err_flux

def mag_to_flux(mag):
    f = (mag -23.9)/2.5
    return 10**(-f)

def err_mag_to_err_flux(err_mag, mag):
    f = mag_to_flux(mag)
    err_flux = ((np.log(10)/2.5)*f)*err_mag
    return err_flux


def get_fluxes_from_colors(color_dictionary, 
                           anchor_band,
                           print_residuals = True,
                           anchor_band_value = 1):
    """
    color_dictionary : {'j-k' : 2, 'g-z' :  1}
    anchor_band : h
    """
    from utility import load_utility as lu
    
    clean_color_dictionary = {}
    for color_name, value in color_dictionary.items():
        if np.isfinite(value):
             clean_color_dictionary[color_name] = value

    band1, band2 = [],[]
    for color_name in clean_color_dictionary.keys():
        bands = lu.parse_color_into_bands(color_name)
        band1.append(bands[0])
        band2.append(bands[1])
    connected_bands = get_bands_connected_to_anchor(zip(band1, band2), anchor_band = anchor_band)
    connected_colors = {} 
    for color_name, value in clean_color_dictionary.items():
        b1, b2 = lu.parse_color_into_bands(color_name)
        if (b1 in connected_bands) and (b2 in connected_bands):
            connected_colors[color_name] = value

    band_to_idx = dict(zip(connected_bands, range(len(connected_bands))))
    idx_to_band = dict(zip(range(len(connected_bands)), connected_bands))

    coefficient_matrix = []
    y = []
    for color_name, value in connected_colors.items():
        row = np.zeros(len(band_to_idx))
        b1, b2 = lu.parse_color_into_bands(color_name)
        if b1 != anchor_band:
            row[band_to_idx[b1]] = 1
        if b2 != anchor_band:
            row[band_to_idx[b2]] = -1
        coefficient_matrix.append(row)
        y.append(-0.4*value)
    y = np.asarray(y)
    coefficient_matrix = np.asarray(coefficient_matrix)


    solution, residuals, rank, singular_values = np.linalg.lstsq(coefficient_matrix, y, rcond=None)
    
    if print_residuals:
        residuals = (coefficient_matrix@solution - y)**2
        print(f"Residuals: {residuals.sum()}")
    
    fluxes = {}
    fluxes[anchor_band] = 0
    for i, value in enumerate(solution):
        fluxes[idx_to_band[i]] = value 
    for key, value in fluxes.items():
        fluxes[key] = anchor_band_value * 10**value
    
    return fluxes
    
def get_bands_connected_to_anchor(zipped_bands, anchor_band):
    graph = defaultdict(list)
    for band1, band2 in zipped_bands:
        graph[band1].append(band2)
        graph[band2].append(band1)
    visited = set([anchor_band])
    queue = deque([anchor_band])
    while queue:
        current_band = queue.popleft()
        for band in graph[current_band]:
            if band not in visited:
                visited.add(band)
                queue.append(band)
    return visited 