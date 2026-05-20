import numpy as np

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


