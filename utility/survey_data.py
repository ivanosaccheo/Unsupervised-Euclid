from utility import astro_utility as au


mag_limits = {"u_ext_megacam" : 25.8,
              "g_ext_hsc" : 26.5,
              "r_ext_megacam" :  25.2,
              "i_ext_hsc" : 26.5,
              "i_ext_panstarrs" : 25,
              "z_ext_hsc" : 25.3,
              "vis" : 26.2,
              "y" : 24.3,
              "j": 24.5,
              "h" : 24.4

}


flux_limits =  {name : au.mag_to_flux(mag)
                for (name, mag) in mag_limits.items()}