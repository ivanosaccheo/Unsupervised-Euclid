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


_FILTER_WAVELENGHTS = { "u_megacam" : 3747.03,
                        "g_hsc" : 4758.71,
                        "r_megacam" : 6335.65,
                        "i_panstarrs" : 7503.03,
                        "z_hsc" : 8906.54,
                        "vis" : 6869.74,
                        "detection" : 6869.74,
                        "y" : 10688.60,
                        "j" : 13422.62,
                        "h" : 17410.63,
                      }


flux_limits =  {name : au.mag_to_flux(mag)
                for (name, mag) in mag_limits.items()}