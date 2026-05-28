import numpy as np 
import polars as pl 

from utility import load_utility as lu 





data, features = lu.load_data()

file_path = "/scratch/extra/ELSA/ivano.saccheo2/DR1/EDFN_teresa_morphology_parquet"
morph = pl.scan_parquet(file_path)
morph = morph.select("object_id").collect()
print(morph.height)
print(data.height)

x = data.join(morph, left_on = "object_id_euclid", right_on="object_id", how = "inner")
print(x.height)