import os 
import pandas as pd
import numpy as np 
import polars as pl 
from astropy.table import Table
from astropy.io import fits

from table_routines import load_teresa_tables as ltt

main_directory = "/scratch/extra/ELSA/ivano.saccheo2/DR1/EDFN_teresa_morphology"
save_directory = os.path.join("/scratch/extra/ELSA/ivano.saccheo2/DR1", "EDFN_teresa_morphology_parquet")
os.makedirs(save_directory, exist_ok=True)

names = os.listdir(main_directory)
names = [name for name in names if name.endswith(".fits")]

#Old version with <999 rows
#for name in names:
#    table = Table.read(os.path.join(main_directory, name))
#    patch_id_list = [list(map(int, arr)) for arr in table["patch_id_list"]]
#    table.remove_column("patch_id_list")
#    for col in table.colnames:
#        if table[col].dtype.kind == "S":  # byte strings
#            table[col] = [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, np.bytes_)) else x
#                          for x in table[col]]
#
#    df = pl.from_pandas(table.to_pandas())
#    #df = df.with_columns([pl.col(pl.Binary).cast(pl.Utf8)])
#    df = df.with_columns(pl.Series("patch_id_list", patch_id_list))
#    new_name = name.replace(".fits", ".parquet")
#    df.write_parquet(os.path.join(save_directory, new_name))
    
for filename in names:
    path = os.path.join(main_directory, filename)
    try:
        with fits.open(path) as hdul:
            nrows = hdul[1].header.get("NAXIS2", 0)
            ncols = hdul[1].header.get("TFIELDS", 0)
        if nrows == 0:
            print(f"Skipping empty table: {filename}", flush=True)
            continue
        if ncols <999:
            table = Table.read(path, hdu = 1)
            cols_native = {
                name: ltt.to_native_array(table[name])
                for name in table.colnames}
        else:
            cols = ltt.decode_packed_columns(os.path.join(main_directory, filename), hdu =1)
            cols_native = {name: ltt.to_native_array(values)
                       for name, values in cols.items()}
        
        df = pl.DataFrame(cols_native)
        new_name = filename.replace(".fits", ".parquet")
        df.write_parquet(os.path.join(save_directory, new_name))
    except Exception as e:
        print(f"Error processing {filename}: {e}", flush = True)
        continue
    
