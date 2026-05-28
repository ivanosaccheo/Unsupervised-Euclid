###Library to load Teresa >999 fits files in python

##Use: 
# cols = decode_packed_columns('table_filename.fits')
# cols_native = {
#    name: to_native_array(values)
#    for name, values in cols.items()
#    }
# df = pl.DataFrame(cols_native)

import re
from astropy.io import fits
import numpy as np 
import polars as pl 


def parse_tform(tform):
    m = re.fullmatch(r"(\d*)([A-Z])", tform.strip())
    repeat = int(m.group(1)) if m.group(1) else 1
    code = m.group(2)

    sizes = {
        "L": 1,   # bool
        "A": 1,   # string
        "E": 4,   # float32
        "D": 8,   # float64
        "I": 2,   # int16
        "J": 4,   # int32
        "K": 8,   # int64
    }

    dtypes = {
        "E": ">f4",
        "D": ">f8",
        "I": ">i2",
        "J": ">i4",
        "K": ">i8",
    }
    nbytes = repeat * sizes[code]
    return repeat, code, dtypes.get(code), nbytes


def decode_packed_columns(filename, hdu=1):

    with fits.open(filename, memmap=True) as hdu:
        hdr =hdu[1].header
        data =hdu[1].data

    xt_icol = hdr["XT_ICOL"]   # 999
    xt_ncol = hdr["XT_NCOL"]   # e.g. 1264

    names = data.dtype.names
    packed_name = names[xt_icol - 1]

    packed = data[packed_name]

    # Convert packed column to byte matrix: shape = (nrows, nbytes_per_row)
    if packed.dtype.kind == "S":
        packed_bytes = np.frombuffer(
            packed.tobytes(),
            dtype=np.uint8
        ).reshape(len(packed), packed.dtype.itemsize)
    else:
        packed_bytes = packed.view(np.uint8).reshape(len(packed), -1)

    out = {}

    # Keep normal real columns: 1 ... 998
    for col in names[:xt_icol - 1]:
        out[col] = data[col]

    offset = 0

    # Decode hidden columns: 999 ... XT_NCOL
    for i in range(xt_icol, xt_ncol + 1):
        colname = hdr[f"XT TTYPE{i}"]
        tform = hdr[f"XT TFORM{i}"]

        repeat, code, dtype, nbytes = parse_tform(tform)

        raw = packed_bytes[:, offset:offset + nbytes]

        if code == "A":
            values = np.array([
                row.tobytes().decode("utf-8", errors="replace").strip()
                for row in raw
            ])

        elif code == "L":
            values = raw == ord("T")
            if repeat == 1:
                values = values[:, 0]

        else:
            values = raw.copy().view(np.dtype(dtype))
            if repeat == 1:
                values = values[:, 0]

        out[colname] = values
        offset += nbytes

    return out


def to_native_array(x):
    x = np.asarray(x)

    if x.dtype.kind in {"U", "S", "O", "b"}:
        return x

    if x.dtype.byteorder not in ("=", "|"):
        x = x.byteswap().view(x.dtype.newbyteorder("="))

    return np.ascontiguousarray(x)



