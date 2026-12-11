# ---------------------------------------------------------------------------
# Custom picklers matching the C++ DDict serialization format (Dragon 0.15)
#
# Wire format for built-in types:
#   SerializableString       : size_t length || raw bytes  (native endian)
#   SerializableDoubleVector : size_t n || n * sizeof(double) raw bytes
#   Serializable2DDoubleMatrix: size_t nrows || nrows * (size_t ncols || ncols*double)
# ---------------------------------------------------------------------------

import struct
import numpy as np
import ctypes
import sys

_SIZE_T = struct.Struct("=Q")  # native-endian unsigned 8-byte (matches size_t)

class StringKeyPickler:
    """Pickler matching dragon::SerializableString serialization format."""

    def dumps(self, key) -> bytes:
        body = str(key).encode("utf-8")
        return _SIZE_T.pack(len(body)) + body

    def loads(self, blob) -> str:
        n = _SIZE_T.unpack_from(blob, 0)[0]
        return bytes(blob[_SIZE_T.size : _SIZE_T.size + n]).decode("utf-8")

class NumPy2DPickler:

    def __init__(self, data_type: np.dtype):
        self._data_type = data_type

    def dump(self, nparr, file) -> None:
        size_t_size = ctypes.sizeof(ctypes.c_size_t)
        nrow, ncol = nparr.shape
        bytes_nrow = nrow.to_bytes(size_t_size, byteorder=sys.byteorder)
        file.write(bytes_nrow)
        for i in range(nrow):
            bytes_ncol = ncol.to_bytes(size_t_size, byteorder=sys.byteorder)
            file.write(bytes_ncol)
            file.write(nparr[i].tobytes())

    def load(self, file):
        size_t_size = ctypes.sizeof(ctypes.c_size_t)
        nrow = int.from_bytes(file.read(size_t_size), sys.byteorder)
        item_size = np.dtype(self._data_type).itemsize
        rows = []
        for _ in range(nrow):
            ncol = int.from_bytes(file.read(size_t_size), sys.byteorder)
            data = file.read(ncol*item_size)
            arr = np.frombuffer(data, dtype=self._data_type).copy()
            rows.append(arr)
        # Reconstruct 2D
        if rows:
            ret_arr = np.vstack(rows).reshape((nrow, ncol))
        else:
            ret_arr = np.empty((0,0), dtype=self._data_type)
        return ret_arr


class NumPy1DPickler:

    def __init__(self, data_type: np.dtype):
        self._data_type = data_type

    def dump(self, nparr, file) -> None:
        # Dragon 0.15 built-in vector: single size_t + raw data
        size_t_size = ctypes.sizeof(ctypes.c_size_t)
        ncol = nparr.shape[0]
        bytes_ncol = ncol.to_bytes(size_t_size, byteorder=sys.byteorder)
        file.write(bytes_ncol)
        file.write(nparr.tobytes())

    def load(self, file):
        size_t_size = ctypes.sizeof(ctypes.c_size_t)
        ncol = int.from_bytes(file.read(size_t_size), sys.byteorder)
        item_size = np.dtype(self._data_type).itemsize
        data = file.read(ncol*item_size)
        ret_arr = np.frombuffer(data, dtype=self._data_type).copy()
        return ret_arr
