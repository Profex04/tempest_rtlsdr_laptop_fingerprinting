"""Load complex-float32 IQ recordings written by a GNU Radio Complex File Sink."""
from pathlib import Path
import numpy as np

def load_iq(path, dtype=np.complex64, max_samples=None, offset_samples=0):
    """Load IQ samples from a complex-float file.

    GNU Radio's File Sink with complex float input stores interleaved float32
    I/Q values, which NumPy reads directly as complex64.

    max_samples and offset_samples are in complex samples, not bytes.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if offset_samples < 0:
        raise ValueError("offset_samples must be >= 0")
    if max_samples is not None and max_samples < 0:
        raise ValueError("max_samples must be >= 0")
    return np.fromfile(path, dtype=dtype, count=-1 if max_samples is None else max_samples,
                       offset=offset_samples * np.dtype(dtype).itemsize)

def iter_iq_chunks(path, chunk_samples=1_000_000, dtype=np.complex64):
    """Yield (starting_sample_index, IQ chunk) without loading the whole file."""
    path = Path(path)
    if chunk_samples <= 0:
        raise ValueError("chunk_samples must be > 0")
    index = 0
    with path.open("rb") as f:
        while True:
            chunk = np.fromfile(f, dtype=dtype, count=chunk_samples)
            if chunk.size == 0:
                break
            yield index, chunk
            index += chunk.size

def recording_info(path, sample_rate):
    """Return basic file/sample information for a complex64 recording."""
    path = Path(path)
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    bytes_per_sample = np.dtype(np.complex64).itemsize
    size = path.stat().st_size
    if size % bytes_per_sample:
        raise ValueError(
            f"File size ({size}) is not divisible by {bytes_per_sample}; "
            "the file may be incomplete or not complex64."
        )
    samples = size // bytes_per_sample
    return {
        "path": str(path),
        "file_size_bytes": size,
        "samples": samples,
        "sample_rate_sps": float(sample_rate),
        "duration_seconds": samples / float(sample_rate),
        "format": "complex64",
    }
