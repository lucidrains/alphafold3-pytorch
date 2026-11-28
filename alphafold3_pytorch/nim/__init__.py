"""Lazy, USE_NIM-gated access to the Nim-backed data functions.

The Nim modules (`msa_features.nim`, `a3m_parse.nim`, `species_id.nim`,
`msa_stats.nim`) are compiled on first import by nimporter_plus, so importing
this package never requires Nim to be installed or triggers a compilation.
"""

import os

import numpy as np
from beartype.typing import Any, List, Optional

from alphafold3_pytorch.tensor_typing import USE_NIM

_nim_modules: Optional[Any] = None


def _load_nim_modules() -> dict:
    global _nim_modules

    if _nim_modules is not None:
        return _nim_modules

    _nim_modules = {}

    try:
        if not USE_NIM:
            return _nim_modules

        # NOTE: compile in release mode by default (unless overridden), as the
        # debug build runs ~50x slower on these hot loops.
        os.environ.setdefault('NIMPORTER_COMPILER_ARGS', '-d:release')

        import nimporter_plus  # registers the nim import hook

        from alphafold3_pytorch.nim import a3m_parse, msa_features, msa_stats, species_id  # compiles the nim modules

        _nim_modules.update(
            a3m_parse = a3m_parse,
            msa_features = msa_features,
            msa_stats = msa_stats,
            species_id = species_id,
        )
    except Exception:
        pass

    return _nim_modules


def import_nim_msa_features() -> Optional[Any]:
    """Return the Nim MSA featurization module, or `None` if unavailable."""
    return _load_nim_modules().get('msa_features')


def import_nim_a3m_parse() -> Optional[Any]:
    """Return the Nim a3m parsing module, or `None` if unavailable."""
    return _load_nim_modules().get('a3m_parse')


def import_nim_species_id() -> Optional[Any]:
    """Return the Nim species id extraction module, or `None` if unavailable."""
    return _load_nim_modules().get('species_id')


def import_nim_msa_stats() -> Optional[Any]:
    """Return the Nim MSA profile/deletion mean module, or `None` if unavailable."""
    return _load_nim_modules().get('msa_stats')


def deletion_bytes_to_matrix(deletion_bytes, row_lengths) -> List[List[int]]:
    """Decode a flat int32 buffer and row lengths into a list of deletion rows."""
    lengths = (
        row_lengths
        if isinstance(row_lengths, np.ndarray)
        else np.frombuffer(row_lengths, dtype = np.int32)
        if isinstance(row_lengths, (bytes, bytearray, memoryview))
        else np.asarray(row_lengths, dtype = np.int32)
    )
    if len(lengths) == 0:
        return []

    deletions_flat = (
        deletion_bytes
        if isinstance(deletion_bytes, np.ndarray)
        else np.frombuffer(deletion_bytes, dtype = np.int32)
    )
    return [row.tolist() for row in np.split(deletions_flat, np.cumsum(lengths[:-1]))]
