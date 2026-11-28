"""MSA loading functions used in AlphaFold2."""

# From: https://github.com/google-deepmind/alphafold/blob/f251de6613cb478207c732bf9627b1e853c99c2f/alphafold/data/parsers.py#L157

import dataclasses
import random
import re
import string
import binascii

import hashlib
import numpy as np
from cachetools import cached, LRUCache

from beartype.typing import Literal, Optional, Sequence, Tuple

from alphafold3_pytorch.nim import deletion_bytes_to_matrix, import_nim_a3m_parse
from alphafold3_pytorch.tensor_typing import typecheck
from alphafold3_pytorch.utils.utils import exists, not_exists

DeletionMatrix = Sequence[Sequence[int]]

# Constants

MSA_TYPE = Literal["protein", "dna", "rna", "ligand"]

# Utilities for extracting identifiers from MSA sequence descriptions.


# Sequences coming from UniProtKB database come in the
# `db|UniqueIdentifier|EntryName` format, e.g. `tr|A0A146SKV9|A0A146SKV9_FUNHE`
# or `sp|P0C2L1|A3X1_LOXLA` (for TREMBL/Swiss-Prot respectively).
_UNIPROT_PATTERN = re.compile(
    r"""
    ^
    # UniProtKB/TrEMBL or UniProtKB/Swiss-Prot
    (?:tr|sp)
    \|
    # A primary accession number of the UniProtKB entry.
    (?P<AccessionIdentifier>[A-Za-z0-9]{6,10})
    # Occasionally there is a _0 or _1 isoform suffix, which we ignore.
    (?:_\d)?
    \|
    # TREMBL repeats the accession ID here. Swiss-Prot has a mnemonic
    # protein ID code.
    (?:[A-Za-z0-9]+)
    _
    # A mnemonic species identification code.
    (?P<SpeciesIdentifier>([A-Za-z0-9]){1,5})
    # Small BFD uses a final value after an underscore, which we ignore.
    (?:_\d+)?
    $
    """,
    re.VERBOSE,
)


@dataclasses.dataclass(frozen=True)
class Identifiers:
    species_id: str = ""


@typecheck
def get_msa_type(msa_chem_type: int) -> MSA_TYPE:
    """Get the molecule type of a residue."""
    if msa_chem_type == 0:
        return "protein"
    elif msa_chem_type == 1:
        return "rna"
    elif msa_chem_type == 2:
        return "dna"
    elif msa_chem_type == 3:
        return "ligand"
    else:
        raise ValueError(f"Invalid MSA chemical type: {msa_chem_type}")


@typecheck
def _parse_species_identifier(description: str) -> Identifiers:
    """Gets species from an MSA sequence identifier.

    The sequence identifier in this instance has a tab-separated format,
    except for the query identifier which is not linked to a species.

    :param description: a sequence identifier.
    :return: An `Identifiers` instance with species_id. These
        can be empty in the case where no identifier was found.
    """
    split_description = description.split("\t")
    if len(split_description) > 1:
        return Identifiers(species_id=split_description[-1].strip())
    return Identifiers()


@typecheck
def _parse_sequence_identifier(msa_sequence_identifier: str) -> Identifiers:
    """Gets species from an MSA sequence identifier.

    The sequence identifier has the format specified by
    _UNIPROT_TREMBL_ENTRY_NAME_PATTERN or _UNIPROT_SWISSPROT_ENTRY_NAME_PATTERN.
    An example of a sequence identifier: `tr|A0A146SKV9|A0A146SKV9_FUNHE`

    :param msa_sequence_identifier: a sequence identifier.
    :return: An `Identifiers` instance with species_id. These
        can be empty in the case where no identifier was found.
    """
    matches = re.search(_UNIPROT_PATTERN, msa_sequence_identifier.strip())
    if matches:
        return Identifiers(species_id=matches.group("SpeciesIdentifier"))
    return Identifiers()


@typecheck
def _extract_sequence_identifier(description: str) -> Optional[str]:
    """Extracts sequence identifier from description.

    :param description: a sequence description.
    :return: The sequence identifier.
    """
    split_description = description.split()
    if split_description:
        return split_description[0].partition("/")[0]
    else:
        return None

def _get_identifiers_make_key(description, tab_separated_alignment_headers):
    md5_digest = hashlib.md5(description.encode()).hexdigest()
    return f'{md5_digest}:{tab_separated_alignment_headers}'

@cached(cache = LRUCache(maxsize = 512), key = _get_identifiers_make_key)
@typecheck
def get_identifiers(
    description: str, tab_separated_alignment_headers: bool = False
) -> Identifiers:
    """Computes extra MSA features from the description.

    :param description: The description of the sequence.
    :param tab_separated_alignment_headers: Whether the alignment headers are tab-separated.
    :return: An `Identifiers` instance with species_id. These can be empty in the case
        where no identifier was found.
    """
    if tab_separated_alignment_headers:
        return _parse_species_identifier(description)
    else:
        sequence_identifier = _extract_sequence_identifier(description)
        if not_exists(sequence_identifier):
            return Identifiers()
        else:
            return _parse_sequence_identifier(sequence_identifier)


@dataclasses.dataclass(frozen=True)
class Msa:
    """Class representing a parsed MSA file."""

    sequences: Sequence[str]
    deletion_matrix: Optional[DeletionMatrix]
    descriptions: Sequence[str]
    msa_type: MSA_TYPE
    _deletion_flat: Optional[Tuple[np.ndarray, np.ndarray]] = dataclasses.field(
        default=None, repr=False, compare=False
    )

    def __getattribute__(self, name: str):
        if name == "deletion_matrix":
            val = object.__getattribute__(self, "deletion_matrix")
            if val is None:
                flat, lens = object.__getattribute__(self, "_deletion_flat")
                val = deletion_bytes_to_matrix(flat, lens)
                object.__setattr__(self, "deletion_matrix", val)
            return val
        return object.__getattribute__(self, name)

    def __post_init__(self):
        """Checks that all fields have the same length."""
        del_flat = object.__getattribute__(self, "_deletion_flat")
        del_len = len(del_flat[1]) if del_flat is not None else len(self.deletion_matrix)
        if not (len(self.sequences) == del_len == len(self.descriptions)):
            raise ValueError(
                "All fields for an MSA must have the same length. "
                f"Got {len(self.sequences)} sequences, "
                f"{del_len} rows in the deletion matrix, and "
                f"{len(self.descriptions)} descriptions."
            )

    def __len__(self):
        """Returns the number of sequences in the MSA."""
        return len(self.sequences)

    def _slice_deletion_flat(self, start: int, end: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        del_flat = object.__getattribute__(self, "_deletion_flat")
        if del_flat is None:
            return None
        flat, lens = del_flat
        sub_lens = np.ascontiguousarray(lens[start:end], dtype=np.int32)
        off_start = int(lens[:start].sum()) if start > 0 else 0
        off_end = off_start + int(sub_lens.sum())
        return np.ascontiguousarray(flat[off_start:off_end], dtype=np.int32), sub_lens

    def __add__(self, other):
        """Concatenates two MSAs."""
        a_flat = object.__getattribute__(self, "_deletion_flat")
        b_flat = object.__getattribute__(other, "_deletion_flat")
        if a_flat is not None and b_flat is not None:
            return Msa(
                sequences=self.sequences + other.sequences,
                deletion_matrix=None,
                descriptions=self.descriptions + other.descriptions,
                msa_type=self.msa_type,
                _deletion_flat=(
                    np.concatenate((a_flat[0], b_flat[0])),
                    np.concatenate((a_flat[1], b_flat[1])),
                ),
            )
        return Msa(
            sequences=self.sequences + other.sequences,
            deletion_matrix=self.deletion_matrix + other.deletion_matrix,
            descriptions=self.descriptions + other.descriptions,
            msa_type=self.msa_type,
        )

    def truncate(self, max_seqs: int):
        """Truncates the MSA to the first `max_seqs` sequences."""
        max_seqs = min(len(self.sequences), max_seqs)
        sub_flat = self._slice_deletion_flat(0, max_seqs)
        return Msa(
            sequences=self.sequences[:max_seqs],
            deletion_matrix=None if sub_flat is not None else self.deletion_matrix[:max_seqs],
            descriptions=self.descriptions[:max_seqs],
            msa_type=self.msa_type,
            _deletion_flat=sub_flat,
        )

    def random_truncate(self, max_seqs: int):
        """Truncates the MSA to a random range of `max_seqs` sequences."""
        max_seqs = min(len(self.sequences), max_seqs)
        start = random.randint(0, len(self.sequences) - max_seqs)  # nosec
        end = start + max_seqs
        sub_flat = self._slice_deletion_flat(start, end)
        return Msa(
            sequences=self.sequences[start:end],
            deletion_matrix=None if sub_flat is not None else self.deletion_matrix[start:end],
            descriptions=self.descriptions[start:end],
            msa_type=self.msa_type,
            _deletion_flat=sub_flat,
        )


@typecheck
def parse_fasta(fasta_string: str) -> Tuple[Sequence[str], Sequence[str]]:
    """Parses FASTA string and returns list of strings with amino-acid sequences.

    Arguments:
      fasta_string: The string contents of a FASTA file.

    Returns:
      A tuple of two lists:
      * A list of sequences.
      * A list of sequence descriptions taken from the comment lines. In the
        same order as the sequences.
    """
    sequences = []
    descriptions = []
    index = -1
    for line in fasta_string.splitlines():
        line = line.strip()
        if line.startswith(">"):
            index += 1
            descriptions.append(line[1:])  # Remove the '>' at the beginning.
            sequences.append("")
            continue
        elif not line:
            continue  # Skip blank lines.
        sequences[index] += line

    return sequences, descriptions


@typecheck
def parse_a3m(a3m_string: str, msa_type: MSA_TYPE) -> Msa:
    """Parses sequences and deletion matrix from a3m format alignment.

    Args:
      a3m_string: The string contents of a a3m file. The first sequence in the
        file should be the query sequence.
      msa_type: The type of the sequences in the MSA. This can be 'protein',
        'dna', or 'rna'.

    Returns:
      A tuple of:
        * A list of sequences that have been aligned to the query. These
          might contain duplicates.
        * The deletion matrix for the alignment as a list of lists. The element
          at `deletion_matrix[i][j]` is the number of residues deleted from
          the aligned sequence i at residue position j.
        * A list of descriptions, one per sequence, from the a3m file.
        * The type of the sequences in the MSA.
    """

    nim_a3m_parse = import_nim_a3m_parse()

    if exists(nim_a3m_parse):
        nim_sequences, nim_deletion_bytes, nim_row_lengths, nim_descriptions = (
            nim_a3m_parse.parse_a3m(a3m_string)
        )
        del_flat = np.frombuffer(nim_deletion_bytes, dtype=np.int32)
        del_lens = np.frombuffer(nim_row_lengths, dtype=np.int32)
        return Msa(
            sequences=nim_sequences,
            deletion_matrix=None,
            descriptions=nim_descriptions,
            msa_type=msa_type,
            _deletion_flat=(del_flat, del_lens),
        )

    sequences, descriptions = parse_fasta(a3m_string)
    deletion_matrix = []
    for msa_sequence in sequences:
        deletion_vec = []
        deletion_count = 0
        for j in msa_sequence:
            if j.islower():
                deletion_count += 1
            else:
                deletion_vec.append(deletion_count)
                deletion_count = 0
        deletion_matrix.append(deletion_vec)

    # Make the MSA matrix out of aligned (deletion-free) sequences.
    deletion_table = str.maketrans("", "", string.ascii_lowercase)
    aligned_sequences = [s.translate(deletion_table) for s in sequences]
    return Msa(
        sequences=aligned_sequences,
        deletion_matrix=deletion_matrix,
        descriptions=descriptions,
        msa_type=msa_type,
    )

@typecheck
def is_gzip_file(f: str) -> bool:
    """Checks whether an input file (i.e an a3m MSA file) is gzipped

    Method copied from Phispy see https://github.com/linsalrob/PhiSpy/blob/master/PhiSpyModules/helper_functions.py

    This is an elegant solution to test whether a file is gzipped by reading the first two characters.

    Args:
        f (str): The file to test.

    Returns:
        bool: True if the file is gzip compressed, otherwise False.
    """
    with open(f, "rb") as i:
        return binascii.hexlify(i.read(2)) == b"1f8b"