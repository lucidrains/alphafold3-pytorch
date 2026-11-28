# Standalone zero-copy MSA profile and deletion mean computation mirroring
# `make_one_hot_np(...).mean(0)` and `np.clip(deletion_matrix, 0.0, 1.0).mean(0)`.
#
# Bit-for-bit parity with NumPy:
# * `profile_all_seq`: exact integer counts divided once in float64.
# * `deletion_mean_all_seq`: exact count of positive deletions divided once in float32.

import nimpy
import nimpy/py_types
import nimpy/raw_buffers
import py_common

proc msa_profile*(
    int_msa_bytes: PyObject;  # row-major int32 (num_sequences, num_res)
    deletion_bytes: PyObject; # row-major int32 (num_sequences, num_res)
    num_sequences: int32;
    num_res: int32;
    num_msa_one_hot: int32;
): (PPyObject, PPyObject) {.exportpy.} =
  let nSeq = int(num_sequences)
  let nRes = int(num_res)
  let oneHot = int(num_msa_one_hot)
  let total = nSeq * nRes

  let intView = borrowBuffer[int32](int_msa_bytes, PyBUF_SIMPLE, total)
  let delView = borrowBuffer[int32](deletion_bytes, PyBUF_SIMPLE, total)
  let intPtr = intView.data
  let delPtr = delView.data

  var counts = newSeq[int32](nRes * oneHot)
  var delCounts = newSeq[int32](nRes)
  let countsPtr = if counts.len > 0: cast[ptr UncheckedArray[int32]](addr counts[0]) else: nil
  let delCountsPtr = if delCounts.len > 0: cast[ptr UncheckedArray[int32]](addr delCounts[0]) else: nil

  {.push boundChecks: off, overflowChecks: off.}
  for s in 0 ..< nSeq:
    let rowOff = s * nRes
    for r in 0 ..< nRes:
      let v = int(intPtr[rowOff + r])
      if unlikely(v < 0 or v >= oneHot):
        raise newException(
          ValueError,
          "MSA residue type " & $v & " is out of range for " & $oneHot & " one-hot classes"
        )
      inc countsPtr[r * oneHot + v]
      if delPtr[rowOff + r] > 0'i32:
        inc delCountsPtr[r]
  {.pop.}

  var (profOwned, profPtr) = newPyBytes[float64](counts.len)
  var (delMeanOwned, delMeanPtr) = newPyBytes[float32](nRes)

  let denom64 = float64(nSeq)
  let denom32 = float32(nSeq)
  {.push boundChecks: off, overflowChecks: off.}
  for i in 0 ..< counts.len:
    profPtr[i] = float64(countsPtr[i]) / denom64
  for r in 0 ..< nRes:
    delMeanPtr[r] = float32(delCountsPtr[r]) / denom32
  {.pop.}

  (profOwned.release(), delMeanOwned.release())
