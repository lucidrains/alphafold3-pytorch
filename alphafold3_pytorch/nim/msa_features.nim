# Fused, zero-copy MSA chain featurization mirroring
# `alphafold3_pytorch.data.data_pipeline.make_msa_features`.
#
# Reads Python `list[str]` directly via `PyUnicode_AsUTF8AndSize` and writes
# straight into caller-owned writable NumPy buffers in a single cache-hot pass:
# `msa_all_seq` (int64), `has_deletion_all_seq` (float32),
# `deletion_value_all_seq` (float32), and optionally `profile_all_seq` (float64)
# and `deletion_mean_all_seq` (float32).

import std/math
import nimpy
import nimpy/py_types
import nimpy/raw_buffers
import py_common

const
  TwoOverPiF32 = float32(2.0 / PI)

proc deletionValueFallback(d: int32): float32 {.inline.} =
  float32(arctan(float32(d) / 3.0'f32)) * TwoOverPiF32

proc decodeRunesInto(s: ByteSlice; dst: var seq[int32]) =
  dst.setLen(0)
  var i = 0
  while i < s.len:
    let (code, width) = decodeUtf8(s.data, i)
    dst.add(int32(code))
    i += width

proc featurize_msa_chain*(
    sequences_obj: PyObject;
    unique_indices_obj: PyObject;   # int32[num_unique]
    del_flat_obj: PyObject;         # int32[sum(del_row_lengths)]
    del_row_lengths_obj: PyObject;  # int32[num_total_seqs]
    chemtypes_obj: PyObject;        # int32[num_res]
    residue_indices_obj: PyObject;  # int32[num_res]
    lut_obj: PyObject;              # int32[num_chemtypes * 256], unknown pre-filled with restype_num
    restype_nums_obj: PyObject;     # int32[num_chemtypes]
    del_val_lut_obj: PyObject;      # float32[del_lut_len]
    ligand_chemtype_index: int32;
    gap_id: int32;
    max_alignments: int32;
    num_msa_one_hot: int32;
    compute_stats: bool;
    out_msa_obj: PyObject;          # writable int64[max_alignments * num_res]
    out_has_del_obj: PyObject;      # writable float32[max_alignments * num_res]
    out_del_val_obj: PyObject;      # writable float32[max_alignments * num_res]
    out_profile_obj: PyObject;      # writable float64[num_res * num_msa_one_hot] (when compute_stats)
    out_del_mean_obj: PyObject;     # writable float32[num_res] (when compute_stats)
) {.exportpy.} =
  let (seqList, numTotalSeqs) = requirePyList(sequences_obj)
  let uniqView = borrowBuffer[int32](unique_indices_obj, PyBUF_SIMPLE)
  let numUnique = uniqView.len
  let delLensView = borrowBuffer[int32](del_row_lengths_obj, PyBUF_SIMPLE, numTotalSeqs)
  let chemView = borrowBuffer[int32](chemtypes_obj, PyBUF_SIMPLE)
  let numRes = chemView.len
  let resIdxView = borrowBuffer[int32](residue_indices_obj, PyBUF_SIMPLE, numRes)
  let restypeView = borrowBuffer[int32](restype_nums_obj, PyBUF_SIMPLE)
  let numChem = restypeView.len
  let lutView = borrowBuffer[int32](lut_obj, PyBUF_SIMPLE, numChem * 256)
  let delLutView = borrowBuffer[float32](del_val_lut_obj, PyBUF_SIMPLE)
  let delLutLen = delLutView.len

  let maxAln = int(max_alignments)
  let oneHot = int(num_msa_one_hot)
  if numUnique > maxAln:
    raise newException(ValueError, "num_unique exceeds max_alignments")

  let outCells = maxAln * numRes
  let outMsaView = borrowBuffer[int64](out_msa_obj, PyBUF_WRITABLE, outCells)
  let outHasDelView = borrowBuffer[float32](out_has_del_obj, PyBUF_WRITABLE, outCells)
  let outDelValView = borrowBuffer[float32](out_del_val_obj, PyBUF_WRITABLE, outCells)

  let statsActive = compute_stats and numUnique > 0
  let outProfView =
    if statsActive: borrowBuffer[float64](out_profile_obj, PyBUF_WRITABLE, numRes * oneHot)
    else: PyBufView[float64]()
  let outDelMeanView =
    if statsActive: borrowBuffer[float32](out_del_mean_obj, PyBUF_WRITABLE, numRes)
    else: PyBufView[float32]()

  # Prefix-sum deletion row offsets once over all sequences.
  var rowOffsets = newSeq[int](numTotalSeqs)
  var totalDels = 0
  for i in 0 ..< numTotalSeqs:
    rowOffsets[i] = totalDels
    let rlen = int(delLensView.data[i])
    if rlen < 0:
      raise newException(ValueError, "negative deletion row length")
    totalDels += rlen
  let delFlatView = borrowBuffer[int32](del_flat_obj, PyBUF_SIMPLE, totalDels)

  # Precompute the sequence-invariant per-column plan once.
  var colPolyIdx = newSeq[int32](numRes)
  var polymerIdx: int32 = -1
  var isUniformSimple = numRes > 0
  let firstChem = if numRes > 0: chemView.data[0] else: 0'i32

  for idx in 0 ..< numRes:
    let chem = chemView.data[idx]
    if chem < 0 or int(chem) >= numChem:
      raise newException(ValueError, "chemtype index out of range: " & $chem)
    if chem < ligand_chemtype_index:
      if idx == 0 or resIdxView.data[idx - 1] != resIdxView.data[idx]:
        inc polymerIdx
      colPolyIdx[idx] = polymerIdx
      if chem != firstChem or int(polymerIdx) != idx:
        isUniformSimple = false
    else:
      colPolyIdx[idx] = -1
      isUniformSimple = false

  let totalPolymerRes = int(polymerIdx) + 1

  # Check once whether all LUT values for active chemtypes fit in [0, oneHot).
  var lutInRange = statsActive
  if lutInRange:
    for idx in 0 ..< numRes:
      let chem = int(chemView.data[idx])
      let base = chem * 256
      for c in 0 ..< 256:
        let v = int(lutView.data[base + c])
        if v < 0 or v >= oneHot:
          lutInRange = false
          break
      if not lutInRange:
        break

  var counts = if statsActive: newSeq[int32](numRes * oneHot) else: @[]
  var delCounts = if statsActive: newSeq[int32](numRes) else: @[]
  var runeBuf: seq[int32]

  let outMsa = outMsaView.data
  let outHasDel = outHasDelView.data
  let outDelVal = outDelValView.data
  let delFlat = delFlatView.data
  let delLut = delLutView.data
  let lutData = lutView.data
  let chemData = chemView.data
  let restypeData = restypeView.data
  let countsPtr = if counts.len > 0: cast[ptr UncheckedArray[int32]](addr counts[0]) else: nil
  let delCountsPtr = if delCounts.len > 0: cast[ptr UncheckedArray[int32]](addr delCounts[0]) else: nil

  template recordDeletion(cell, col: int; d: int32) =
    if d == 0'i32:
      outHasDel[cell] = 0.0'f32
      outDelVal[cell] = 0.0'f32
    elif d > 0'i32:
      if statsActive:
        inc delCountsPtr[col]
      outHasDel[cell] = 1.0'f32
      outDelVal[cell] =
        if int(d) < delLutLen: delLut[d]
        else: deletionValueFallback(d)
    else:
      outHasDel[cell] = 0.0'f32
      outDelVal[cell] = deletionValueFallback(d)

  for u in 0 ..< numUnique:
    let origIdx = int(uniqView.data[u])
    if origIdx < 0 or origIdx >= numTotalSeqs:
      raise newException(ValueError, "unique sequence index out of range")

    let seqSlice = borrowUtf8(pyListItem(seqList, origIdx))
    let allAscii = isAllAscii(seqSlice.data, seqSlice.len)
    var seqLen: int
    if allAscii:
      seqLen = seqSlice.len
    else:
      decodeRunesInto(seqSlice, runeBuf)
      seqLen = runeBuf.len

    if unlikely(seqLen != totalPolymerRes):
      raise newException(
        ValueError,
        "Polymer residue index length mismatch: " & $totalPolymerRes & " != " & $seqLen
      )

    let delRowLen = int(delLensView.data[origIdx])
    if unlikely(totalPolymerRes > 0 and delRowLen < totalPolymerRes):
      raise newException(
        ValueError,
        "Deletion matrix row length mismatch for sequence " & $u & ": " &
        $totalPolymerRes & " > " & $delRowLen
      )

    let rowOff = u * numRes
    let delOff = rowOffsets[origIdx]

    {.push boundChecks: off, overflowChecks: off.}
    if isUniformSimple and allAscii:
      let lut0 = cast[ptr UncheckedArray[int32]](addr lutData[int(firstChem) * 256])
      let sPtr = seqSlice.data
      if statsActive and lutInRange:
        for idx in 0 ..< numRes:
          let resId = lut0[uint8(sPtr[idx])]
          let cell = rowOff + idx
          outMsa[cell] = int64(resId)
          inc countsPtr[idx * oneHot + int(resId)]
          recordDeletion(cell, idx, delFlat[delOff + idx])
      else:
        for idx in 0 ..< numRes:
          let resId = lut0[uint8(sPtr[idx])]
          let cell = rowOff + idx
          outMsa[cell] = int64(resId)
          if statsActive:
            if unlikely(resId < 0 or int(resId) >= oneHot):
              raise newException(
                ValueError,
                "MSA residue type " & $resId & " is out of range for " & $oneHot & " one-hot classes"
              )
            inc countsPtr[idx * oneHot + int(resId)]
          recordDeletion(cell, idx, delFlat[delOff + idx])
    else:
      let sPtr = seqSlice.data
      for idx in 0 ..< numRes:
        let chem = int(chemData[idx])
        let pIdx = int(colPolyIdx[idx])
        let cell = rowOff + idx
        var resId: int32
        var d: int32 = 0

        if pIdx < 0:
          resId = restypeData[chem]
        else:
          if allAscii:
            resId = lutData[chem * 256 + int(uint8(sPtr[pIdx]))]
          else:
            let code = int(runeBuf[pIdx])
            resId = if code < 256: lutData[chem * 256 + code] else: restypeData[chem]
          d = delFlat[delOff + pIdx]

        outMsa[cell] = int64(resId)
        if statsActive:
          if unlikely(resId < 0 or int(resId) >= oneHot):
            raise newException(
              ValueError,
              "MSA residue type " & $resId & " is out of range for " & $oneHot & " one-hot classes"
            )
          inc countsPtr[idx * oneHot + int(resId)]
        recordDeletion(cell, idx, d)
    {.pop.}

  # Pad trailing alignments in place.
  if numUnique < maxAln and numRes > 0:
    let padStart = numUnique * numRes
    let padCells = (maxAln - numUnique) * numRes
    let gapVal = int64(gap_id)
    {.push boundChecks: off, overflowChecks: off.}
    for i in padStart ..< padStart + padCells:
      outMsa[i] = gapVal
    {.pop.}
    zeroMem(addr outHasDel[padStart], padCells * sizeof(float32))
    zeroMem(addr outDelVal[padStart], padCells * sizeof(float32))

  # Finalize profile and deletion mean with single divisions matching NumPy.
  if statsActive:
    let invN64 = float64(numUnique)
    let invN32 = float32(numUnique)
    let outProf = outProfView.data
    let outDelMean = outDelMeanView.data
    {.push boundChecks: off, overflowChecks: off.}
    for i in 0 ..< counts.len:
      outProf[i] = float64(countsPtr[i]) / invN64
    for r in 0 ..< numRes:
      outDelMean[r] = float32(delCountsPtr[r]) / invN32
    {.pop.}
