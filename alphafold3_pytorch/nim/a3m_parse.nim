# Single-pass, zero-copy A3M parser mirroring
# `alphafold3_pytorch.data.msa_parsing.parse_a3m`.
#
# Preserves exact Python `str` semantics:
# * `str.splitlines()` boundaries (`\n`, `\r\n`, `\r`, `\v`, `\f`, `\x1c`..`\x1e`,
#   `\x85`, `\u2028`, `\u2029`).
# * `str.strip()` unicode whitespace per line.
# * `str.islower()` counts non-ASCII lowercase runes as deletions while keeping
#   them in the sequence (`str.translate` strips ASCII lowercase only).
#
# Returns `(sequences, deletion_bytearray, row_lengths_bytearray, descriptions)`.

import std/unicode
import nimpy
import nimpy/py_types
import py_common

proc parse_a3m*(
    a3m_string: PyObject
): (PPyObject, PPyObject, PPyObject, PPyObject) {.exportpy.} =
  let src = borrowUtf8(a3m_string)
  let p = src.data
  let n = src.len
  let asciiOnly = isAllAscii(p, n)

  var seqObjs = OwnedPySeq(items: newSeqOfCap[PPyObject](1024))
  var descObjs = OwnedPySeq(items: newSeqOfCap[PPyObject](1024))
  var rowLens = newSeqOfCap[int32](1024)
  # Upper bound on total deletion entries is `n` bytes; write directly into the
  # output bytearray and shrink in place at the end (eliminating a copy).
  var (delOwned, delOut) = newPyByteArray[int32](n)
  var delLen = 0
  var seqBuf = newStringOfCap(512)

  var hasSeq = false
  var pendingDel: int32 = 0
  var curDelStart = 0

  template flushCurrent() =
    let sPtr = if seqBuf.len > 0: addr seqBuf[0] else: nil
    seqObjs.items.add(newPyStr(sPtr, seqBuf.len))
    rowLens.add(int32(delLen - curDelStart))
    seqBuf.setLen(0)
    pendingDel = 0
    curDelStart = delLen

  if asciiOnly:
    {.push boundChecks: off, overflowChecks: off.}
    var i = 0
    while i < n:
      let lineStart = i
      while i < n and p[i] notin AsciiLineBreak:
        inc i
      let lineEnd = i
      if i < n:
        if p[i] == '\r' and i + 1 < n and p[i + 1] == '\n':
          i += 2
        else:
          inc i

      var start = lineStart
      var finish = lineEnd
      while start < finish and p[start] in AsciiSpace:
        inc start
      while finish > start and p[finish - 1] in AsciiSpace:
        dec finish
      if start >= finish:
        continue

      if p[start] == '>':
        if hasSeq:
          flushCurrent()
        let dLen = finish - start - 1
        let dPtr = if dLen > 0: addr p[start + 1] else: nil
        descObjs.items.add(newPyStr(dPtr, dLen))
        hasSeq = true
        continue

      if unlikely(not hasSeq):
        raise newException(ValueError, "a3m sequence line encountered before any '>' header")

      let lineLen = finish - start
      var sLen = seqBuf.len
      seqBuf.setLen(sLen + lineLen)
      let sOut = cast[ptr UncheckedArray[char]](addr seqBuf[0])
      var dLen = delLen
      var d = pendingDel

      for j in start ..< finish:
        let c = p[j]
        if c in AsciiLower:
          inc d
        else:
          sOut[sLen] = c
          delOut[dLen] = d
          inc sLen
          inc dLen
          d = 0

      seqBuf.setLen(sLen)
      delLen = dLen
      pendingDel = d
    {.pop.}
  else:
    var i = 0
    while i < n:
      let lineStart = i
      var lineEnd = n
      while i < n:
        let (code, width) = decodeUtf8(p, i)
        if isPyLineBreak(code):
          lineEnd = i
          i += width
          if code == 0x0D and i < n and p[i] == '\n':
            inc i
          break
        i += width

      var start = lineStart
      var finish = lineEnd
      while start < finish:
        let (code, width) = decodeUtf8(p, start)
        if not isPySpace(code):
          break
        start += width
      while finish > start:
        let rStart = runeStartBefore(p, finish)
        let (code, _) = decodeUtf8(p, rStart)
        if not isPySpace(code):
          break
        finish = rStart
      if start >= finish:
        continue

      if p[start] == '>':
        if hasSeq:
          flushCurrent()
        let dLen = finish - start - 1
        let dPtr = if dLen > 0: addr p[start + 1] else: nil
        descObjs.items.add(newPyStr(dPtr, dLen))
        hasSeq = true
        continue

      if not hasSeq:
        raise newException(ValueError, "a3m sequence line encountered before any '>' header")

      var j = start
      while j < finish:
        let (code, width) = decodeUtf8(p, j)
        if isLower(Rune(code)):
          inc pendingDel
          if code > 0x7F:
            for k in j ..< j + width:
              seqBuf.add(p[k])
        else:
          delOut[delLen] = pendingDel
          inc delLen
          pendingDel = 0
          for k in j ..< j + width:
            seqBuf.add(p[k])
        j += width

  if hasSeq:
    flushCurrent()

  resizePyByteArray[int32](delOwned, delLen)

  var (lenOwned, lenPtr) = newPyByteArray[int32](rowLens.len)
  if rowLens.len > 0:
    copyMem(lenPtr, addr rowLens[0], rowLens.len * sizeof(int32))

  (seqObjs.toPyList(), delOwned.release(), lenOwned.release(), descObjs.toPyList())
