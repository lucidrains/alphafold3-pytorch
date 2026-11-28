# Zero-copy species ID extraction mirroring
# `alphafold3_pytorch.data.msa_parsing.get_identifiers`.
#
# Operates directly on borrowed CPython UTF-8 buffers with zero intermediate
# Nim string allocations, sharing a single empty Python `str` for non-matches.

import nimpy
import nimpy/py_types
import py_common

proc stripSpan(p: ptr UncheckedArray[char]; a, b: int; asciiOnly: bool): (int, int) {.inline.} =
  var s = a
  var e = b
  if asciiOnly:
    while s < e and p[s] in AsciiSpace:
      inc s
    while e > s and p[e - 1] in AsciiSpace:
      dec e
  else:
    while s < e:
      let (code, width) = decodeUtf8(p, s)
      if not isPySpace(code):
        break
      s += width
    while e > s:
      let rStart = runeStartBefore(p, e)
      let (code, _) = decodeUtf8(p, rStart)
      if not isPySpace(code):
        break
      e = rStart
  (s, e)

proc matchUniprotSpecies(p: ptr UncheckedArray[char]; a, b: int): (int, int) {.inline.} =
  ## Match `^(?:tr|sp)\|[A-Za-z0-9]{6,10}(?:_\d)?\|(?:[A-Za-z0-9]+)_([A-Za-z0-9]){1,5}(?:_\d+)?$`
  ## over `p[a ..< b]`; returns `(start, len)` with `len == 0` on mismatch.
  var i = a

  # (?:tr|sp)\|
  if b - i < 3 or p[i + 2] != '|' or not (
      (p[i] == 't' and p[i + 1] == 'r') or
      (p[i] == 's' and p[i + 1] == 'p')):
    return (0, 0)
  i += 3

  # [A-Za-z0-9]{6,10}
  let accStart = i
  while i < b and p[i] in AsciiAlphaNum:
    inc i
  let accLen = i - accStart
  if accLen < 6 or accLen > 10:
    return (0, 0)

  # (?:_\d)?
  if i + 1 < b and p[i] == '_' and p[i + 1] in AsciiDigits:
    i += 2

  # \|
  if i >= b or p[i] != '|':
    return (0, 0)
  inc i

  # (?:[A-Za-z0-9]+)_
  let entryStart = i
  while i < b and p[i] in AsciiAlphaNum:
    inc i
  if i == entryStart or i >= b or p[i] != '_':
    return (0, 0)
  inc i

  # ([A-Za-z0-9]){1,5}
  let spStart = i
  let spLimit = min(b, i + 5)
  while i < spLimit and p[i] in AsciiAlphaNum:
    inc i
  let spLen = i - spStart
  if spLen == 0:
    return (0, 0)

  # (?:_\d+)?
  if i + 1 < b and p[i] == '_' and p[i + 1] in AsciiDigits:
    i += 2
    while i < b and p[i] in AsciiDigits:
      inc i

  if i != b:
    return (0, 0)
  (spStart, spLen)

proc extractSpeciesSpan(s: ByteSlice; tabSeparated: bool): (int, int) {.inline.} =
  let p = s.data
  let n = s.len
  if n == 0:
    return (0, 0)

  let asciiOnly = isAllAscii(p, n)

  if tabSeparated:
    # Python: `description.split("\t")[-1].strip()` if "\t" in description else ""
    var lastTab = -1
    var i = n - 1
    while i >= 0:
      if p[i] == '\t':
        lastTab = i
        break
      dec i
    if lastTab < 0:
      return (0, 0)
    let (a, b) = stripSpan(p, lastTab + 1, n, asciiOnly)
    return (a, b - a)

  # Python: `description.split()[0].partition("/")[0]` then strip + uniprot regex
  var tokStart = 0
  var tokEnd = 0
  if asciiOnly:
    while tokStart < n and p[tokStart] in AsciiSpace:
      inc tokStart
    tokEnd = tokStart
    while tokEnd < n and p[tokEnd] notin AsciiSpace:
      inc tokEnd
  else:
    while tokStart < n:
      let (code, width) = decodeUtf8(p, tokStart)
      if not isPySpace(code):
        break
      tokStart += width
    tokEnd = tokStart
    while tokEnd < n:
      let (code, width) = decodeUtf8(p, tokEnd)
      if isPySpace(code):
        break
      tokEnd += width

  if tokStart >= tokEnd:
    return (0, 0)

  # Truncate at first '/'
  var slashEnd = tokStart
  while slashEnd < tokEnd and p[slashEnd] != '/':
    inc slashEnd

  matchUniprotSpecies(p, tokStart, slashEnd)

proc species_ids*(
    descriptions: PyObject;
    tab_separated_alignment_headers: bool;
): PPyObject {.exportpy.} =
  let (descList, n) = requirePyList(descriptions)
  var outSeq = OwnedPySeq(items: newSeq[PPyObject](n))
  var emptyStr = OwnedPyObj(raw: newPyStrEmpty())

  {.push boundChecks: off, overflowChecks: off.}
  for i in 0 ..< n:
    let s = borrowUtf8(pyListItem(descList, i))
    let (spStart, spLen) = extractSpeciesSpan(s, tab_separated_alignment_headers)
    if spLen == 0:
      pyIncRef(emptyStr.raw)
      outSeq.items[i] = emptyStr.raw
    else:
      outSeq.items[i] = newPyStr(addr s.data[spStart], spLen)
  {.pop.}

  outSeq.toPyList()
