"""Map a discarded two-character OCR read when Y or y stands for 4.

Only a two-character read with exactly one non-digit character is considered,
and that character must be Y or y. The other character must already be a digit.
The mapped text keeps the original confidence. Roster membership is not decided
here; callers keep using the existing roster check.
"""


def map_yy_to_four(text, confidence):
    txt = str(text)
    if txt.isdigit():
        return txt, float(confidence)
    if len(txt) != 2:
        return None
    bad = [i for i, ch in enumerate(txt) if not ch.isdigit()]
    if len(bad) != 1 or txt[bad[0]] not in ("Y", "y"):
        return None
    chars = list(txt)
    chars[bad[0]] = "4"
    mapped = "".join(chars)
    if not mapped.isdigit():
        return None
    return mapped, float(confidence)


def cache_reads(raw_reads, roster=None):
    """Digit reads kept by the cache, plus Y/y reads mapped to digits.

    A mapped read that fails the roster check is dropped, so it stays out of
    naming and carry the same way the unmapped text was discarded before.
    Existing digit reads are unchanged.
    """
    out = []
    for text, confidence in raw_reads or []:
        txt = str(text)
        mapped = map_yy_to_four(text, confidence)
        if mapped is None:
            continue
        if not txt.isdigit() and roster is not None and mapped[0] not in roster:
            continue
        out.append(mapped)
    return out
