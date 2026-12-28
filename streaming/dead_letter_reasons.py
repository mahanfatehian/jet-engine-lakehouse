"""Stable reason codes for the dead-letter ``error`` strings the streaming job writes.

CDC parse errors (``cdc_transforms._parse_error``) and HF decode errors
(``hf_decode._decode_error``) are sentences. Operators cannot chart sentences.
:func:`reason_code` maps each sentence the job emits onto a short code.
``rpt_dead_letter_reasons`` transcribes the same prefixes, in the same order;
``tests/operator/test_dead_letter_contract.py`` fails if the SQL drifts or if a
new ``sf.lit`` error in those two modules is not classified.
"""

from __future__ import annotations

UNCLASSIFIED = "UNCLASSIFIED"

# First matching prefix wins. Longer CDC phrases are listed before the HF phrases
# that share a word ("null required field(s)" before "null field(s)").
REASON_PREFIXES: tuple[tuple[str, str], ...] = (
    ("malformed JSON envelope", "MALFORMED_ENVELOPE"),
    ("missing op", "MISSING_OP"),
    ("unsupported op", "UNSUPPORTED_OP"),
    ("both before and after are null", "MISSING_IMAGE"),
    ("missing before image", "MISSING_IMAGE"),
    ("missing after image", "MISSING_IMAGE"),
    ("missing or invalid source.ts_ms", "INVALID_TIMESTAMP"),
    ("missing or invalid ts_ms", "INVALID_TIMESTAMP"),
    ("negative source.lsn", "NEGATIVE_LSN"),
    ("null required field(s)", "NULL_REQUIRED"),
    ("invalid or out-of-range timestamp", "INVALID_TIMESTAMP"),
    ("negative value in unsigned field(s)", "UNSIGNED_VIOLATION"),
    ("null value", "NULL_VALUE"),
    ("value shorter than the 5-byte Confluent header", "SHORT_HEADER"),
    ("unknown magic byte", "BAD_MAGIC"),
    ("Avro body does not decode", "AVRO_DECODE"),
    ("null field(s)", "NULL_REQUIRED"),
    ("non-positive field(s)", "NON_POSITIVE"),
    ("frame_start_ts outside", "INVALID_TIMESTAMP"),
    ("missing vibration channel(s)", "MISSING_CHANNEL"),
    ("empty waveform", "EMPTY_WAVEFORM"),
    ("samples_f32le is not a whole number", "MISALIGNED_SAMPLES"),
)

_FROM_PREFIXES = tuple(dict.fromkeys(code for _prefix, code in REASON_PREFIXES))
REASON_CODES: tuple[str, ...] = (*_FROM_PREFIXES, "TOO_MANY_CHANNELS", UNCLASSIFIED)


def reason_code(error: str | None) -> str:
    """Code for one dead-letter error. Blank and unknown sentences are UNCLASSIFIED."""
    if error is None:
        return UNCLASSIFIED
    text = str(error).strip()
    if not text:
        return UNCLASSIFIED
    if text.startswith("more than ") and "vibration or process channels" in text:
        return "TOO_MANY_CHANNELS"
    for prefix, code in REASON_PREFIXES:
        if text.startswith(prefix):
            return code
    return UNCLASSIFIED
