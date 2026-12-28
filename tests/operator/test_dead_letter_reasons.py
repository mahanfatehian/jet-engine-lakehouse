"""Every decoder sentence maps to a stable code, including the ones built with a count in the middle."""

from __future__ import annotations

import re
from pathlib import Path

from dead_letter_reasons import REASON_PREFIXES, reason_code

REPO = Path(__file__).resolve().parents[2]
DECODERS = (
    REPO / "streaming" / "cdc_transforms.py",
    REPO / "streaming" / "hf_decode.py",
)


def _sentences(path: Path) -> list[str]:
    """Complete error sentences and the labels the decoders prepend to a field list."""
    text = path.read_text(encoding="utf-8")
    found = re.findall(r'sf\.lit\("([^"]+)"\)', text)
    found.extend(re.findall(r'_named\(\s*"([^"]+)"', text))
    found.extend(re.findall(r'_failing_fields\(\s*"([^"]+)"', text))
    sentences: list[str] = []
    for literal in found:
        if literal != literal.strip() or len(literal) < 8 or literal.endswith(("(", "'", ":")):
            continue
        sentences.append(literal)
    return sentences


def test_the_sentences_the_decoders_emit_are_classified() -> None:
    sentences = [sentence for path in DECODERS for sentence in _sentences(path)]
    assert len(sentences) >= 10
    unclassified = [sentence for sentence in sentences if reason_code(sentence) == "UNCLASSIFIED"]
    assert unclassified == []


def test_prefixes_still_match_when_the_decoder_appends_a_field_list() -> None:
    assert reason_code("null required field(s): event_ts, engine_id") == "NULL_REQUIRED"
    assert reason_code("unsupported op 'x'") == "UNSUPPORTED_OP"
    assert reason_code("missing before image for op 'd'") == "MISSING_IMAGE"
    assert reason_code("unknown magic byte 0x01 (Confluent: 0x00)") == "BAD_MAGIC"
    assert reason_code("more than 65535 vibration or process channels") == "TOO_MANY_CHANNELS"


def test_blank_and_unknown_sentences_stay_unclassified() -> None:
    assert reason_code(None) == "UNCLASSIFIED"
    assert reason_code("  ") == "UNCLASSIFIED"
    assert reason_code("kafka broker disconnected") == "UNCLASSIFIED"


def test_null_required_is_not_swallowed_by_the_shorter_null_field_prefix() -> None:
    prefixes = [prefix for prefix, _code in REASON_PREFIXES]
    assert prefixes.index("null required field(s)") < prefixes.index("null field(s)")
    assert reason_code("null field(s): frame_start_ts") == "NULL_REQUIRED"
