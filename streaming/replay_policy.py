"""Which dead-letter reason codes may go back on the topic.

Replaying a row that failed the payload contract fails the same way. Replaying
a row that did not decode can poison the consumer. An unclassified sentence
waits for a person. None of the codes the streaming job emits today is a
transient broker error, so none of them is replayable: a new code has to be
classified here or :func:`disposition` refuses it.
"""

from __future__ import annotations

from enum import StrEnum

from dead_letter_reasons import REASON_CODES


class ReplayDisposition(StrEnum):
    """What to do with one dead-letter reason code."""

    RETRY = "RETRY"
    DROP = "DROP"
    POISON = "POISON"
    QUARANTINE = "QUARANTINE"


# Payload contract: the same bytes fail again.
DROP_CODES = frozenset(
    {
        "NULL_REQUIRED",
        "NULL_VALUE",
        "NON_POSITIVE",
        "UNSIGNED_VIOLATION",
        "MISSING_IMAGE",
        "MISSING_OP",
        "MISSING_CHANNEL",
        "EMPTY_WAVEFORM",
        "NEGATIVE_LSN",
        "INVALID_TIMESTAMP",
    }
)

# The consumer could not even read the record.
POISON_CODES = frozenset(
    {
        "MALFORMED_ENVELOPE",
        "UNSUPPORTED_OP",
        "AVRO_DECODE",
        "BAD_MAGIC",
        "SHORT_HEADER",
        "MISALIGNED_SAMPLES",
        "TOO_MANY_CHANNELS",
    }
)

# A sentence the classifier does not know. A person reads it before any replay.
QUARANTINE_CODES = frozenset({"UNCLASSIFIED"})

# Reserved for a transient broker or timeout code. Empty until one exists.
RETRY_CODES: frozenset[str] = frozenset()


def disposition(reason_code: str) -> ReplayDisposition:
    """Disposition of one stable reason code.

    Raises:
        ValueError: ``reason_code`` is not classified. A new decoder error must
        be added to exactly one of the sets above.
    """
    if reason_code in RETRY_CODES:
        return ReplayDisposition.RETRY
    if reason_code in DROP_CODES:
        return ReplayDisposition.DROP
    if reason_code in POISON_CODES:
        return ReplayDisposition.POISON
    if reason_code in QUARANTINE_CODES:
        return ReplayDisposition.QUARANTINE
    raise ValueError(f"dead-letter reason {reason_code!r} has no replay disposition")


def may_replay(reason_code: str) -> bool:
    """True only for a transient code. Payload and decode failures return False."""
    return disposition(reason_code) is ReplayDisposition.RETRY


def classified_codes() -> frozenset[str]:
    """Every code this module names."""
    return DROP_CODES | POISON_CODES | QUARANTINE_CODES | RETRY_CODES


def unclassified_codes() -> frozenset[str]:
    """Reason codes the streaming job emits that this module does not classify."""
    return frozenset(REASON_CODES) - classified_codes()
