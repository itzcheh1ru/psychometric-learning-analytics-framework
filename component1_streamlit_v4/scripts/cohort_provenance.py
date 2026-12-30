"""Private pseudonymous cohort membership for Component 1 evaluation checks."""

import csv
import hashlib
import hmac
import re
from collections.abc import Iterable
from pathlib import Path


DIGEST_ALGORITHM = "hmac-sha256"
STUDY_ID_NORMALIZATION = "strip+casefold"
_STUDY_ID = re.compile(r"[a-z0-9][a-z0-9_-]{2,63}", re.ASCII)
_STUDENT_ID = re.compile(r"[a-z]{1,4}[-_]?\d{7,}", re.ASCII)
_HEX_DIGEST = re.compile(r"[a-f0-9]{64}", re.ASCII)


def read_cohort_key(path: Path) -> bytes:
    """Read the same privately stored random binary key for both workflows."""
    key = path.read_bytes()
    if len(key) < 32:
        raise ValueError("Cohort key file must contain at least 32 random bytes.")
    return key


def cohort_key_id(key: bytes) -> str:
    return hmac.digest(key, b"j26-ds-310-component1-cohort-key-v1", "sha256").hex()


def study_id_digests(study_ids: Iterable[object], key: bytes) -> list[str]:
    """Preserve row order; reject missing, direct, and duplicate identifiers."""
    normalized_ids = set()
    digests = []
    for row_number, raw_id in enumerate(study_ids, start=2):
        study_id = raw_id.strip().casefold() if isinstance(raw_id, str) else ""
        if (
            not _STUDY_ID.fullmatch(study_id)
            or study_id.isdecimal()
            or _STUDENT_ID.fullmatch(study_id)
        ):
            raise ValueError(f"Use a stable pseudonymous study_id in row {row_number}.")
        if study_id in normalized_ids:
            raise ValueError(f"Duplicate participant study_id in row {row_number}.")
        normalized_ids.add(study_id)
        digests.append(hmac.digest(key, study_id.encode("ascii"), "sha256").hex())
    return digests


def read_cohort_roster(path: Path, key: bytes) -> set[str]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.reader(handle, strict=True)
        if next(rows, []) != ["study_id"]:
            raise ValueError("A private cohort roster must have one study_id column.")
        study_ids = []
        for row in rows:
            if len(row) != 1:
                raise ValueError("Each cohort roster row must contain exactly one study_id.")
            study_ids.append(row[0])
    if not study_ids:
        raise ValueError("Cohort roster must include participant IDs.")
    return set(study_id_digests(study_ids, key))


def parse_manifest_digests(manifest: dict, field: str) -> set[str]:
    digests = manifest.get(field)
    if not isinstance(digests, list) or not digests or not all(
        isinstance(digest, str) and _HEX_DIGEST.fullmatch(digest) for digest in digests
    ):
        raise ValueError(f"Manifest field {field} must contain keyed participant digests.")
    unique = set(digests)
    if len(unique) != len(digests):
        raise ValueError(f"Manifest field {field} contains duplicate participant digests.")
    return unique


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
