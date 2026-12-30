"""Fail-closed, local intake for the reconciled 628-submission anonymous study.

The custodian's separately supplied SHA-256 authenticates the entire training
authorization. The code checks its scope and bindings, not the authenticity of
human signatures. Never derive that trusted value from an untrusted handoff.

In addition to the fixed fields below, authorization.json contains nonempty
researcher_approval_reference, supervisor_approval_reference and
eligibility_decision_reference, development_manifest_sha256, outcome_approval_sha256,
eligible_submission_ids (the exact cleared integer list *before* projection),
and preprocessing_files (the manifest configuration_sha256 keys mapped to files
relative to authorization.json or absolute private paths). Optional
linked_submission_groups is a list of lists of IDs among those retained.
The cleaned CSV, decision records, IDs and linkage data must stay outside Git.
"""

from collections import Counter
import csv
from hashlib import sha256
from importlib import import_module
import io
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from component1_streamlit_v4.scripts.evaluate_independent_cohort import REPO_ROOT
from component1_streamlit_v4.scripts.final_training_intake import SECTION_E_ITEMS
from .features import INPUT_KEYS, build_features

SOURCE_SHA256 = "11987907779c6e01ca10a907350e5505573ed6d530dd530b8ebc2fac8e368692"
AUTHORIZATION_FIELDS = {
    "schema_version": 1, "purpose": "component1_anonymous_v5_training",
    "evaluation_method": "submission_level_internal_cv", "target_definition": "mean_q10_q15",
    "participant_training_approved": True, "group_review_completed": True,
    "source_sha256": SOURCE_SHA256,
}
# Frozen evidence protects existing exclusions even if a newer operational
# roster or eligibility decision accidentally reinstates one of those records.
_BASELINE = {
    "data_exclusion_and_review_log.csv": "b66b3cf9f3e9182bd8101943ab634a732cdbca5cb3b0fa8d4026337b75df5a2d",
    "submission_cohorts.csv": "e4da85308d960d212350ea52f1a15aa9cfcddbe0c8bed909476c65df3466c138",
    "forms_reconciliation_628_v1.json": "10d3d90760111d1137f47dd74c4d3a7ab469012534712fad71ce04d32da90470",
}
_CONFIG = {
    "headers": "survey_header_mapping.json", "checkbox": "checkbox_encoding.json",
    "baseline_review": "eligibility_and_duplication_review.csv",
    "baseline_exclusions": "data_exclusion_and_review_log.csv", "roster": "submission_cohorts.csv",
}
_BROWSER = "browser_20_development.csv"
_LOSS = "browser_projection_review.csv"


def _private(path):
    path = Path(path).expanduser()
    resolved = path.resolve()
    if (path.is_symlink() or resolved.is_relative_to(REPO_ROOT.resolve())
            or any((p / ".git").exists() for p in resolved.parents) or not resolved.is_file()):
        raise ValueError("An input is missing or is not a private file outside Git.")
    return resolved


def _bound(path, digest):
    data = _private(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("A private file does not match its required SHA-256.")
    return data


def _unique(pairs):
    parsed = dict(pairs)
    if len(parsed) != len(pairs):
        raise ValueError("Duplicate authorization or approval keys.")
    return parsed


def _ids(values):
    if (not isinstance(values, list) or not values or any(type(i) is not int or i <= 0 for i in values)
            or len(set(values)) != len(values)):
        raise ValueError("Expected a nonempty, unique list of approved integer submission numbers.")
    return set(values)


def _permission(path, digest):
    if not digest:
        raise ValueError("A trusted training authorization SHA-256 is required.")
    auth = json.loads(_bound(path, digest), object_pairs_hook=_unique)
    if not isinstance(auth, dict) or any(
        type(auth.get(k)) is not type(v) or auth.get(k) != v for k, v in AUTHORIZATION_FIELDS.items()
    ):
        raise ValueError("Explicit anonymous V5 training authorization for the 628 source is required.")
    for key in ("researcher_approval_reference", "supervisor_approval_reference", "eligibility_decision_reference"):
        reference = auth.get(key)
        if not isinstance(reference, str) or reference.strip().lower() in {
            "", "pending", "pending_not_documented", "unknown", "unresolved", "none", "n/a",
        }:
            raise ValueError("Missing researcher, supervisor or eligibility decision reference.")
    return auth, _ids(auth.get("eligible_submission_ids"))


def _phase2(prep):
    folder = prep.resolve()
    modules = []
    sys.path.insert(0, str(folder))
    try:
        for name in ("j26_phase2_profile_tools", "j26_phase21_clean", "j26_phase21_eda"):
            source = folder / (name + ".py")
            if not source.is_file() or source.is_symlink():
                raise ValueError("Missing trusted Phase 2.1 source.")
            module = import_module(name)
            if Path(module.__file__).resolve() != source:
                raise ValueError("Mixed Phase 2.1 source directories.")
            modules.append(module)
    finally:
        sys.path.remove(str(folder))
    return modules[1], modules[2]


def _source_roster(prep, clean):
    # No raw workbook or survey answers are needed to check the frozen decisions.
    for name, digest in _BASELINE.items():
        _bound(prep / name, digest)
    records = clean._read_table(prep / "submission_cohorts.csv", ("submission_id", "cohort_status"))
    roster = {clean._submission_id(r["submission_id"]): r["cohort_status"] for r in records}
    decisions = clean._read_table(prep / "data_exclusion_and_review_log.csv",
                                  ("submission_id", "disposition", "reason"))
    denied = {clean._submission_id(r["submission_id"]) for r in decisions if r["disposition"] == "exclude"}
    reconciliation = clean._read_json(prep / "forms_reconciliation_628_v1.json")
    for row in reconciliation["additional_response_review"]:
        if row["consent"] == "accepted" and row["explicit_test_marker"] is False:
            roster[row["forms_response_id"]] = clean.ADDITIONAL
    if len(roster) != 625 or len(denied) != 248 or len(roster.keys() - denied) != 380:
        raise ValueError("Unexpected frozen consent or exclusion counts.")
    return roster, denied


def _configuration(auth_path, auth, manifest, clean, prep, cleared):
    hashes, supplied = manifest["configuration_sha256"], auth["preprocessing_files"]
    required = set(_CONFIG) | {"approval", "faculty", "review"}
    if set(hashes) != required or set(supplied) != required:
        raise ValueError("Bind the complete Phase 2.1 configuration and review files.")
    paths = {k: _private(auth_path.parent / supplied[k]) for k in required}
    folder = paths["headers"].parent
    if any(paths[k] != folder / name for k, name in _CONFIG.items()):
        raise ValueError("Expected the matching Phase 2.1 configuration directory.")
    for k in required:
        _bound(paths[k], hashes[k])
    method = clean._approved_method(paths["approval"])
    headers = clean._read_json(paths["headers"])
    if (headers["workbook_sha256"] != SOURCE_SHA256 or manifest["source_sha256"] != SOURCE_SHA256
            or method["approval_reference"] != manifest["approval_reference"]
            or method["development_statuses"] != manifest["approved_development_statuses"]
            or manifest["browser_predictors"] != list(INPUT_KEYS)):
        raise ValueError("The approved 628 source, browser schema or preprocessing scope does not match.")
    aliases = clean._faculty_aliases(paths["faculty"], headers["expected_degree_count"])
    clean._forms_schema(headers, clean._read_json(paths["checkbox"]), aliases)
    original, prohibited = _source_roster(prep, clean)
    roster, excluded = clean._review_decisions(folder, paths["review"])
    if roster != original or prohibited & cleared:
        raise ValueError("Consent, original provenance or protected exclusions conflict with the approved list.")
    active = clean._read_table(paths["baseline_exclusions"], ("submission_id", "disposition", "reason"))
    declined = set()
    for row in active:
        sid = clean._submission_id(row["submission_id"])
        if row["reason"] == "declined_consent":
            declined.add(sid)
        if sid in cleared and row["disposition"].strip().lower() not in {"include", "eligible", "approved", "retain"}:
            raise ValueError("A proposed row still has an excluded or unresolved disposition.")
    expected = {i for i, status in roster.items() if status in method["development_statuses"]} - excluded
    counts = manifest["counts"]
    if (declined != prohibited - original.keys() or cleared != expected
            or counts["retained"] != len(cleared) or counts["declined"] != len(declined)
            or counts["review_exclusions"] != len(excluded)
            or counts["by_provenance"] != Counter(roster[i] for i in cleared)):
        raise ValueError("The cleared list and roster do not reconcile to the approved preprocessing scope.")
    return roster


def _derivative(directory, manifest, name, columns):
    desc = manifest["files"][name]
    data = _bound(directory / name, desc["sha256"])
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    if next(reader, []) != columns:
        raise ValueError("Unexpected anonymous derivative column names or order.")
    rows = list(reader)
    if len(rows) != desc["records"] or any(len(row) != len(columns) for row in rows):
        raise ValueError("Incorrect anonymous derivative size.")
    return pd.DataFrame(rows, columns=columns)


def _projection_loss(directory, manifest, cleared, clean):
    review = _derivative(directory, manifest, _LOSS, ["submission_id", "field", "disposition"])
    unsupported = set()
    seen = set()
    for raw_id, field, reason in review.itertuples(index=False, name=None):
        sid = clean._submission_id(raw_id)
        if sid not in cleared or field not in INPUT_KEYS or (sid, field) in seen:
            raise ValueError("Invalid browser projection review.")
        seen.add((sid, field))
        if field in ("tools_used", "tasks_delegated"):
            if reason == "projected_with_unsupported_choices_logged":
                continue
            if reason != "unrepresentable_no_supported_choice":
                raise ValueError("Invalid checkbox projection decision.")
        elif field == "degree_field" or reason != "unrepresentable_missing":
            raise ValueError("Unapproved projection omission.")
        unsupported.add(sid)
    if len(unsupported) != manifest["counts"]["browser_unrepresentable"]:
        raise ValueError("Browser loss log and manifest counts disagree.")
    return unsupported


def _group_codes(ids, declared, features, links, cleared):
    # Union existing exact-answer groups, canonical browser duplicates and any
    # reviewed cross-submission links. Preserve transitive links through omissions.
    parent = {i: i for i in cleared}

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        a, b = root(i), root(j)
        parent[max(a, b)] = min(a, b)

    for group in links:
        if not _ids(group) <= cleared or len(group) < 2:
            raise ValueError("Reviewed linkage groups must refer to retained submissions.")
        for i in group[1:]:
            join(group[0], i)
    duplicates = {}
    for sid, group, row in zip(ids, declared, features.itertuples(index=False, name=None), strict=True):
        token = group.removeprefix("answer_group_")
        if not token.isascii() or not token.isdecimal() or int(token) not in cleared or group != f"answer_group_{int(token)}":
            raise ValueError("Invalid Phase 2.1 answer group.")
        join(sid, int(token))
        join(sid, duplicates.setdefault(row, sid))
    return np.unique([root(i) for i in ids], return_inverse=True)[1]


def load_approved(manifest: Path, outcome_approval: Path, authorization: Path,
                  authorization_sha256: str, prep: Path):
    """Return only browser answers, exact scores, opaque groups and aggregate audit."""
    authorization = _private(authorization)
    auth, cleared = _permission(authorization, authorization_sha256)
    manifest, outcome_approval = _private(manifest), _private(outcome_approval)
    outcome = json.loads(_bound(outcome_approval, auth["outcome_approval_sha256"]), object_pairs_hook=_unique)
    _bound(manifest, auth["development_manifest_sha256"])
    clean, eda = _phase2(Path(prep))
    record, approval, digest = eda._load_approved(manifest, outcome_approval)
    if digest != auth["development_manifest_sha256"] or approval != outcome:
        raise ValueError("Changed approval or development manifest.")
    roster = _configuration(authorization, auth, record, clean, prep, cleared)
    omitted = _projection_loss(manifest.parent, record, cleared, clean)
    rows = _derivative(manifest.parent, record, _BROWSER,
                       [*clean.META_COLUMNS, *INPUT_KEYS, *SECTION_E_ITEMS, "co_score"])
    ids = rows["submission_id"].map(clean._submission_id)
    if rows.empty or ids.duplicated().any() or set(ids) != cleared - omitted:
        raise ValueError("Browser rows must cover every approved, representable submission exactly once.")
    if not rows["submission_provenance"].equals(ids.map(roster)):
        raise ValueError("Submission provenance does not match the verified roster.")
    browser = rows[list(INPUT_KEYS)].copy()
    features = build_features(browser, 41)
    if (features["academic_year"] > 5).any():
        raise ValueError("Anonymous undergraduate training requires academic years 1-5.")
    groups = _group_codes(ids, rows["fold_group"], features, auth.get("linked_submission_groups", []), cleared)
    items = rows[list(SECTION_E_ITEMS)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    scores = items.mean(axis=1)
    reported = pd.to_numeric(rows["co_score"], errors="coerce").to_numpy(dtype=float)
    if not (np.isin(items, [1, 2, 3, 4, 5]).all() and np.allclose(scores, reported, rtol=0, atol=1e-10)):
        raise ValueError("The score must equal the unrounded mean of all six Q10-Q15 ratings.")
    audit = {
        "evaluation_method": eda.MODE, "source_sha256": SOURCE_SHA256, "manifest_sha256": digest,
        "authorization_sha256": authorization_sha256, "outcome_approval_sha256": auth["outcome_approval_sha256"],
        "retained": len(cleared), "browser_unrepresentable": len(omitted), "browser_rows": len(rows),
        "groups": len(set(groups)), "browser_by_provenance": dict(Counter(rows["submission_provenance"])),
        "participant_identity_verified": False, "independent_validation": False,
    }
    return browser, scores, groups, audit
