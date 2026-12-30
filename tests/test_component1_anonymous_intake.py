"""Anonymous intake regressions. Only explicitly synthetic software-test inputs."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd
import pytest

from component1_streamlit_v4.scripts.anonymous_v5 import intake


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, doc):
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_rejects_non_authorization_before_manifest_or_outcomes(tmp_path):
    unrelated = dump(tmp_path / "direction.json", {"scope": "all eligible responses"})
    with pytest.raises(ValueError, match="Explicit anonymous"):
        intake.load_approved(None, None, unrelated, digest(unrelated), None)
    with pytest.raises(ValueError, match="SHA-256"):
        intake.load_approved(None, None, unrelated, "0" * 64, None)


def test_groups_merge_answers_browser_duplicates_and_reviewed_links():
    x = pd.DataFrame({"input": [11, 22, 22, 44, 55]})
    group = intake._group_codes(
        [1, 2, 3, 4, 5], ["answer_group_1", "answer_group_1", "answer_group_3",
                          "answer_group_4", "answer_group_5"], x, [[3, 6], [6, 4]], set(range(1, 7)))
    assert len(set(group[:4])) == 1 and group[4] != group[0]
    with pytest.raises(ValueError, match="retained"):
        intake._group_codes([], [], x, [[1, 999]], {1, 2})


def test_wrong_digest_and_symlink_blocked_before_parsing(tmp_path):
    altered = tmp_path / "file.csv"
    altered.write_text("untrusted")
    with pytest.raises(ValueError, match="SHA-256"):
        intake._bound(altered, "f" * 64)
    link = tmp_path / "link.csv"
    link.symlink_to(altered)
    with pytest.raises(ValueError, match="private file"):
        intake._bound(link, digest(altered))


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    # Reuse the clean-room Phase 2.1 regression setup, never an actual study file.
    prep = Path.home() / "Desktop/SLIIT Research/8 - PP1/Phase 2 - Private Preparation"
    if not (prep / "j26_phase21_clean_test.py").is_file():
        pytest.skip("Private Phase 2.1 software regression helpers are not installed")
    clean, eda = intake._phase2(prep)
    monkeypatch.syspath_prepend(str(prep))
    from j26_phase21_clean_test import _setup_fixture

    workbook, config, faculty, review, preprocessing, out = _setup_fixture(tmp_path)
    record = clean.prepare(workbook, config, faculty, review, preprocessing, out)
    manifest = out / "development_manifest.json"
    original = {k: clean.HISTORICAL for k in (1, 2, 3, 4)}
    original[6] = clean.ADDITIONAL
    # Substitute the fixture identity only in the test process. The real intake
    # accepts neither the software workbook digest nor an alternative roster.
    monkeypatch.setattr(intake, "SOURCE_SHA256", digest(workbook))
    monkeypatch.setitem(intake.AUTHORIZATION_FIELDS, "source_sha256", digest(workbook))
    monkeypatch.setattr(intake, "_source_roster", lambda *_: (original, {5, 6}))
    files = {k: str(config / name) for k, name in intake._CONFIG.items()}
    files.update(approval=str(preprocessing), faculty=str(faculty), review=str(review))
    approval = {
        "approval_status": "approved", "outcome_analysis": "approved",
        "evaluation_method": eda.MODE, "approved_by": "software test",
        "approval_reference": "unit-test-only",
    }
    authorization = {
        **intake.AUTHORIZATION_FIELDS,
        "researcher_approval_reference": "software test only",
        "supervisor_approval_reference": "software test only",
        "eligibility_decision_reference": "software test only",
        "eligible_submission_ids": [1, 2, 3, 4], "preprocessing_files": files,
    }

    def load(*, rebind=False):
        if rebind:
            for name, info in record["files"].items():
                info["sha256"] = digest(out / name)
            for key in files:
                record["configuration_sha256"][key] = digest(Path(files[key]))
            dump(manifest, record)
        approval["development_manifest_sha256"] = digest(manifest)
        outcome_path = dump(tmp_path / "outcome.json", approval)
        authorization.update(development_manifest_sha256=digest(manifest), outcome_approval_sha256=digest(outcome_path))
        auth_path = dump(tmp_path / "test-authorization.json", authorization)
        return intake.load_approved(manifest, outcome_path, auth_path, digest(auth_path), prep)
    return load, out, authorization, approval


def test_loads_only_browser_columns_and_reports_actual_loss(handoff):
    load, out, _, _ = handoff
    # No unasked answer, even as an imputation reference, is required.
    (out / "full_68_development.csv").unlink()
    x, y, groups, audit = load()
    assert list(x) == list(intake.INPUT_KEYS)
    assert list(y) == [4, 4, 4] and groups[1] == groups[2] != groups[0]
    assert audit["browser_rows"] == 3 and audit["browser_unrepresentable"] == 1
    assert audit["participant_identity_verified"] is audit["independent_validation"] is False
    assert "submission_id" not in json.dumps(audit)


@pytest.mark.parametrize("reason,match", [
    ("test", "protected exclusions"), ("decline", "protected exclusions"),
    ("outcome", "outcome-analysis"), ("quarantine", "unresolved"), ("tamper", "SHA-256"),
    ("wrong_score", "unrounded mean"), ("projection", "loss log"), ("missing", "cover every"),
    ("bad_year", "years 1-5"), ("no_reference", "eligibility decision"),
])
def test_rejects_contradictory_or_tampered_handovers(handoff, reason, match):
    load, out, auth, approval = handoff
    csv = out / "browser_20_development.csv"
    if reason == "test":
        auth["eligible_submission_ids"].append(6)
    elif reason == "decline":
        auth["eligible_submission_ids"].append(5)
    elif reason == "outcome":
        approval["outcome_analysis"] = "pending"
    elif reason == "quarantine":
        with Path(auth["preprocessing_files"]["baseline_exclusions"]).open("a") as stream:
            stream.write("2,quarantine,unresolved,,\n")
    elif reason == "tamper":
        csv.write_bytes(b"altered")
    elif reason == "projection":
        path = out / "browser_projection_review.csv"
        path.write_text(path.read_text().replace("4,tasks_delegated,unrepresentable_no_supported_choice",
                                                 "4,tasks_delegated,projected_with_unsupported_choices_logged"))
    elif reason == "no_reference":
        auth["supervisor_approval_reference"] = "pending"
    else:
        data = pd.read_csv(csv, dtype=str)
        data.at[0, {"wrong_score": "co_score", "missing": "submission_id",
                    "bad_year": "academic_year"}[reason]] = {"wrong_score": "2", "missing": "4", "bad_year": "6"}[reason]
        data.to_csv(csv, index=False)
    with pytest.raises(ValueError, match=match):
        load(rebind=reason != "tamper")
