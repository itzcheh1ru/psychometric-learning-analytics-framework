"""Offline anonymous V5 training and internal validation. Never activates a model."""
from argparse import ArgumentParser, RawDescriptionHelpFormatter
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .features import FEATURE_NAMES, INPUT_KEYS
from .intake import AUTHORIZATION_FIELDS, REPO_ROOT, load_approved
from .models import predict_browser
from .runtime import BLEND, CLASSES, CUTS, SEED, WIDTHS, load_runtime, sha
from .validation import nested_validation


def private_output(path):
    path = path.expanduser()
    out = path.resolve()
    if (path.is_symlink() or out.exists() or not out.parent.is_dir()
            or out.is_relative_to(REPO_ROOT.resolve())
            or any((parent / ".git").exists() for parent in out.parents)):
        raise ValueError("Use a new private output directory with an existing parent outside Git.")
    return out


def _write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def _versions():
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "pandas", "scikit-learn", "joblib",
                 "catboost", "xgboost", "interpret-core", "tabpfn"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def publish(rt, directory, browser, audit, candidate, report, explanations):
    """Publish only a complete private bundle, with no individual predictions."""
    target = private_output(directory)
    with TemporaryDirectory(dir=target.parent, prefix=".anonymous-v5-") as stage:
        folder = Path(stage) / "complete"
        folder.mkdir(mode=0o700)
        artifact = folder / "candidate.joblib"
        joblib.dump(candidate, artifact, compress=3)
        # Only deserialize our own just-written file in a private staging directory.
        probe = browser.iloc[:min(len(browser), 3)]
        expected = predict_browser(rt, candidate, probe)
        actual = predict_browser(rt, joblib.load(artifact), probe)
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_allclose(actual[1], expected[1], atol=1e-7, rtol=0)
        _write(folder / "nested_cv_report.json", report)
        _write(folder / "shap_report.json", {"outer_training_background_only": True,
                                             "selected_per_fold": explanations})
        files = {p.name: sha(p) for p in sorted(folder.iterdir())}
        manifest = {
            "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "anonymous_submission_internal_cv", "runtime_activation_authorized": False,
            "independent_validation": False, "possible_repeat_participation": True,
            "study": audit, "target": "mean_q10_q15", "cutoffs": CUTS, "class_order": CLASSES,
            "input_keys": INPUT_KEYS, "features": candidate["feature_names"],
            "candidate": candidate["metadata"], "selected": report["refit_selection"]["selected"],
            "versions": _versions(), "seed": SEED, "search_policy": rt.policy,
            "proposal_pools": rt.pools, "source_sha256": rt.sources,
            "local_weights_sha256": rt.weights_sha256, "files": files,
        }
        _write(folder / "candidate_manifest.json", manifest)
        files["candidate_manifest.json"] = sha(folder / "candidate_manifest.json")
        (folder / "SHA256SUMS").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in files.items()), encoding="utf-8")
        for file in folder.iterdir():
            file.chmod(0o600)
        private_output(target)
        folder.rename(target)
    return files["candidate_manifest.json"]


def _run(args):
    root = args.research_root.expanduser().resolve()
    prep = root / "8 - PP1" / "Phase 2 - Private Preparation"
    if bool(args.tabpfn_weights) != bool(args.tabpfn_sha256):
        raise ValueError("Supply both trusted TabPFN weights and SHA-256, or neither.")
    if args.command == "train":
        target = private_output(args.output_dir)
        args.stage = "manifest, eligibility and authorization verification"
        browser, scores, groups, audit = load_approved(
            args.manifest, args.outcome_approval, args.authorization, args.authorization_sha256, prep)
    args.stage = "trusted source and optional estimator checks"
    rt = load_runtime(root, args.tabpfn_weights, args.tabpfn_sha256)
    if args.command == "check":
        print(json.dumps({"status": "source check only, no data accessed or training authorized",
                          "inputs": len(INPUT_KEYS), "views": WIDTHS, "available": [*rt.pools, BLEND],
                          "optional_unavailable": rt.skipped, "feature_names": FEATURE_NAMES}, indent=2))
        return
    with threadpool_limits(limits=1):
        args.stage = "grouped validation, calibration and explanation"
        candidate, report, explanations = nested_validation(rt, browser, scores, groups)
        args.stage = "private packaging and reload verification"
        digest = publish(rt, target, browser, audit, candidate, report, explanations)
    print(json.dumps({"internal_validation_only": True, "n": len(browser),
                      "selected": report["refit_selection"]["selected"],
                      "candidate_manifest_sha256": digest, "runtime_activation_authorized": False}))


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="Check local model implementations without loading data.")
    train = sub.add_parser(
        "train", help="Anonymous internal validation on approved 628-source derivatives.",
        formatter_class=RawDescriptionHelpFormatter,
        epilog=(
            "Use only the independently authorized development manifest and its browser CSVs.\n"
            "Required fields in the training authorization JSON (in addition to the values below):\n"
            "  researcher_approval_reference, supervisor_approval_reference,\n"
            "  eligibility_decision_reference, development_manifest_sha256, outcome_approval_sha256,\n"
            "  eligible_submission_ids (exact cleared integer list before projection),\n"
            "  preprocessing_files (manifest configuration_sha256 keys mapped to private paths\n"
            "  relative to this authorization or absolute). Optional linked_submission_groups\n"
            "  lists reviewed sets of linked submission numbers. Keep all these records private.\n"
            + "\n".join(f"  {key} = {json.dumps(value)}" for key, value in AUTHORIZATION_FIELDS.items())
            + "\nDo not generate a trusted digest from an unverified approval file."
        ),
    )
    for cmd in (check, train):
        cmd.add_argument("--research-root", type=Path, default=Path.home() / "Desktop/SLIIT Research",
                         help="Trusted local workspace containing the original Phase 2-7 source modules.")
        cmd.add_argument("--tabpfn-weights", type=Path, help="Explicit opt-in to licensed local inference.")
        cmd.add_argument("--tabpfn-sha256", help="Trusted checksum of the approved local TabPFN checkpoint.")
    train.add_argument("--manifest", type=Path, required=True, help="Frozen, approved Phase 2.1 development_manifest.json.")
    train.add_argument("--outcome-approval", type=Path, required=True, help="Manifest-bound Phase 2.1 outcome permission.")
    train.add_argument("--authorization", type=Path, required=True)
    train.add_argument("--authorization-sha256", required=True, help="Independent trusted approval digest.")
    train.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    old_mask = os.umask(0o077)
    try:
        _run(args)
    except (ValueError, OSError, TypeError, KeyError, ImportError, RuntimeError, AssertionError) as exc:
        # Avoid echoing response content, identifiers, private paths or stack traces.
        phase = getattr(args, "stage", "input path verification")
        parser.exit(2, f"V5 {phase} stopped ({type(exc).__name__}). "
                    "Check input bindings, dependencies, grouped support and private output path.\n")
    finally:
        os.umask(old_mask)


if __name__ == "__main__":
    main()

