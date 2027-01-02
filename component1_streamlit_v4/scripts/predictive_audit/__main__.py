"""Audit frozen V5 and run a single paired sensitivity comparison outside Git."""
import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from ..anonymous_v5 import intake, runtime, validation
from ..anonymous_v7.__main__ import _approved, _json, _save
from ..anonymous_v8.__main__ import _checkpoint
from ..anonymous_v9.__main__ import _private_folder
from . import margin, verification


def _protocol(folder, protocol):
    signature = hashlib.sha256(_json(protocol)).hexdigest()
    path = folder / "protocol.json"
    if path.exists():
        if runtime.sha(intake._private(path)) != signature:
            raise ValueError("Protocol changed. Preserve the existing study.")
    elif any(folder.iterdir()):
        raise ValueError("A new run requires an empty directory.")
    else:
        _save(path, _json(protocol))
    return signature


def _counts(y, plans):
    def counts(rows):
        return np.bincount(y[rows], minlength=3)
    return [dict(outer=counts(held), inner=[counts(tr[b]) for _, b in inner])
            for tr, held, inner in plans]


def run(root, folder, auth_sha, inventory_sha):
    folder = _private_folder(folder)
    archive, audit, _, data, _, old = _approved(root, auth_sha, inventory_sha)
    package = root / "8 - PP1" / "V5 Approved"
    browser, projection = verification.projection(package, audit, data)
    y, groups = data["y"], data["groups"]
    plans = validation._plans(replace(archive, archive_replay=False), y, groups)[0][:-1]
    if (len(plans) != 5 or any(len(inner) != 5 for _, _, inner in plans)
            or len(np.unique(groups)) != len(y)):
        raise ValueError("Expected the authorized five-by-five submission schedule.")
    repo = intake.REPO_ROOT
    scripts = Path(__file__).resolve().parents[1]
    sources = [p for name in ("anonymous_v7", "anonymous_v8", "anonymous_v9", "predictive_audit")
               for p in (scripts / name).glob("*.py")]
    sources.extend((repo / "app/services/cognitive_offloading").glob("*.py"))
    protocol = dict(
        scope="Exploratory internal comparison only. No refit, deployment or independent validation.",
        manifest=audit["manifest_sha256"], inventory=inventory_sha, cuts=runtime.CUTS,
        package_manifest=runtime.sha(package / "run-001/candidate_manifest.json"),
        seed=runtime.SEED, schedule=hashlib.sha256(_json(plans)).hexdigest(),
        old_counts=_counts(y, old[:-1]), paired_counts=_counts(y, plans),
        features=44, arms=margin.ARMS, penalties=margin.ALPHAS, landmarks=margin.LANDMARKS,
        margin=margin.MARGIN, selection="inner mean macro F1, high recall, lower pooled RMSE",
        retention="V6 rule, paired 5000 fixed-fold group resamples against concurrent Ridge",
        numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
        upstream=archive.sources, sources={str(f.relative_to(repo)): runtime.sha(f) for f in sources})
    signature = _protocol(folder, protocol)

    def cached(key, execute):
        return _checkpoint(folder / f"{key}.json", signature + "/" + str(key), execute)

    # Only reuse statistical fits. Reopen the pinned model and exercise the
    # current Flask routes even when every outer prediction is already saved.
    check = verification.website(package / "run-001", browser, data["X"][:, :44])
    summary = dict(protocol=signature, website=check, projection=projection,
                   historical=verification.historical(data), paired=margin.paired(data, plans, cached))
    _save(folder / "summary.json", _json(summary))
    print("Verified assessments:", check["assessments"])
    for name, row in summary["paired"]["results"].items():
        print(name, "accuracy", row["accuracy"], "macro F1", row["macro_f1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--v6-inventory-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(1):
        run(args.research_root.expanduser().resolve(), args.output,
            os.environ.get("V5_AUTH_SHA256"), args.v6_inventory_sha256)


if __name__ == "__main__":
    main()
