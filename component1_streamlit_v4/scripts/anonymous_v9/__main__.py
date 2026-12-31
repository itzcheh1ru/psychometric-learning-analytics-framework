"""Component 1 aggregate measurement diagnostics on the authorized anonymous intake."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

from ..anonymous_v5 import intake, runtime
from ..anonymous_v7.__main__ import _approved, _json, _save
from ..anonymous_v8.__main__ import _checkpoint
from . import alignment, evidence


def _diagnosis(root, inventory_sha):
    v6 = root / "8 - PP1" / "V6 Targeted Evaluation"
    inventory = intake._bound(v6 / "SHA256SUMS", inventory_sha).decode()
    entries = {f: h for h, f in (s.split("  ", 1) for s in inventory.splitlines())}
    ref = "results/diagnosis.json"
    return json.loads(intake._bound(v6 / ref, entries[ref]), object_pairs_hook=intake._unique)


def _private_folder(folder):
    folder = folder.expanduser().resolve()
    if (folder.is_relative_to(intake.REPO_ROOT.resolve())
            or any((d / ".git").exists() for d in (folder, *folder.parents))):
        raise ValueError("Use a private directory outside Git.")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_mode & 0o077:
        raise ValueError("Private owner-only output directory required.")
    return folder


def run(root, folder, auth_sha, inventory_sha):
    folder = _private_folder(folder)
    _, audit, _, data, _, _ = _approved(root, auth_sha, inventory_sha)
    archive = _diagnosis(root, inventory_sha)
    c = data["cohort"]
    if (len(np.unique(data["groups"])) != len(c) or c.shape != (376,)
            or not np.array_equal(np.bincount(c), [72, 298, 6])):
        raise ValueError("The archived submission groups or cohort counts changed.")
    package = Path(__file__).parent
    protocol = dict(
        scope="Exploratory aggregate measurement. No exclusions, scoring changes or predictor fits.",
        manifest=audit["manifest_sha256"], inventory=inventory_sha, cuts=runtime.CUTS,
        numpy=np.__version__, scipy=scipy.__version__, permutations=999,
        sources={str(f.relative_to(package.parent)): runtime.sha(f) for d in
                 ("anonymous_v5", "anonymous_v7", "anonymous_v8", "anonymous_v9")
                 for f in (package.parent / d).glob("*.py")})
    signature = hashlib.sha256(_json(protocol)).hexdigest()
    header = folder / "protocol.json"
    if header.exists():
        if runtime.sha(header) != signature:
            raise ValueError("Incompatible sources or inputs. Preserve this run.")
    elif any(folder.iterdir()):
        raise ValueError("Use an empty directory for a new study.")
    else:
        _save(header, _json(protocol))

    def cached(key, execute):
        return _checkpoint(folder / (key + ".json"), signature + "/" + key, execute)

    scopes = {}
    masks = {"all": np.ones(len(c), bool), "earlier": c == 0, "pattern": c == 1, "outside": c != 1}
    for i, (name, key) in enumerate(evidence.SCOPE_NAMES.items()):
        mask = masks[name]
        results = archive["cohort"][key]
        if (mask.sum() != results["n"] or int((data["baseline"][mask] == data["y"][mask]).sum())
                != results["correct"]):
            raise ValueError("Frozen cohort performance is misaligned.")
        items = data["items"][mask]
        raw = archive["reliability"][key]
        seed = runtime.SEED + 9 + i
        row = cached("measurement-" + name, lambda: evidence.reference_scope(items, raw, seed))
        scopes[name] = dict(measurement=row, v5_accuracy=results["accuracy"],
                            v5_score_correlation=results["score_r"])
    summary = dict(
        protocol=signature, scopes=scopes, frozen_v5=evidence.baseline(data, archive),
        alignment=cached("alignment", lambda: alignment.summarize(data)),
        styles=cached("styles", lambda: evidence.style_evidence(data)),
        cautions=[
            "Anonymous submissions are not verified unique participants. No external validation.",
            "The 298 collection-pattern records remain included. Six later rows enter pooled scopes only.",
            "Polychoric parallel analysis screens dimensionality. It does not establish invariance.",
            "SEM assumes raw alpha approximates reliability. Neither is empirical test-retest stability.",
            "Parallel forms assume locally independent responses and a stable normally distributed trait.",
            "Knowing that trait is hypothetical. Scenario agreement is neither accuracy nor a ceiling.",
        ])
    _save(folder / "summary.json", _json(summary))
    print("All four aggregate scopes verified. Frozen V5 coverage:", summary["frozen_v5"]["coverage"])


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
