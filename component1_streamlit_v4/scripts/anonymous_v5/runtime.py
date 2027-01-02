"""Load the project's trusted implementation modules, never archived runs or records."""
from dataclasses import dataclass
import hashlib
import importlib
from pathlib import Path
import sys

from . import optional

EXPERIMENT = "Component 1 - Technical Fixture Experiment"
PHASE7 = "Phase 7 - Final Training Readiness"
HIERARCHY = "Production Model - Hierarchical Development"
WIDTHS = (41, 44, 49)
CLASSES = ("Low", "Medium", "High")
CUTS = (2.667, 3.500)
SEED = 214310
CORE = {
    "ridge": "thresholded_ridge",
    "elastic_net": "thresholded_elastic_net",
    "cumulative": "cumulative_logistic",
    "pca_logistic": "pca_logistic",
}
HEADS = ("high_first", "low_first")
BLEND = "regularized_blend"
# Fixed members prevent tuned parameters from seeing the meta-validation fold.
MEMBERS = ("cumulative", "pca_logistic", *HEADS)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Runtime:
    search: object
    package: object
    hierarchy: object
    pools: dict
    policy: dict
    skipped: dict
    sources: dict
    weights: Path | None
    weights_sha256: str | None
    archive_replay: bool = False


def load_runtime(research_root, weights=None, weights_sha256=None):
    exp = (research_root / "8 - PP1" / EXPERIMENT).resolve()
    paths = [exp / PHASE7, exp / HIERARCHY]
    if not all(folder.is_dir() for folder in paths):
        raise ValueError("Missing private Phase 7 or hierarchy source directory. Check --research-root.")
    for folder in paths:
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    search = importlib.import_module("phase7_search")
    package = importlib.import_module("phase7_package")
    hierarchy = importlib.import_module("hierarchy_model")
    source_files = [Path(mod.__file__).resolve() for mod in (
        search, package, hierarchy, search.models, search.models.base,
        search.calibration, search.optimization, sys.modules["phase4_explain"],
    )]
    if any(not path.is_relative_to(exp) for path in source_files):
        raise ValueError("Mixed research code roots. Use one trusted workspace per process.")
    profile_file = paths[0] / "phase7_profile.json"
    profile = search.load_profile(profile_file)
    if tuple(profile["score_cutoffs"]) != CUTS or profile["seed"] != SEED:
        raise ValueError("Unexpected risk boundaries or seed.")
    pools = {
        family: [spec["parameters"] for spec in search._pool(profile["families"][key])]
        for family, key in CORE.items()
    }
    for direction in HEADS:
        pools[direction] = [
            {"C": c, "medium_weight": mw, "class_weight": "balanced"}
            for c in (.296, .075, .6) for mw in (1., 1.5)
        ]
    status = optional.availability(weights, weights_sha256)
    skipped = {name: reason for name, reason in status.items() if reason}
    if weights is not None and "tabpfn" in skipped:
        raise ValueError(skipped["tabpfn"])
    pools.update({name: rows for name, rows in optional.OPTIONS.items() if not status[name]})
    sources = {str(path.relative_to(exp)): sha(path) for path in [*source_files, profile_file]}
    sources.update({f"anonymous_v5/{p.name}": sha(p) for p in Path(__file__).parent.glob("*.py")})
    return Runtime(search, package, hierarchy, pools, profile["search"], skipped,
                   sources, weights, weights_sha256)

