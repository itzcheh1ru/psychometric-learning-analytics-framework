"""Private local assets for the existing central research profile only."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import pickle

from flask import current_app, has_app_context


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "component4_trained_pipeline.pkl",
    "brain_only_immediate_recall_model.pkl", "genai_assisted_immediate_recall_model.pkl",
    "brain_delayed_recall_model.pkl", "genai_delayed_recall_model.pkl",
)
METADATA = (
    "component4_model_metrics.json", "component4_feature_importance.json",
    "immediate_recall_feature_sets.json", "delayed_recall_feature_sets.json",
    "immediate_recall_model_metrics.json", "delayed_recall_model_metrics.json",
)
WEEKLY = "component3_weekly_features.csv"
WEEKLY_COLUMNS = {
    "participant_reference", "study_week", "ai_study_hours", "independent_study_hours",
    "ai_sessions", "learning_activity", "workload_pressure", "study_methods",
    "perceived_productivity", "prompt_count", "prompt_purpose", "prompt_detail",
    "ai_study_share", "independent_study_share", "study_pattern_shift",
}


@dataclass(frozen=True)
class ResearchResources:
    models: dict
    weekly: object


def active_resources() -> ResearchResources | None:
    return current_app.extensions.get("research_resources") if has_app_context() else None


def _checked(path, expected, maximum):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError(f"Missing or linked resource: {path.name}")
    with path.open("rb") as stream:
        payload = stream.read(maximum + 1)
    if len(payload) > maximum or sha256(payload).hexdigest() != expected:
        raise ValueError(f"Resource integrity check failed: {path.name}")
    return payload


def _weekly_data(directory, entry):
    import pandas as pd

    if entry is None:
        # No implicit access to an unrelated local diary export in this profile.
        return pd.DataFrame()
    if (not isinstance(entry, dict) or set(entry) != {"sha256", "scope", "approval_reference"}
            or entry["scope"] != "consented_deidentified_weekly_aggregates"
            or not isinstance(entry["approval_reference"], str)
            or not entry["approval_reference"].strip()):
        raise ValueError("Component 3 requires documented consent and aggregate analysis scope.")
    raw = _checked(directory / WEEKLY, entry["sha256"], 32 * 1024 * 1024)
    return _parse_weekly(raw)


def _parse_weekly(raw):
    """Accept only coded categories used by the shared aggregate endpoints."""
    import pandas as pd
    from app.services.longitudinal import schemas

    categories = {
        "learning_activity": schemas.LEARNING_ACTIVITIES,
        "workload_pressure": schemas.WORKLOAD_PRESSURES,
        "perceived_productivity": schemas.PRODUCTIVITY_RATINGS,
        "study_methods": schemas.STUDY_METHODS,
        "prompt_purpose": schemas.PROMPT_PURPOSES,
        "other_prompt_purposes": schemas.PROMPT_PURPOSES,
    }
    try:
        frame = pd.read_csv(BytesIO(raw), dtype={"participant_reference": "string"})
        if frame.empty or set(frame.columns) - {"other_prompt_purposes"} != WEEKLY_COLUMNS:
            raise ValueError
        refs = frame["participant_reference"]
        if (not refs.str.fullmatch(schemas.PARTICIPANT_REFERENCE_PATTERN, na=False).all()
                or not frame["study_week"].isin(range(1, 7)).all()
                or frame.duplicated(["participant_reference", "study_week"]).any()):
            raise ValueError
        for column, allowed in categories.items():
            if column in frame:
                values = frame[column].dropna().astype(str)
                if column in {"study_methods", "other_prompt_purposes"}:
                    values = values.str.split(";").explode().str.strip()
                if not values.isin(allowed).all():
                    raise ValueError
        for column in WEEKLY_COLUMNS - categories.keys() - {"participant_reference"}:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
            if not frame[column].dropna().map(math.isfinite).all():
                raise ValueError
    except (ValueError, TypeError, KeyError):
        raise ValueError("Invalid de-identified weekly aggregate input.") from None
    return frame


def load_resources(directory: Path, trusted_digest: str) -> ResearchResources:
    """Only trust a manifest digest obtained separately from the resource owner."""
    if not trusted_digest:
        raise ValueError("Set J26_RESEARCH_MANIFEST_SHA256 from the trusted distribution.")
    directory = Path(directory).expanduser()
    if directory.is_symlink() or not directory.is_dir() or directory.resolve().is_relative_to(ROOT):
        raise ValueError("Team resources require a private directory outside the checkout.")
    directory = directory.resolve()
    try:
        raw = _checked(directory / "team-resources.json", trusted_digest, 16 * 1024)
        manifest = json.loads(raw)
        if (not isinstance(manifest, dict) or set(manifest) != {"scope", "component4", "component3"}
                or manifest["scope"] != "J26-DS-310/local-research-v1"
                or not isinstance(manifest["component4"], dict)
                or set(manifest["component4"]) != set(MODELS + METADATA)):
            raise ValueError("Expected a complete central research resource manifest.")
        hashes = manifest["component4"]
        for name in METADATA:
            _checked(ROOT / "models" / name, hashes[name], 1024 * 1024)
        verified = {name: _checked(directory / name, hashes[name], 32 * 1024 * 1024)
                    for name in MODELS}
        weekly = _weekly_data(directory, manifest["component3"])
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ValueError("Unable to read the private team resource bundle.") from None

    # Never deserialize an untrusted pickle. Use the verified bytes, without reopening paths.
    try:
        models = {name: pickle.loads(payload) for name, payload in verified.items()}
        bundle = models["component4_trained_pipeline.pkl"]
        if not {"scaler", "rf_classifier", "rf_regressor"}.issubset(bundle):
            raise ValueError
        if not all(callable(getattr(models[name], "predict", None)) for name in MODELS[1:]):
            raise ValueError
    except Exception:
        raise ValueError("Incompatible Component 4 resource package.") from None
    return ResearchResources(models, weekly)
