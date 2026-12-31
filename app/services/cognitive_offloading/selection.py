"""Application-local Component 1 selection, shared by assessment and framework status."""
import os
from pathlib import Path

from flask import Flask, abort, current_app, has_app_context, request

from .model_service import CognitiveOffloadingModelService, model_service


def configure_component1(app: Flask, config_name: str | None, version: str | None,
                         package: Path | None, test_adapter, *, research: bool) -> None:
    if not isinstance(research, bool):
        raise ValueError("The research profile requires an explicit boolean.")
    if version is None:
        version = "v5" if research else "v4"
    if version not in ("v4", "v5"):
        raise ValueError("Unknown Component 1 model version.")
    if research or version == "v5":
        if config_name != "development" or os.environ.get("FLASK_ENV", "development").lower() != "development":
            raise RuntimeError("The research profile requires explicit local development.")
        if test_adapter is not None:
            raise ValueError("Research mode cannot use a test adapter.")
        app.config.update(RESEARCH_PROFILE=True, DEBUG=False, TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"])
        app.before_request(_require_local_research)
    if version == "v4":
        if package is not None:
            raise ValueError("V4 does not accept a V5 package.")
        if test_adapter is not None:
            if config_name != "testing":
                raise ValueError("The Component 1 test adapter requires explicit testing configuration.")
            app.extensions["component1_test_service"] = CognitiveOffloadingModelService.for_test_adapter(test_adapter)
        return

    if research and package is None:
        directory = os.environ.get("COMPONENT1_V5_PACKAGE")
        if directory:
            package = Path(directory)
    if package is None:
        raise ValueError("V5 requires --component1-package or, with --research, COMPONENT1_V5_PACKAGE.")
    app.extensions["component1_v5_service"] = CognitiveOffloadingModelService.for_v5_demo(
        Path(package).expanduser()
    )


def _require_local_research():
    """Prevent accidental remote, proxied or cross-origin use of the research server."""
    if (current_app.debug or request.remote_addr not in {"127.0.0.1", "::1"}
            or "Forwarded" in request.headers or "X-Real-IP" in request.headers
            or any(k.lower().startswith("x-forwarded-") for k in request.headers.keys())):
        abort(403)
    if request.method not in {"GET", "HEAD", "OPTIONS"}:
        if (request.headers.get("Sec-Fetch-Site") not in {None, "same-origin", "none"}
                or request.origin not in {None, request.host_url.rstrip("/")}):
            abort(403)


def active_model_service() -> CognitiveOffloadingModelService:
    """Never alter the process-wide V4 instance when selecting an application override."""
    if has_app_context():
        if current_app.testing:
            return current_app.extensions.get("component1_test_service", model_service)
        return current_app.extensions.get("component1_v5_service", model_service)
    return model_service
