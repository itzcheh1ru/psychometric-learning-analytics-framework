"""Explicit local PP2 demonstration. The normal Flask and WSGI entry points never import this."""
import argparse
import os
from pathlib import Path

from flask import abort, request
from werkzeug.serving import run_simple

from app import create_app
from app.services.cognitive_offloading import CognitiveOffloadingModelService


def create_demo_app(package_dir: Path):
    if os.environ.get("FLASK_ENV", "development").lower() not in {"development", "testing"}:
        raise RuntimeError("The Component 1 V5 demonstration is restricted to local development.")
    service = CognitiveOffloadingModelService.for_v5_demo(package_dir)
    app = create_app("development")
    app.config.update(DEBUG=False, TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"])
    app.extensions["component1_v5_demo"] = service

    @app.before_request
    def local_only():
        if (request.remote_addr not in {"127.0.0.1", "::1"}
                or "Forwarded" in request.headers or "X-Forwarded-For" in request.headers
                or (request.headers.get("Sec-Fetch-Site") == "cross-site" and request.method == "POST")):
            abort(403)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path, help="Verified private V5 run-001 directory")
    parser.add_argument("--port", type=int, default=5057)
    args = parser.parse_args()
    demo = create_demo_app(args.package.expanduser())
    print(f"V5 research demo only — http://127.0.0.1:{args.port}/component1/", flush=True)
    run_simple("127.0.0.1", args.port, demo, threaded=True, use_debugger=False, use_reloader=False)
