"""
app.py – Application entry point for the
Psychometric Learning Analytics Framework (J26-DS-310).

Run locally with:
    python app.py
Or with Flask CLI:
    flask --app app run --debug
"""

import argparse
import os
from pathlib import Path

from app import create_app


def main():
    parser = argparse.ArgumentParser(description="Run the four-component research framework locally.")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--research", action="store_true",
                        help="Local research profile with verified V5 by default, no debugger or proxy")
    parser.add_argument("--component1-model", choices=("v4", "v5"),
                        help="Override the profile default (v5 in research, v4 otherwise)")
    parser.add_argument("--component1-package", type=Path,
                        help="Verified V5 package directory, overrides COMPONENT1_V5_PACKAGE in research")
    parser.add_argument("--research-resources", type=Path,
                        help="Private team resource directory for the local --research profile")
    args = parser.parse_args()
    try:
        server = create_app(
            os.environ.get("FLASK_ENV", "development").lower(),
            research=args.research,
            component1_model=args.component1_model,
            component1_package=args.component1_package,
            research_resources=args.research_resources,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    server.run(host="127.0.0.1", port=args.port, debug=server.debug,
               use_reloader=server.debug, use_debugger=server.debug)


if __name__ == "__main__":
    main()
else:
    app = create_app()
