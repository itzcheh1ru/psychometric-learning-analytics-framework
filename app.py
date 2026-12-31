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
    parser.add_argument("--component1-model", choices=("v4", "v5"), default="v4")
    parser.add_argument("--component1-package", type=Path, help="Verified private V5 package directory")
    args = parser.parse_args()
    if (args.component1_model == "v5") != (args.component1_package is not None):
        parser.error("Use --component1-model v5 and --component1-package together.")
    server = create_app(
        os.environ.get("FLASK_ENV", "development").lower(),
        component1_model=args.component1_model,
        component1_package=args.component1_package,
    )
    server.run(host="127.0.0.1", port=args.port, debug=server.debug,
               use_reloader=server.debug, use_debugger=server.debug)


if __name__ == "__main__":
    main()
else:
    app = create_app()
