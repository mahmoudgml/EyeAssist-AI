"""Launch the local EyeAssist Phase 2 Word Prediction FastAPI server."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EyeAssist Word Prediction FastAPI Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for LAN mobile testing)")
    parser.add_argument("--port", type=int, default=8000, help="Bind TCP port (default 8000)")
    parser.add_argument(
        "--profile",
        default=os.environ.get("EYE_ASSIST_PROFILE", "auto"),
        choices=("auto", "dual_gpt2_aragpt2", "dual_distilgpt2_aragpt2", "qwen2_5_0_5b", "lightweight"),
        help="Prediction model profile",
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Allow Hugging Face Hub network lookups if model is not cached locally (default: strict offline)",
    )
    args = parser.parse_args()

    os.environ["EYE_ASSIST_PROFILE"] = args.profile
    os.environ["EYE_ASSIST_OFFLINE"] = "0" if args.online else "1"

    uvicorn.run(
        "eye_assist_prediction.api.app:app",
        host=args.host,
        port=args.port,
        reload=False,
    )


if __name__ == "__main__":
    main()
