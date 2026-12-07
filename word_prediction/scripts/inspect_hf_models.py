"""Query exact Hugging Face commit SHAs, file sizes, and download JAIS remote .py files for static security review (NO execution)."""

from __future__ import annotations

import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPOS = [
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen3-0.6B-Base",
    "inceptionai/jais-family-590m",
    "distilbert/distilgpt2",
    "aubmindlab/aragpt2-base",
]


def main() -> None:
    api = HfApi()
    audit_dir = Path("word_prediction/.cache/jais_code_audit")
    audit_dir.mkdir(parents=True, exist_ok=True)
    summary = {}

    for repo_id in REPOS:
        try:
            info = api.model_info(repo_id, files_metadata=True)
            siblings = info.siblings or []
            total_bytes = sum((s.size or 0) for s in siblings if not s.rfilename.endswith((".msgpack", ".h5", ".ot")))
            py_files = [s.rfilename for s in siblings if s.rfilename.endswith(".py")]
            weight_files = [
                (s.rfilename, round((s.size or 0) / (1024 * 1024), 2))
                for s in siblings
                if s.rfilename.endswith((".safetensors", ".bin"))
            ]
            summary[repo_id] = {
                "sha": info.sha,
                "gated": info.gated,
                "py_files": py_files,
                "weight_files_mb": weight_files,
                "approx_repo_mb": round(total_bytes / (1024 * 1024), 2),
            }
            print(f"{repo_id}: sha={info.sha} | gated={info.gated} | py_files={py_files} | weights={weight_files}")

            if repo_id == "inceptionai/jais-family-590m":
                for fname in py_files + ["config.json", "tokenizer_config.json"]:
                    if any(s.rfilename == fname for s in siblings):
                        local_p = hf_hub_download(
                            repo_id=repo_id,
                            filename=fname,
                            revision=info.sha,
                            local_dir=str(audit_dir),
                        )
                        print(f"  Downloaded for static audit: {local_p}")
        except Exception as exc:
            summary[repo_id] = {"error": str(exc)}
            print(f"{repo_id}: ERROR -> {exc}")

    out_file = audit_dir / "repo_manifest.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved manifest to {out_file}")


if __name__ == "__main__":
    main()
