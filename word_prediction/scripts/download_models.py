"""Download pinned pretrained model checkpoints for offline local execution.

Usage:
    python scripts/download_models.py --profile dual_gpt2_aragpt2
"""

from __future__ import annotations

import argparse
import fnmatch
import shutil
import subprocess
import time
from pathlib import Path
from urllib.request import urlopen

from eye_assist_prediction.models.registry import PINNED_MODEL_SPECS, default_cache_root

PROFILE_SPECS: dict[str, list[str]] = {
    "dual_gpt2_aragpt2": ["gpt2", "aragpt2_base"],
    "dual_distilgpt2_aragpt2": ["distilgpt2", "aragpt2_base"],
    "qwen2_5_0_5b": ["qwen2_5_0_5b"],
}


def _download_file(url: str, dest: Path) -> None:
    curl_bin = shutil.which("curl.exe") or shutil.which("curl")
    if curl_bin:
        subprocess.run(
            [curl_bin, "-fL", "-sS", "--retry", "3", "-C", "-", "-o", str(dest), url],
            check=True,
        )
        return
    with urlopen(url, timeout=120) as resp, dest.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f)


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description="Download pinned models for offline Word Prediction")
    parser.add_argument(
        "--profile",
        choices=tuple(PROFILE_SPECS.keys()),
        default="dual_gpt2_aragpt2",
        help="Model profile to cache locally.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(default_cache_root()),
        help="Target model cache root directory.",
    )
    args = parser.parse_args()

    cache_root = Path(args.cache_dir)
    allow_patterns = (
        "*.json",
        "*.txt",
        "*.model",
        "*.tiktoken",
        "model.safetensors",
        "model.safetensors.index.json",
    )
    api = HfApi()

    for key in PROFILE_SPECS[args.profile]:
        sp = PINNED_MODEL_SPECS[key]
        slug = sp.repo_id.replace("/", "__") + f"__{sp.revision[:8]}"
        target_dir = cache_root / "shared_models" / slug
        target_dir.mkdir(parents=True, exist_ok=True)

        info = api.model_info(sp.repo_id, revision=sp.revision)
        files = [
            s.rfilename
            for s in (info.siblings or [])
            if "/" not in s.rfilename
            and any(fnmatch.fnmatch(s.rfilename, pat) for pat in allow_patterns)
        ]
        t0 = time.perf_counter()
        print(f"Downloading {sp.repo_id}@{sp.revision} ({sp.license_id}) -> {target_dir}")
        for fname in files:
            dest = target_dir / fname
            if dest.exists() and dest.stat().st_size > 0 and fname == "model.safetensors":
                print(f"  [skip cached] {fname} ({dest.stat().st_size / (1024*1024):.2f} MB)")
                continue
            url = f"https://huggingface.co/{sp.repo_id}/resolve/{sp.revision}/{fname}"
            _download_file(url, dest)
            print(f"  [ok] {fname} ({dest.stat().st_size / (1024*1024):.2f} MB)")
        print(f"Completed {sp.repo_id} in {time.perf_counter() - t0:.1f}s\n")


if __name__ == "__main__":
    main()
