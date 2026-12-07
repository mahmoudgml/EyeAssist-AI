"""Download (optional) and benchmark a single Word Prediction candidate in an isolated process.

Every pretrained checkpoint is locked to a verified commit SHA with `trust_remote_code=False`
and `use_safetensors=True`. Running in a dedicated process per candidate guarantees clean OS
memory release and accurate RSS delta + disk footprint measurements.
"""

from __future__ import annotations

import argparse
import fnmatch
import gc
import json
import os
import subprocess
import time
from dataclasses import replace
from pathlib import Path

# Disable hf_xet Rust CAS protocol on Windows (prevents 0-byte .incomplete stalls; uses standard HTTPS)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from eye_assist_prediction.core.predictor import WordPredictor
from eye_assist_prediction.evaluation.benchmark import (
    current_rss_mb,
    directory_size_mb,
    evaluate_predictor,
)
from eye_assist_prediction.models.lexical_engine import (
    BilingualLexicalEngine,
    create_lexicon_provider,
)
from eye_assist_prediction.models.neural_lm import (
    DualMonolingualCausalLM,
    HuggingFaceCausalLM,
    ModelSpec,
)

# Pinned commit SHAs verified via `inspect_hf_models.py` (all Apache-2.0, trust_remote_code=False)
PINNED_SPECS: dict[str, ModelSpec] = {
    "qwen2_5_0_5b": ModelSpec(
        repo_id="Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "qwen3_0_6b_base": ModelSpec(
        repo_id="Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "gpt2": ModelSpec(
        repo_id="openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        license_id="MIT",
        trust_remote_code=False,
    ),
    "distilgpt2": ModelSpec(
        repo_id="distilbert/distilgpt2",
        revision="2290a62682d06624634c1f46a6ad5be0f47f38aa",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
    "aragpt2_base": ModelSpec(
        repo_id="aubmindlab/aragpt2-base",
        revision="257d7289dac3605a6cd903ff71d67a52fc5d09aa",
        license_id="Apache-2.0",
        trust_remote_code=False,
    ),
}

CANDIDATE_CHOICES = (
    "B0_builtin_aac_only",
    "B0_wordfreq_plus_aac",
    "H1_qwen2_5_0_5b",
    "H2_qwen3_0_6b_base",
    "H3_dual_distilgpt2_aragpt2",
    "H4_dual_gpt2_aragpt2",
)


def _local_spec_dir(cache_root: Path, _candidate: str, spec: ModelSpec) -> Path:
    slug = spec.repo_id.replace("/", "__") + f"__{spec.revision[:8]}"
    # Reuse already-cached model folders across candidates (e.g. aragpt2-base shared by H3 & H4)
    for existing in cache_root.glob(f"*/{slug}"):
        if (existing / "model.safetensors").exists():
            return existing
    return cache_root / "shared_models" / slug


def download_only(candidate: str, cache_root: Path) -> None:
    """Download strictly config, tokenizer, and safetensors weights for a pinned SHA via curl.exe."""
    from huggingface_hub import HfApi

    allow_patterns = (
        "*.json",
        "*.txt",
        "*.model",
        "*.tiktoken",
        "model.safetensors",
        "model.safetensors.index.json",
    )
    if candidate == "H1_qwen2_5_0_5b":
        specs = [PINNED_SPECS["qwen2_5_0_5b"]]
    elif candidate == "H2_qwen3_0_6b_base":
        specs = [PINNED_SPECS["qwen3_0_6b_base"]]
    elif candidate == "H3_dual_distilgpt2_aragpt2":
        specs = [PINNED_SPECS["distilgpt2"], PINNED_SPECS["aragpt2_base"]]
    elif candidate == "H4_dual_gpt2_aragpt2":
        specs = [PINNED_SPECS["gpt2"], PINNED_SPECS["aragpt2_base"]]
    else:
        print(f"{candidate}: no neural weights required.")
        return

    api = HfApi()
    for sp in specs:
        t0 = time.perf_counter()
        target_dir = _local_spec_dir(cache_root, candidate, sp)
        target_dir.mkdir(parents=True, exist_ok=True)
        info = api.model_info(sp.repo_id, revision=sp.revision)
        files = [
            s.rfilename
            for s in (info.siblings or [])
            if "/" not in s.rfilename
            and any(fnmatch.fnmatch(s.rfilename, pat) for pat in allow_patterns)
        ]
        for fname in files:
            dest = target_dir / fname
            if dest.exists() and dest.stat().st_size > 0 and fname == "model.safetensors":
                print(f"  [{sp.repo_id}@{sp.revision[:8]}] {fname} already cached ({dest.stat().st_size / (1024*1024):.2f} MB)")
                continue
            url = f"https://huggingface.co/{sp.repo_id}/resolve/{sp.revision}/{fname}"
            subprocess.run(
                ["curl.exe", "-fL", "-sS", "--retry", "3", "-C", "-", "-o", str(dest), url],
                check=True,
            )
            print(f"  [{sp.repo_id}@{sp.revision[:8]}] {fname} ({dest.stat().st_size / (1024*1024):.2f} MB)")
        elapsed = time.perf_counter() - t0
        print(
            f"Cached {sp.repo_id}@{sp.revision[:8]} -> {target_dir} "
            f"({directory_size_mb(target_dir):.2f} MB, {elapsed:.1f}s)"
        )


def run_benchmark(
    candidate: str,
    cache_root: Path,
    dataset_path: Path,
    out_dir: Path,
    offline: bool,
    out_suffix: str = "",
) -> None:
    gc.collect()
    rss_before = current_rss_mb()
    t_load0 = time.perf_counter()

    cdir = cache_root / candidate
    disk_mb = 0.0
    neural = None
    extra_meta: dict[str, object] = {
        "candidate": candidate,
        "offline_verified": offline,
        "out_suffix": out_suffix,
    }

    if candidate == "B0_builtin_aac_only":
        lex = BilingualLexicalEngine(provider=create_lexicon_provider(prefer_wordfreq=False))
    else:
        lex = BilingualLexicalEngine(provider=create_lexicon_provider(prefer_wordfreq=True))

    if candidate == "H1_qwen2_5_0_5b":
        base_sp = PINNED_SPECS["qwen2_5_0_5b"]
        sp = replace(base_sp, local_dir=str(_local_spec_dir(cache_root, candidate, base_sp)))
        neural = HuggingFaceCausalLM(sp, cache_dir=cdir, local_files_only=offline, num_threads=6)
        disk_mb = directory_size_mb(cdir)
        extra_meta.update({"repo_id": sp.repo_id, "revision": sp.revision, "license": sp.license_id})
    elif candidate == "H2_qwen3_0_6b_base":
        base_sp = PINNED_SPECS["qwen3_0_6b_base"]
        sp = replace(base_sp, local_dir=str(_local_spec_dir(cache_root, candidate, base_sp)))
        neural = HuggingFaceCausalLM(sp, cache_dir=cdir, local_files_only=offline, num_threads=6)
        disk_mb = directory_size_mb(cdir)
        extra_meta.update({"repo_id": sp.repo_id, "revision": sp.revision, "license": sp.license_id})
    elif candidate in ("H3_dual_distilgpt2_aragpt2", "H4_dual_gpt2_aragpt2"):
        b_en = PINNED_SPECS["distilgpt2" if candidate == "H3_dual_distilgpt2_aragpt2" else "gpt2"]
        b_ar = PINNED_SPECS["aragpt2_base"]
        en_dir = _local_spec_dir(cache_root, candidate, b_en)
        ar_dir = _local_spec_dir(cache_root, candidate, b_ar)
        en_sp = replace(b_en, local_dir=str(en_dir))
        ar_sp = replace(b_ar, local_dir=str(ar_dir))
        neural = DualMonolingualCausalLM(
            en_sp, ar_sp, cache_dir=cdir, local_files_only=offline
        )
        disk_mb = round(directory_size_mb(en_dir) + directory_size_mb(ar_dir), 2)
        extra_meta.update(
            {
                "en_repo_id": en_sp.repo_id,
                "en_revision": en_sp.revision,
                "ar_repo_id": ar_sp.repo_id,
                "ar_revision": ar_sp.revision,
                "license": f"{en_sp.license_id} + {ar_sp.license_id}",
            }
        )

    load_sec = round(time.perf_counter() - t_load0, 2)
    extra_meta["cold_load_seconds"] = load_sec

    predictor = WordPredictor(lexical=lex, neural_lm=neural)
    result = evaluate_predictor(
        predictor,
        dataset_path,
        k=4,
        baseline_rss_mb=rss_before,
        disk_footprint_mb=disk_mb,
        extra_metadata=extra_meta,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = extra_meta.get("out_suffix", "")
    out_path = out_dir / f"bench_{candidate}{suffix}.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== {candidate} (load={load_sec}s, disk={disk_mb} MB) ===")
    print("Overall:", result["overall"])
    print("Latency (ms):", result["latency_ms"])
    print("Resources:", result["resources"])
    print("Personalization:", result["personalization"])
    for sl, m in result["per_slice"].items():
        print(f"  {sl:20s} R@4={m['recall_at_4']:.4f}  MRR={m['mrr_at_4']:.4f}  lat={m['mean_latency_ms']:.1f}ms")

    if neural is not None:
        neural.close()
    del predictor
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential isolated candidate benchmark runner")
    parser.add_argument("--candidate", required=True, choices=CANDIDATE_CHOICES)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Enforce local_files_only=True")
    parser.add_argument("--cache-root", default="word_prediction/.cache/hf_models")
    parser.add_argument("--dataset", default="word_prediction/data/benchmark_eval_v1.json")
    parser.add_argument("--out-dir", default="reports/word_prediction")
    parser.add_argument("--out-suffix", default="", help="Optional filename suffix (e.g. _v2) to preserve earlier runs")
    args = parser.parse_args()

    cache_root = Path(args.cache_root)
    if args.download_only:
        download_only(args.candidate, cache_root)
    else:
        run_benchmark(
            args.candidate,
            cache_root=cache_root,
            dataset_path=Path(args.dataset),
            out_dir=Path(args.out_dir),
            offline=args.offline,
            out_suffix=args.out_suffix,
        )


if __name__ == "__main__":
    main()
