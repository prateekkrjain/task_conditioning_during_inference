#!/usr/bin/env python3
"""Generate four prompt variants, evaluate them, and log results to MLflow."""

from __future__ import annotations

import argparse
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .experiment import (
    DEFAULT_CATEGORY_METADATA,
    STRATEGIES,
    GenerationConfig,
    HuggingFaceClient,
    OllamaClient,
    aggregate_metrics,
    as_text,
    build_messages,
    effective_generation_options,
    improvement_report,
    log_to_mlflow,
    model_run_directory,
    repository_path,
    score_prediction,
    scope_summary,
    validate_prepared_examples,
    write_json,
)

LOGGER = logging.getLogger("generate_and_evaluate")


def parse_args() -> GenerationConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hf", "ollama"), default="hf")
    parser.add_argument("--model", default=None)
    parser.add_argument("--prepared-data", default="data/prepared_examples.json")
    parser.add_argument("--category-metadata", default=DEFAULT_CATEGORY_METADATA)
    parser.add_argument("--samples-per-category", type=int, default=50)
    parser.add_argument("--hf-token-file", default="credentials/hf_token")
    parser.add_argument("--hf-base-url", default="https://router.huggingface.co/v1")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--context-length", type=int, default=8_192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--experiment-name", default="task-conditioning-qwen")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    args = parser.parse_args()

    if args.model is None:
        args.model = (
            "Qwen/Qwen3-4B-Instruct-2507:nscale"
            if args.backend == "hf"
            else "qwen3:4b"
        )
    return GenerationConfig(**vars(args))


def run_predictions(
    config: GenerationConfig,
    examples: list[dict[str, Any]],
    client: OllamaClient | HuggingFaceClient,
    path: Path,
) -> pd.DataFrame:
    """Generate missing example/strategy pairs and checkpoint every response."""
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    allowed = {
        (example["example_id"], strategy)
        for example in examples
        for strategy in STRATEGIES
    }
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row["example_id"], row["strategy"])
            if key in allowed:
                completed[key] = row
        LOGGER.info("Resuming with %d completed predictions", len(completed))

    pending = [
        (example, strategy)
        for example in examples
        for strategy in STRATEGIES
        if (example["example_id"], strategy) not in completed
    ]
    total = len(examples) * len(STRATEGIES)

    def predict(example: dict[str, Any], strategy: str) -> dict[str, Any]:
        response = client.generate(build_messages(strategy, example))
        prediction = as_text(response.get("message", {}).get("content"))
        token_count = int(response.get("eval_count", 0) or 0)
        generation_seconds = float(response.get("eval_duration", 0) or 0) / 1e9
        return {
            **example,
            "strategy": strategy,
            "prediction": prediction,
            **score_prediction(prediction, example["references"]),
            "client_latency_seconds": response["client_latency_seconds"],
            "server_duration_seconds": float(
                response.get("total_duration", 0) or 0
            )
            / 1e9,
            "load_duration_seconds": float(
                response.get("load_duration", 0) or 0
            )
            / 1e9,
            "prompt_tokens": int(response.get("prompt_eval_count", 0) or 0),
            "completion_tokens": token_count,
            "tokens_per_second": (
                token_count / generation_seconds if generation_seconds else math.nan
            ),
            "done_reason": response.get("done_reason", ""),
        }

    workers = config.workers if config.backend == "hf" else 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(predict, example, strategy): (example, strategy)
                for example, strategy in pending
            }
            for future in as_completed(futures):
                example, strategy = futures[future]
                row = future.result()
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                completed[(example["example_id"], strategy)] = row
                LOGGER.info(
                    "Completed %d/%d: %s / %s",
                    len(completed),
                    total,
                    example["example_id"],
                    strategy,
                )

    return pd.DataFrame(completed.values())


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = parse_args()
    prepared_path = repository_path(config.prepared_data)
    examples = json.loads(prepared_path.read_text(encoding="utf-8"))
    validate_prepared_examples(
        examples,
        config.category_metadata,
        config.samples_per_category,
    )

    client = (
        HuggingFaceClient(config)
        if config.backend == "hf"
        else OllamaClient(config)
    )
    metadata = client.model_metadata()
    output_dir = model_run_directory(config, metadata["digest"])
    output_dir.mkdir(parents=True, exist_ok=True)

    write_json(output_dir / "generation_config.json", asdict(config))
    write_json(output_dir / "model_metadata.json", metadata)
    write_json(
        output_dir / "generation_options.json",
        effective_generation_options(config),
    )

    client.warmup()
    results = run_predictions(
        config,
        examples,
        client,
        output_dir / "generated_predictions.jsonl",
    )
    metrics = aggregate_metrics(results)
    improvements = improvement_report(results)
    scopes = scope_summary(metrics)

    metrics.to_csv(output_dir / "metrics_by_category.csv", index=False)
    improvements.to_csv(output_dir / "paired_improvements.csv", index=False)
    scopes.to_csv(output_dir / "scope_summary.csv", index=False)

    run_id = log_to_mlflow(config, metadata, output_dir, metrics, scopes)
    print("\nScope summary:\n")
    print(scopes.to_string(index=False))
    print(f"\nMLflow run: {run_id}")
    print(f"Generated data and reports: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
