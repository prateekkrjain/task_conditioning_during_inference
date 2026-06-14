#!/usr/bin/env python3
"""Prepare a balanced Super-NaturalInstructions evaluation dataset."""

from __future__ import annotations

import argparse
import logging
from collections import Counter, defaultdict
from dataclasses import asdict
from typing import Any

from datasets import load_dataset

from .experiment import (
    DEFAULT_CATEGORY_METADATA,
    PreparationConfig,
    as_references,
    as_text,
    expected_categories,
    load_category_metadata,
    repository_path,
    resolve_hf_token,
    stable_id,
    validate_prepared_examples,
    write_json,
)

LOGGER = logging.getLogger("prepare_data")


def parse_args() -> PreparationConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default="Muennighoff/natural-instructions")
    parser.add_argument("--dataset-split", default="test")
    parser.add_argument("--category-metadata", default=DEFAULT_CATEGORY_METADATA)
    parser.add_argument("--samples-per-category", type=int, default=50)
    parser.add_argument(
        "--max-samples-per-task",
        type=int,
        default=50,
        help="Maximum examples contributed by one source task to one category.",
    )
    parser.add_argument("--max-input-chars", type=int, default=24_000)
    parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--hf-token-file",
        default="credentials/hf_token",
        help="Git-ignored file containing one Hugging Face token.",
    )
    parser.add_argument(
        "--output-file",
        default="data/prepared_examples.json",
        help="Prepared dataset written independently of model generations.",
    )
    parser.add_argument(
        "--manifest-file",
        default="data/preparation_manifest.json",
        help="Preparation configuration and category counts.",
    )
    return PreparationConfig(**vars(parser.parse_args()))


def prepare_examples(config: PreparationConfig) -> list[dict[str, Any]]:
    """Stream, filter, deduplicate, and balance the official test tasks."""
    metadata = load_category_metadata(config.category_metadata)
    categories = expected_categories(config.category_metadata)
    stream = load_dataset(
        config.dataset_name,
        split=config.dataset_split,
        streaming=True,
        token=resolve_hf_token(config.hf_token_file),
    ).shuffle(seed=config.seed, buffer_size=config.shuffle_buffer_size)

    selected: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_task_category: Counter[tuple[str, str]] = Counter()
    seen_examples: set[str] = set()
    target = config.samples_per_category * len(categories)

    for raw in stream:
        task_name = as_text(raw.get("task_name"))
        definition = as_text(raw.get("definition"))
        input_text = as_text(raw.get("inputs", raw.get("input")))
        references = as_references(raw.get("targets", raw.get("output")))
        example_id = stable_id(raw)

        if example_id in seen_examples:
            continue
        if not input_text or not references or not definition:
            continue
        if len(input_text) > config.max_input_chars:
            continue

        candidates = [
            category
            for category in metadata.get(task_name, {}).get("categories", [])
            if len(selected[category]) < config.samples_per_category
            and per_task_category[(task_name, category)] < config.max_samples_per_task
        ]
        if not candidates:
            continue

        # Fill the category with the largest remaining deficit first.
        category = max(
            candidates,
            key=lambda item: (config.samples_per_category - len(selected[item]), item),
        )
        selected[category].append(
            {
                "example_id": example_id,
                "task_category": category,
                "task_name": task_name,
                "definition": definition,
                "input": input_text,
                "references": references,
            }
        )
        per_task_category[(task_name, category)] += 1
        seen_examples.add(example_id)

        if sum(map(len, selected.values())) == target:
            break

    examples = [example for category in categories for example in selected[category]]
    validate_prepared_examples(
        examples,
        config.category_metadata,
        config.samples_per_category,
    )
    return examples


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = parse_args()
    examples = prepare_examples(config)

    output_path = repository_path(config.output_file)
    write_json(output_path, examples)

    counts = Counter(example["task_category"] for example in examples)
    manifest = {
        "preparation_config": asdict(config),
        "example_count": len(examples),
        "category_count": len(counts),
        "category_counts": dict(sorted(counts.items())),
    }
    write_json(repository_path(config.manifest_file), manifest)

    LOGGER.info(
        "Saved %d examples to %s (%d per category)",
        len(examples),
        output_path,
        config.samples_per_category,
    )


if __name__ == "__main__":
    main()
