"""Shared configuration, model clients, metrics, and MLflow utilities."""

from __future__ import annotations

import hashlib
import json
import re
import string
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import sacrebleu
from rouge_score import rouge_scorer

PROTOCOL_VERSION = "qwen3-staged-categories-v2"
DEFAULT_CATEGORY_METADATA = str(Path(__file__).resolve().parent / "resources" / "official_test_task_metadata.json")
STRATEGIES = (
    "input_only",
    "task_name_input",
    "task_definition_input",
    "wrong_task_input",
)
KEY_CATEGORIES = (
    "Textual Entailment",
    "Question Rewriting",
    "Grammar Error Correction",
    "Data to Text",
)
QWEN3_GENERATION_OPTIONS = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
}
HF_GENERATION_OPTIONS = {
    "temperature": QWEN3_GENERATION_OPTIONS["temperature"],
    "top_p": QWEN3_GENERATION_OPTIONS["top_p"],
}
ROUGE_SCORER = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


@dataclass(frozen=True)
class PreparationConfig:
    dataset_name: str
    dataset_split: str
    category_metadata: str
    samples_per_category: int
    max_samples_per_task: int
    max_input_chars: int
    shuffle_buffer_size: int
    seed: int
    hf_token_file: str
    output_file: str
    manifest_file: str


@dataclass(frozen=True)
class GenerationConfig:
    backend: str
    model: str
    prepared_data: str
    category_metadata: str
    samples_per_category: int
    hf_token_file: str
    hf_base_url: str
    ollama_url: str
    max_new_tokens: int
    context_length: int
    seed: int
    timeout_seconds: int
    workers: int
    results_dir: str
    experiment_name: str
    tracking_uri: str


def repository_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate
    return Path.cwd() / candidate


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def load_category_metadata(path: str) -> dict[str, dict[str, Any]]:
    metadata_path = repository_path(path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Task metadata not found: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def expected_categories(metadata_path: str) -> list[str]:
    metadata = load_category_metadata(metadata_path)
    return sorted(
        {
            category
            for task in metadata.values()
            for category in task.get("categories", [])
        }
    )


def validate_prepared_examples(
    examples: list[dict[str, Any]],
    metadata_path: str,
    samples_per_category: int,
) -> None:
    """Validate uniqueness and exact category quotas before generation."""
    categories = expected_categories(metadata_path)
    ids = [example.get("example_id") for example in examples]
    if None in ids or len(ids) != len(set(ids)):
        raise RuntimeError("Prepared example IDs must be present and unique.")

    counts = Counter(example.get("task_category") for example in examples)
    unexpected = sorted(category for category in counts if category not in categories)
    incorrect = {
        category: counts[category]
        for category in categories
        if counts[category] != samples_per_category
    }
    if unexpected or incorrect:
        raise RuntimeError(
            "Prepared data is not balanced. "
            f"Expected {samples_per_category} per category; "
            f"incorrect={incorrect}, unexpected={unexpected}"
        )


def as_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(item) for item in value if item is not None).strip()
    return str(value or "").strip()


def as_references(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value or "").strip()
    return [text] if text else []


def stable_id(row: dict[str, Any]) -> str:
    """Create a stable ID even when source IDs repeat across tasks or inputs."""
    material = "{}\n{}\n{}".format(
        row.get("task_name", "unknown"),
        row.get("id", ""),
        row.get("inputs", row.get("input", "")),
    )
    return hashlib.sha256(material.encode()).hexdigest()[:20]


def resolve_hf_token(token_file: str) -> str:
    """Read the Hugging Face token from the required git-ignored file."""
    token_path = repository_path(token_file)
    if not token_path.is_file():
        raise FileNotFoundError(
            f"Hugging Face token file not found: {token_path}. "
            "Copy credentials/hf_token.example to credentials/hf_token "
            "and replace the placeholder."
        )
    token = token_path.read_text(encoding="utf-8").strip()
    if not token.startswith("hf_") or "replace_with" in token:
        raise RuntimeError(
            f"Invalid Hugging Face token in {token_path}; expected an hf_ token."
        )
    return token


def build_messages(strategy: str, example: dict[str, Any]) -> list[dict[str, str]]:
    """Build role-based messages; the backend applies Qwen's chat template."""
    system = "Return only the final answer. Do not explain your reasoning."
    input_text = example["input"]

    if strategy == "input_only":
        user = input_text
    elif strategy == "task_name_input":
        user = f"Task: {example['task_category']}\n\nInput:\n{input_text}"
    elif strategy == "task_definition_input":
        user = (
            f"Task: {example['task_category']}\n\n"
            f"Task definition:\n{example['definition']}\n\n"
            f"Input:\n{input_text}"
        )
    elif strategy == "wrong_task_input":
        user = f"Task: poetry writing\n\nInput:\n{input_text}"
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def effective_generation_options(config: GenerationConfig) -> dict[str, float]:
    return (
        HF_GENERATION_OPTIONS
        if config.backend == "hf"
        else QWEN3_GENERATION_OPTIONS
    )


class OllamaClient:
    """Local Qwen3 client using Ollama's model-provided chat template."""

    def __init__(self, config: GenerationConfig) -> None:
        self.config = config
        self.session = requests.Session()
        self.base_url = config.ollama_url.rstrip("/")

    def model_metadata(self) -> dict[str, Any]:
        response = self.session.get(
            f"{self.base_url}/api/tags",
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        models = response.json().get("models", [])
        model = next(
            (
                item
                for item in models
                if self.config.model in {item.get("name"), item.get("model")}
            ),
            None,
        )
        if model is None:
            available = [item.get("name") for item in models]
            raise RuntimeError(
                f"Model {self.config.model!r} is not installed. "
                f"Available models: {available}"
            )

        response = self.session.post(
            f"{self.base_url}/api/show",
            json={"model": self.config.model},
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        profile = response.json()
        details = profile.get("details", {})
        family = str(details.get("family", "")).lower()
        template = str(profile.get("template", "")).strip()
        if "qwen3" not in family or not template:
            raise RuntimeError(
                "Use an official Qwen3 Ollama model with its chat template."
            )

        return {
            **model,
            "details": details,
            "capabilities": profile.get("capabilities", []),
            "template": template,
            "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        }

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": -1,
            "options": {
                "seed": self.config.seed,
                "num_ctx": self.config.context_length,
                "num_predict": self.config.max_new_tokens,
                **QWEN3_GENERATION_OPTIONS,
            },
        }
        started = time.perf_counter()
        response = self.session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.config.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        data["client_latency_seconds"] = time.perf_counter() - started
        return data

    def warmup(self) -> None:
        self.generate([{"role": "user", "content": "Reply with OK."}])


class HuggingFaceClient:
    """Hosted Qwen3 client through Hugging Face's OpenAI-compatible router."""

    def __init__(self, config: GenerationConfig) -> None:
        from openai import OpenAI

        if not config.model.startswith("Qwen/Qwen3-") or "Instruct" not in config.model:
            raise RuntimeError(
                "The Hugging Face backend requires an official Qwen3 Instruct model."
            )
        self.config = config
        self.client = OpenAI(
            base_url=config.hf_base_url,
            api_key=resolve_hf_token(config.hf_token_file),
        )

    def model_metadata(self) -> dict[str, Any]:
        template = "provider-managed OpenAI-compatible chat template"
        return {
            "name": self.config.model,
            "model": self.config.model,
            "digest": f"hf-router:{self.config.model}",
            "details": {
                "family": "qwen3",
                "parameter_size": "4B",
                "quantization_level": "provider-managed",
            },
            "template": template,
            "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        }

    def generate(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        started = time.perf_counter()
        completion = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=HF_GENERATION_OPTIONS["temperature"],
            top_p=HF_GENERATION_OPTIONS["top_p"],
            max_tokens=self.config.max_new_tokens,
            timeout=self.config.timeout_seconds,
        )
        latency = time.perf_counter() - started
        usage = completion.usage
        return {
            "message": {"content": completion.choices[0].message.content or ""},
            "client_latency_seconds": latency,
            "total_duration": int(latency * 1e9),
            "load_duration": 0,
            "prompt_eval_count": getattr(usage, "prompt_tokens", 0) if usage else 0,
            "eval_count": getattr(usage, "completion_tokens", 0) if usage else 0,
            "eval_duration": int(latency * 1e9),
            "done_reason": completion.choices[0].finish_reason or "",
        }

    def warmup(self) -> None:
        return None


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(char for char in text if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, reference: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(reference).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def score_prediction(prediction: str, references: list[str]) -> dict[str, float]:
    return {
        "exact_match": max(float(prediction.strip() == ref.strip()) for ref in references),
        "normalized_exact_match": max(
            float(normalize_answer(prediction) == normalize_answer(ref))
            for ref in references
        ),
        "token_f1": max(token_f1(prediction, ref) for ref in references),
        "rouge_l": max(
            ROUGE_SCORER.score(ref, prediction)["rougeL"].fmeasure
            for ref in references
        ),
    }


def aggregate_metrics(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate quality and runtime metrics by strategy and category."""
    metric_columns = [
        "exact_match",
        "normalized_exact_match",
        "token_f1",
        "rouge_l",
        "client_latency_seconds",
        "server_duration_seconds",
        "prompt_tokens",
        "completion_tokens",
        "tokens_per_second",
    ]
    groups = list(results.groupby(["strategy", "task_category"]))
    groups.extend(
        ((strategy, "overall"), subset)
        for strategy, subset in results.groupby("strategy")
    )

    rows: list[dict[str, Any]] = []
    for (strategy, category), subset in groups:
        row = {
            "strategy": strategy,
            "task_category": category,
            "count": len(subset),
        }
        row.update(
            {column: float(subset[column].mean()) for column in metric_columns}
        )
        if category == "overall":
            references = [items[0] for items in subset["references"]]
            predictions = subset["prediction"].tolist()
            row["bleu"] = sacrebleu.corpus_bleu(predictions, [references]).score
            row["chrf"] = sacrebleu.corpus_chrf(predictions, [references]).score
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["task_category", "strategy"])


def improvement_report(results: pd.DataFrame) -> pd.DataFrame:
    """Calculate paired changes from input-only on identical examples."""
    metric_names = ("normalized_exact_match", "token_f1", "rouge_l")
    rows: list[dict[str, Any]] = []

    for category, subset in results.groupby("task_category"):
        baseline = subset[subset["strategy"] == "input_only"].set_index("example_id")
        for strategy in STRATEGIES[1:]:
            candidate = subset[subset["strategy"] == strategy].set_index("example_id")
            shared = baseline.index.intersection(candidate.index)
            if shared.empty:
                continue

            row: dict[str, Any] = {
                "task_category": category,
                "strategy": strategy,
                "examples": len(shared),
            }
            for metric in metric_names:
                delta = candidate.loc[shared, metric] - baseline.loc[shared, metric]
                row[f"{metric}_baseline"] = float(
                    baseline.loc[shared, metric].mean()
                )
                row[f"{metric}_strategy"] = float(
                    candidate.loc[shared, metric].mean()
                )
                row[f"{metric}_delta"] = float(delta.mean())
                row[f"{metric}_wins"] = int((delta > 0).sum())
                row[f"{metric}_ties"] = int((delta == 0).sum())
                row[f"{metric}_losses"] = int((delta < 0).sum())
            rows.append(row)

    return pd.DataFrame(rows).sort_values(["task_category", "strategy"])


def scope_summary(metrics: pd.DataFrame) -> pd.DataFrame:
    """Summarize micro overall, four diagnostic categories, and all categories."""
    category_rows = metrics[metrics["task_category"] != "overall"]
    quality_metrics = ("normalized_exact_match", "token_f1", "rouge_l")
    rows: list[dict[str, Any]] = []

    for strategy in STRATEGIES:
        overall = metrics[
            (metrics["strategy"] == strategy)
            & (metrics["task_category"] == "overall")
        ].iloc[0]
        strategy_categories = category_rows[category_rows["strategy"] == strategy]
        key_four = strategy_categories[
            strategy_categories["task_category"].isin(KEY_CATEGORIES)
        ]

        for scope, source in (
            ("overall_micro", overall),
            ("key_4_macro", key_four),
            ("all_12_macro", strategy_categories),
        ):
            row = {"strategy": strategy, "scope": scope}
            if scope == "overall_micro":
                row["category_count"] = len(strategy_categories)
                row["example_count"] = int(source["count"])
                for metric in quality_metrics:
                    row[metric] = float(source[metric])
            else:
                row["category_count"] = len(source)
                row["example_count"] = int(source["count"].sum())
                for metric in quality_metrics:
                    row[metric] = float(source[metric].mean())
            rows.append(row)

    return pd.DataFrame(rows).sort_values(["scope", "strategy"])




def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_run_directory(config: GenerationConfig, model_digest: str) -> Path:
    prepared_path = repository_path(config.prepared_data)
    identity = {
        **asdict(config),
        "prepared_data_sha256": file_sha256(prepared_path),
        "model_digest": model_digest,
        "protocol_version": PROTOCOL_VERSION,
        "generation_options": effective_generation_options(config),
    }
    for excluded in ("results_dir", "tracking_uri", "experiment_name"):
        identity.pop(excluded, None)

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()[:10]
    model_name = re.sub(r"[^a-zA-Z0-9_.-]+", "-", config.model).strip("-")
    return repository_path(config.results_dir) / f"{model_name}-{digest}"


def log_to_mlflow(
    config: GenerationConfig,
    metadata: dict[str, Any],
    output_dir: Path,
    metrics: pd.DataFrame,
    scopes: pd.DataFrame,
) -> str:
    """Log one parent run and four strategy runs with three analysis scopes."""
    import mlflow

    mlflow.set_tracking_uri(config.tracking_uri)
    mlflow.set_experiment(config.experiment_name)

    with mlflow.start_run(run_name=f"{config.model}-task-conditioning") as parent:
        mlflow.log_params({**asdict(config), "strategies": ",".join(STRATEGIES)})
        mlflow.log_param("protocol_version", PROTOCOL_VERSION)
        mlflow.log_param("key_categories", ",".join(KEY_CATEGORIES))
        mlflow.log_params(
            {
                f"generation.{key}": value
                for key, value in effective_generation_options(config).items()
            }
        )
        details = metadata.get("details", {})
        mlflow.set_tags(
            {
                "model.digest": metadata.get("digest", "unknown"),
                "model.quantization": details.get("quantization_level", "unknown"),
                "model.parameter_size": details.get("parameter_size", "unknown"),
                "model.chat_template_sha256": metadata["template_sha256"],
                "model.thinking": "disabled",
                "dataset.prepared_file": config.prepared_data,
                "dataset.prepared_sha256": file_sha256(
                    repository_path(config.prepared_data)
                ),
                "inference.backend": config.backend,
            }
        )

        mlflow.log_artifacts(str(output_dir), artifact_path="results")
        prepared_path = repository_path(config.prepared_data)
        mlflow.log_artifact(str(prepared_path), artifact_path="prepared_data")
        manifest_path = prepared_path.with_name("preparation_manifest.json")
        if manifest_path.is_file():
            mlflow.log_artifact(str(manifest_path), artifact_path="prepared_data")

        for strategy in STRATEGIES:
            with mlflow.start_run(run_name=strategy, nested=True):
                mlflow.log_param("prompt_strategy", strategy)

                strategy_scopes = scopes[scopes["strategy"] == strategy]
                for _, row in strategy_scopes.iterrows():
                    for metric in (
                        "normalized_exact_match",
                        "token_f1",
                        "rouge_l",
                    ):
                        mlflow.log_metric(
                            f"{row['scope']}.{metric}",
                            float(row[metric]),
                        )

                category_rows = metrics[
                    (metrics["strategy"] == strategy)
                    & (metrics["task_category"] != "overall")
                ]
                for _, row in category_rows.iterrows():
                    for metric in (
                        "normalized_exact_match",
                        "token_f1",
                        "rouge_l",
                    ):
                        mlflow.log_metric(
                            f"category.{row['task_category']}.{metric}",
                            float(row[metric]),
                        )

        return parent.info.run_id
