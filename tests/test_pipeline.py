import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import pandas as pd

from task_conditioning.experiment import (
    DEFAULT_CATEGORY_METADATA,
    HF_GENERATION_OPTIONS,
    KEY_CATEGORIES,
    QWEN3_GENERATION_OPTIONS,
    GenerationConfig,
    OllamaClient,
    build_messages,
    improvement_report,
    normalize_answer,
    resolve_hf_token,
    scope_summary,
    stable_id,
    token_f1,
)


EXAMPLE = {
    "task_name": "task123_demo_classification",
    "task_category": "Textual Entailment",
    "definition": "Classify whether the hypothesis follows from the premise.",
    "input": "Premise: A dog runs. Hypothesis: An animal moves.",
}


def generation_config(backend: str = "ollama") -> GenerationConfig:
    return GenerationConfig(
        backend=backend,
        model="qwen3:4b" if backend == "ollama" else "Qwen/Qwen3-4B-Instruct-2507:nscale",
        prepared_data="data/prepared_examples.json",
        category_metadata=DEFAULT_CATEGORY_METADATA,
        samples_per_category=50,
        hf_token_file="credentials/hf_token",
        hf_base_url="https://router.huggingface.co/v1",
        ollama_url="http://localhost:11434",
        max_new_tokens=128,
        context_length=8192,
        seed=42,
        timeout_seconds=600,
        workers=4,
        results_dir="results",
        experiment_name="test",
        tracking_uri="sqlite:///test.db",
    )


class PipelineTest(unittest.TestCase):
    def test_packaged_metadata_exists(self):
        self.assertTrue(Path(DEFAULT_CATEGORY_METADATA).is_file())

    def test_normalization_and_token_f1(self):
        self.assertEqual(normalize_answer("The Answer!"), "answer")
        self.assertEqual(token_f1("red blue", "red blue"), 1.0)
        self.assertAlmostEqual(token_f1("red", "red blue"), 2 / 3)

    def test_stable_id_uses_task_and_input(self):
        first = {"id": "shared", "task_name": "task_a", "inputs": "one"}
        other_task = {"id": "shared", "task_name": "task_b", "inputs": "one"}
        other_input = {"id": "shared", "task_name": "task_a", "inputs": "two"}
        self.assertNotEqual(stable_id(first), stable_id(other_task))
        self.assertNotEqual(stable_id(first), stable_id(other_input))

    def test_prompt_variants_do_not_render_control_tokens(self):
        baseline = build_messages("input_only", EXAMPLE)[1]["content"]
        definition = build_messages("task_definition_input", EXAMPLE)[1]["content"]
        self.assertEqual(baseline, EXAMPLE["input"])
        self.assertIn(EXAMPLE["definition"], definition)
        self.assertNotIn("<|im_start|>", definition)

    def test_backend_generation_options_match_sent_parameters(self):
        self.assertEqual(QWEN3_GENERATION_OPTIONS["top_k"], 20)
        self.assertEqual(QWEN3_GENERATION_OPTIONS["min_p"], 0.0)
        self.assertNotIn("top_k", HF_GENERATION_OPTIONS)
        self.assertNotIn("min_p", HF_GENERATION_OPTIONS)

    def test_token_file_is_required_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            token_path = Path(directory) / "hf_token"
            token_path.write_text("hf_example", encoding="utf-8")
            self.assertEqual(resolve_hf_token(str(token_path)), "hf_example")

            token_path.write_text("invalid", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                resolve_hf_token(str(token_path))

    def test_ollama_payload_uses_qwen_chat_path(self):
        client = OllamaClient(generation_config())
        response = Mock()
        response.json.return_value = {"message": {"content": "answer"}}
        response.raise_for_status.return_value = None
        client.session.post = Mock(return_value=response)

        messages = build_messages("input_only", EXAMPLE)
        client.generate(messages)
        payload = client.session.post.call_args.kwargs["json"]

        self.assertEqual(payload["messages"], messages)
        self.assertFalse(payload["think"])
        self.assertEqual(payload["keep_alive"], -1)

    def test_improvement_report_is_paired(self):
        rows = []
        for example_id, baseline, rich in (("a", 0.1, 0.7), ("b", 0.4, 0.2)):
            for strategy, score in (
                ("input_only", baseline),
                ("task_definition_input", rich),
            ):
                rows.append(
                    {
                        "example_id": example_id,
                        "task_category": "Title Generation",
                        "strategy": strategy,
                        "normalized_exact_match": score,
                        "token_f1": score,
                        "rouge_l": score,
                    }
                )
        report = improvement_report(pd.DataFrame(rows))
        row = report[report["strategy"] == "task_definition_input"].iloc[0]
        self.assertAlmostEqual(row["token_f1_delta"], 0.2)
        self.assertEqual(row["token_f1_wins"], 1)
        self.assertEqual(row["token_f1_losses"], 1)

    def test_scope_summary_contains_three_views_for_each_strategy(self):
        categories = list(KEY_CATEGORIES) + [f"Other {index}" for index in range(8)]
        rows = []
        for strategy_index, strategy in enumerate(
            (
                "input_only",
                "task_name_input",
                "task_definition_input",
                "wrong_task_input",
            )
        ):
            score = strategy_index / 10
            for category in categories:
                rows.append(
                    {
                        "strategy": strategy,
                        "task_category": category,
                        "count": 50,
                        "normalized_exact_match": score,
                        "token_f1": score,
                        "rouge_l": score,
                    }
                )
            rows.append(
                {
                    "strategy": strategy,
                    "task_category": "overall",
                    "count": 600,
                    "normalized_exact_match": score,
                    "token_f1": score,
                    "rouge_l": score,
                }
            )

        summary = scope_summary(pd.DataFrame(rows))
        self.assertEqual(len(summary), 12)
        self.assertEqual(
            set(summary["scope"]),
            {"overall_micro", "key_4_macro", "all_12_macro"},
        )


if __name__ == "__main__":
    unittest.main()
