# Task Conditioning for Qwen3

This repository tests whether explicit task context improves instruction-model
outputs. Every prepared example is evaluated with four prompt strategies:

1. **input_only**
2. **task_name_input**
3. **task_definition_input**
4. **wrong_task_input**, a negative control using the unrelated task name
   "poetry writing"

The pipeline has two explicit stages. Prepared inputs and generated model
outputs are stored separately.

## Repository Layout

- **pyproject.toml** defines dependencies, package metadata, and CLI commands.
- **src/task_conditioning/prepare.py** implements filtering, deduplication, and balanced sampling.
- **src/task_conditioning/generate.py** implements resumable generation, evaluation, and report creation.
- **src/task_conditioning/experiment.py** contains shared configuration, Qwen clients, prompts, metrics, validation, and MLflow tracking.
- **src/task_conditioning/resources/** contains packaged official task metadata.
- **tests/test_pipeline.py** contains focused unit tests.
- **credentials/** contains a committed token template and ignored real token.
- **data/** stores prepared inputs only.
- **results/** stores generated outputs and reports only.
- **data/prepared_examples.json** is created by stage 1 and ignored by Git.
- **results/RUN_ID/generated_predictions.jsonl** is created by stage 2 and
  ignored by Git.

## Dataset

The preparation stage streams the test split of
[Muennighoff/natural-instructions](https://huggingface.co/datasets/Muennighoff/natural-instructions),
a Hugging Face representation of Super-NaturalInstructions.

The included metadata retains these 12 native categories:

- Answerability Classification
- Cause Effect Classification
- Coreference Resolution
- Data to Text
- Dialogue Act Recognition
- Grammar Error Correction
- Keyword Tagging
- Overlap Extraction
- Question Rewriting
- Textual Entailment
- Title Generation
- Word Analogy

### Preparation Filters

For a fixed configuration and seed, preparation is deterministic.

- Stream and shuffle the test split with a 10,000-record buffer.
- Keep only tasks present in the packaged official test-task metadata.
- Require a non-empty input, task definition, and at least one reference.
- Exclude inputs longer than 24,000 characters by default.
- Remove repeats using task name, source ID, and input text.
- Limit one source task to 50 records per category by default.
- Assign multi-category tasks to the category with the largest remaining
  sampling deficit.
- Require exactly 50 unique records in every category by default.
- Stop before generation if any category quota is not met.

The default prepared file contains 600 unique examples: 50 from each category.

## Installation

Python 3.10 or newer is recommended.

~~~bash
bash setup.sh
source .venv/bin/activate
python -m unittest discover -s tests -v
~~~

## Hugging Face Credentials

Create the private credential file before preparing data:

~~~bash
cp credentials/hf_token.example credentials/hf_token
~~~

Open credentials/hf_token and replace the placeholder with one token:

~~~text
hf_your_real_token
~~~

Do not add quotes, variable names, or extra lines. The real credential file is
in .gitignore and must not be committed.

## Stage 1: Prepare Data

~~~bash
source .venv/bin/activate
task-prepare
~~~

Outputs:

- **data/prepared_examples.json** contains the fixed records used by every
  prompt strategy.
- **data/preparation_manifest.json** contains preparation settings and category
  counts.

This stage does not call Qwen. The prepared data can be inspected or reused
independently from generation.

Useful overrides:

~~~bash
task-prepare \
  --samples-per-category 50 \
  --max-samples-per-task 50 \
  --seed 42
~~~

## Stage 2: Generate and Evaluate

### Hugging Face

Hugging Face is the default and recommended backend for this experiment:

~~~bash
task-generate --backend hf
~~~

The default hosted model is Qwen/Qwen3-4B-Instruct-2507:nscale. The provider
applies Qwen's chat template. The script sends structured messages,
temperature 0.7, and top-p 0.8. Four concurrent requests are used by default.

### Local Ollama Alternative

~~~bash
ollama pull qwen3:4b
ollama serve
task-generate --backend ollama
~~~

For Ollama, the script verifies the Qwen3 family and packaged chat template,
disables thinking, keeps the model loaded with keep_alive=-1, and runs requests
serially to avoid local GPU contention.

Do not manually add Qwen control tokens. Each backend applies its own model
chat template.

### Generated Files

Each model/configuration receives a deterministic directory under results/. Its
identity includes the SHA-256 of the prepared dataset.

- **generated_predictions.jsonl** contains generated text and per-record scores.
- **generation_config.json** contains backend and generation configuration.
- **generation_options.json** contains parameters actually sent to the backend.
- **model_metadata.json** contains model and chat-template provenance.
- **metrics_by_category.csv** contains overall and 12-category metrics.
- **scope_summary.csv** contains overall, key-four, and all-12 summaries.
- **paired_improvements.csv** contains paired changes versus input-only.

Generation is resumable. Every response is flushed immediately, and an
identical command generates only missing example/strategy pairs.

## MLflow

MLflow logging is required for a successful generation run. The default
tracking database is sqlite:///mlflow.db.

Start the UI in a second terminal:

~~~bash
source .venv/bin/activate
mlflow ui \
  --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 \
  --port 5000
~~~

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

The experiment is named **task-conditioning-qwen**. Each generation creates one
parent run and four nested runs named after the prompt strategies. The parent
contains configuration, model/dataset provenance, prepared data, and generated
artifacts.

### Comparing the Four Prompt Strategies

Use input_only as the baseline.

- task_name_input tests whether a short task label is enough.
- task_definition_input tests whether the complete instruction helps.
- wrong_task_input tests whether incorrect task context harms the response.

Higher quality scores are better. Correct task context should generally
outperform input_only, while wrong_task_input should not improve consistently.

### Overall Level

Compare these metrics across the four nested runs:

~~~text
overall_micro.normalized_exact_match
overall_micro.token_f1
overall_micro.rouge_l
~~~

This pools all 600 examples. Use it for the main headline: which strategy
performs best over the complete experiment?

### Four-Category Diagnostic Level

Compare:

~~~text
key_4_macro.normalized_exact_match
key_4_macro.token_f1
key_4_macro.rouge_l
~~~

This is the unweighted mean across four deliberately different categories:

- **Textual Entailment:** label semantics often require a full definition.
- **Question Rewriting:** task context controls a generation target.
- **Grammar Error Correction:** task names and definitions may both be useful.
- **Data to Text:** verbose definitions can sometimes distract the model.

This view diagnoses different conditioning behaviors; it does not replace the
complete 12-category result.

Inspect individual key categories with metrics such as:

~~~text
category.Textual Entailment.token_f1
category.Question Rewriting.token_f1
category.Grammar Error Correction.token_f1
category.Data to Text.token_f1
~~~

### All 12 Categories

Compare:

~~~text
all_12_macro.normalized_exact_match
all_12_macro.token_f1
all_12_macro.rouge_l
~~~

This is the unweighted mean of the 12 category-level scores, so every category
has equal importance.

For detailed diagnosis, inspect:

~~~text
category.CATEGORY_NAME.normalized_exact_match
category.CATEGORY_NAME.token_f1
category.CATEGORY_NAME.rouge_l
~~~

In MLflow's comparison view, place all four nested runs in columns. This shows
whether a strategy wins broadly or whether its overall result is driven by a
small number of categories.

## Key Metrics

### Normalized Exact Match

The prediction and reference are lowercased; punctuation, articles, and extra
whitespace are removed. The score is 1 only when the remaining strings match.

Use it for classification and short-answer tasks. It is strict for open-ended
generation.

### Token F1

Token F1 measures word overlap using precision and recall. It gives partial
credit when the prediction includes some, but not all, reference tokens.

This is the primary cross-category metric because the dataset mixes
classification, extraction, rewriting, correction, and generation.

### ROUGE-L

ROUGE-L uses the longest common subsequence. It rewards shared content while
retaining sensitivity to word order.

It is particularly useful for rewriting, title generation, data-to-text, and
other sequence-generation tasks.

### Exact Match, BLEU, and chrF

Raw exact match requires identical text. BLEU and chrF provide additional
corpus-level generation views. They are available in metrics_by_category.csv;
the three main MLflow comparison metrics are normalized exact match, token F1,
and ROUGE-L.

### Paired Wins, Ties, and Losses

paired_improvements.csv compares each strategy with input_only on identical
examples. For each metric it reports the mean baseline, mean strategy, mean
delta, and the numbers of improved, tied, and worsened examples.

Use paired results to distinguish broad improvement from an average increase
caused by only a few examples.

## Reproducibility

Prepared data and generated predictions are separate files and are both logged
as MLflow artifacts. Result directories include the prepared-data hash, model
identity, protocol version, and generation configuration. Changing the data or
model creates a new directory instead of resuming an incompatible checkpoint.
