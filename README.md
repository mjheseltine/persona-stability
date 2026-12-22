# Persona Stability

**Version 0.1.0 — research preview**

A modular Python toolkit for evaluating the sensitivity of synthetic survey respondents to the composition and presentation of characteristic-based personas. It implements the Persona Stability framework proposed in the accompanying research manuscript. It does not require observed human responses and does not assign a universal reliability score.

## Start here (Windows / Jupyter)

1. Extract the ZIP to a folder of your choice. Keep the `examples` directory with the package.
2. Open a terminal in the extracted `persona-stability` directory (the one containing `pyproject.toml`). Install the package locally:

   ```powershell
   python -m pip install --no-deps --no-build-isolation .
   ```

   Alternatively, install the supplied wheel (no compiler or build isolation required):

   ```powershell
   python -m pip install --no-deps dist/persona_stability-0.1.0-py3-none-any.whl
   ```

   Use the Python interpreter associated with your notebook kernel. In Jupyter you can use `%pip install --no-deps /path/to/persona_stability-0.1.0-py3-none-any.whl` with the actual local path. If using the source install, setuptools >=61 and wheel must already be installed. The wheel is the simplest route.
3. Open `examples/01_quickstart.ipynb` and run all cells. The fictional demo is offline and free. Or run `python examples/demo.py` from the repository root.
4. Look in `examples/demo_run/report/` (script) or `examples/notebook_demo_run/report/` (notebook). You get CSV tables and a Markdown summary; plots are optional.

**The core has no third-party dependencies, including NumPy and Pandas.** Do not upgrade your scientific Python stack just to install it. Python 3.10+ is supported by design; this release was tested on Python 3.12. If installing optional extras might disturb an existing environment, use a separate virtual environment.

The package is not yet on PyPI. The distribution/import names are provisional; do not run `pip install persona-stability` from the public index expecting this project until you have published it.

## What it measures

- **Ordering stability:** matched agreement with the canonical persona under random shuffles and complete reversal, reported separately.
- **Conditional attribute sensitivity:** the fraction of answers changed when each attribute is removed, conditional on all other attributes retained.
- **Information-removal stability:** retention of answers across sampled deletion sets of increasing size.
- **Repeat stability:** optional identical-prompt repeats, useful for measuring background inference variability.
- **Predictive fidelity (optional):** exact human agreement, paired accuracy changes, correction/spoil transitions and within-one agreement for explicitly ordered items.

High stability is not inherently desirable: an agent that ignores all characteristics can be perfectly stable. Removal changes information and may legitimately change predictions. Ordering is an information-preserving perturbation. See [measurement details](docs/measurement.md).

## A real experiment

```python
from persona_stability import StabilityExperiment

experiment = StabilityExperiment(
    personas="examples/personas.csv",
    questions="examples/questions.json",
    provider="ollama",
    model="YOUR_INSTALLED_MODEL_TAG",
    seed=42,  # perturbation design, not automatically the inference seed
    output_dir="my_stability_run",
    provider_settings={"format": "json", "options": {"temperature": 0, "seed": 42}},
)
experiment.configure(
    reversal=True, shuffles=10, leave_one_out=True,
    removal_levels=[1, 2, 3], removal_repetitions=10,
    repeats=2, no_persona=True,
)
print(experiment.plan())  # no inference
experiment.prepare()     # freezes the design and prompts locally
print(experiment.run(confirm=True, max_requests=10))  # small pilot
# When ready, continue the same run:
# experiment.run(confirm=True)
results = experiment.analyse(bootstrap_reps=200)
results.summary()
results.export("my_stability_run/report")
experiment.export_predictions()
# results.plot("my_stability_run/report")  # optional matplotlib
```

The default prompt is a generic survey instruction, **not** the original ANES prompt. Supply your own `PromptTemplate` for exact replication. The sample data are fictional. Replace the model tag with one you actually have installed. Ollama must already be running. For OpenAI and Anthropic, see [provider instructions](docs/providers.md). `confirm=True` is required before synchronous inference. The package never automatically retries API failures or invalid answers.

### Inputs

Personas: CSV, JSON list or list of dictionaries. Use one unique `persona_id` per row. All remaining columns are treated as attributes unless `attributes=[...]` is specified. The column order (or explicit attribute list) defines the canonical order. Use descriptive values, and handle missing attributes explicitly before running. Exclude target outcomes, IDs and any fields that should not appear in the prompt.

Questions: JSON list (or CSV with a JSON-encoded `options` column). Each record contains `question_id`, `question` (or `question_text`), and an `options` mapping of response codes to labels. Set `ordinal: true` only for genuinely ordered items; option insertion order must be the substantive scale order. String codes are preserved, so `01` and `1` are distinct. Numeric integer-valued responses are normalized to strings.

Human answers (optional): CSV/JSON records with `persona_id`, `question_id`, `human_response`. Omit ineligible/missing answers. By default all persona–question pairs are evaluated, even if human labels are absent. Set `eligible_only=True` to evaluate only pairs with a supplied human response, as in the ANES study. Human labels and persona IDs are not included in the default API prompt.

### Use with your own inference pipeline

`generate_conditions()` and `analyse_predictions()` are independent of providers. You can import existing predictions and a condition manifest, or export provider-native batch files and collect results separately. See [offline analysis and batch exchange](docs/providers.md). The included CLI analyses CSV/JSONL predictions without inference:

```bash
persona-stability predictions.jsonl conditions.json --questions questions.json --output report
```

### Checkpointing

`prepare()` creates `manifest.json` and `run.sqlite3`. Reconstruct the same experiment with the same configuration and output directory to resume. A changed design or model is rejected rather than mixed into an existing run. Use a separate directory per model. `run(confirm=True, retry_errors=True)` explicitly retries recorded API failures, not invalid substantive responses. Missing results are not interpreted as incorrect or unchanged. Do not run multiple writers against the same database. Do not mix synchronous calls with outstanding remote batches. If interrupted after a provider accepted a request but before the local checkpoint, a retry may be billed again.

### Privacy and cost

Only use real respondent data with appropriate permissions. Provider prompts contain persona characteristics; even without IDs, combinations of attributes may be sensitive. Check institutional ethics, data-use terms and provider data controls. The local manifest and database contain persona values, prompts and optional human answers; keep them private. Never commit API keys, run directories or raw research data to GitHub. There is no automatic monetary spending cap. Start with a small pilot and check the provider dashboard. Provider settings and supported models vary; verify them for your chosen model.

## Development and publication

```bash
python -m unittest discover -s tests -v
```

The included tests cover perturbation design, small-profile edge cases, parsing, missingness, paired transitions, ordinal ranks, checkpointing, mock batch exchange and resume. See `validation/` for the eight-model ANES regression checks. No paid calls were made in development. Live provider adapters need user-side pilot testing.

Before publishing: confirm the package name, authorship, licence and citation metadata; test on Windows/Python 3.11 and your intended live models; publish a GitHub release and optionally archive it in Zenodo. See [release checklist](docs/release.md). This is a research preview, not yet a published or independently validated software release.
