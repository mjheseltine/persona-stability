# Providers, batch exchange and offline analysis

## Local Ollama

No SDK is needed. Set `provider="ollama"`, an installed model tag and `provider_settings={"format":"json", "options":{"temperature":0,"seed":42}}`. For models supporting it, add `"think":False`. The package uses `/api/chat`, one independent request per persona–question–condition. `OllamaProvider(model, base_url=..., timeout=..., **settings)` allows a different server. The inference seed is distinct from the design seed.

## OpenAI and Anthropic (optional SDKs)

Install the SDK you need in the environment where the package runs: `python -m pip install openai` or `python -m pip install anthropic`. Use `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` environment variables. Do not put keys in provider settings, manifests or notebooks. You can set them for the current Jupyter session using `os.environ['ANTHROPIC_API_KEY'] = getpass.getpass('API key: ')` (import `os, getpass` first). The package uses the OpenAI Chat Completions endpoint and Anthropic Messages endpoint. Pass model-specific decoding settings explicitly; not every model supports temperature, reasoning controls, JSON mode or the same token-limit parameter. For example, a model that supports JSON mode and non-reasoning Chat Completions may use `provider_settings={"response_format":{"type":"json_object"},"reasoning_effort":"none","max_completion_tokens":128}`. An Anthropic model may use `provider_settings={"max_tokens":128}`. Check current provider documentation before enabling these settings. No live API calls were made in package development.

## Batch exchange (manual orchestration)

The package supports provider-native request export and result import, not an unattended remote queue manager. This deliberately separates experiment design from scheduling and billing. It is suitable for your existing batch workflows, but you must submit, track and download jobs yourself. A small pilot is recommended.

```python
paths = experiment.export_batches(batch_size=5000, max_requests=100)
print(paths)
```

This writes JSONL files without contacting a provider. OpenAI files contain `custom_id`, `method`, `url`, `body`; Anthropic files contain `custom_id` and `params`. Each ID is an opaque hash tied to the frozen run. Do not submit the same file twice, re-export outstanding requests, or call `run()` while remote batches are active. Keep a separate ledger of submitted file names and remote batch IDs. Use the provider's limits on request counts, file size and queued tokens. There is no hard cost cap. A successful local import is idempotent, but that does not prevent duplicate remote billing.

Example OpenAI submission (explicit paid operation; run only once per file):

```python
from openai import OpenAI
client = OpenAI(max_retries=0)
with paths[0].open('rb') as f:
    uploaded = client.files.create(file=f, purpose='batch')
batch = client.batches.create(input_file_id=uploaded.id,
    endpoint='/v1/chat/completions', completion_window='24h')
print(batch.id)  # save this ID before proceeding
```

Later retrieve `client.batches.retrieve(batch_id)`. Once terminal, download both available output and error files using `client.files.content(file_id).write_to_file(...)`, and call `experiment.import_batch_results(path)` for each JSONL file. Check status before retrying missing requests. Batch APIs can change; verify SDK method signatures for your installed version.

Example Anthropic submission (explicit paid operation; run only once per file):

```python
import json
from anthropic import Anthropic
client = Anthropic(max_retries=0)
requests = [json.loads(line) for line in paths[0].read_text(encoding='utf-8').splitlines()]
batch = client.messages.batches.create(requests=requests)
print(batch.id)  # save this ID before proceeding
```

Later retrieve `client.messages.batches.retrieve(batch_id)`. When processing has ended, save all result records:

```python
with open('anthropic_results.jsonl','w',encoding='utf-8') as f:
    for item in client.messages.batches.results(batch_id):
        f.write(item.model_dump_json() + '\n')
print(experiment.import_batch_results('anthropic_results.jsonl'))
```

Once all submitted jobs are terminal and imported, `export_batches(directory='next_batch_inputs', retry_errors=True)` can generate missing/API-error requests. It will not retry invalid substantive outputs. Always use a new export directory; do not re-export pending work while a job is still running. Check provider dashboards for actual charges. Usage and actual model identifiers are retained in prediction exports when provided by the API.

## Custom inference

```python
from persona_stability import CallableProvider, StabilityExperiment

def my_model(system, user):
    # Call your existing model here and return its raw JSON text.
    return '{"response_code":"1"}'

provider = CallableProvider('my-model-v1', my_model)
```

Use a distinct versioned model name whenever the custom callable changes; Python function bodies are not hashed in the run manifest. For richer adapters, subclass `Provider` and return a `Completion` with text, usage, actual model and finish reason.

## Offline analysis

```python
from persona_stability import Condition, analyse_predictions
conditions = [Condition('full','full'), Condition('reversed','reversal')]
predictions = [
    dict(persona_id='p1',question_id='q1',condition='full',response_code='1',valid_output=True),
    dict(persona_id='p1',question_id='q1',condition='reversed',response_code='2',valid_output=True),
]
results = analyse_predictions(predictions, conditions, expected_pairs=[('p1','q1')])
results.summary()
```

The accepted condition families are `full`, `shuffle`, `reversal`, `leave_one_out`, `removal`, `repeat`, `baseline`. Supply `attribute` for leave-one-out and `n_removed` for removal conditions. Use `load_questions(...)` to validate codes and compute ordinal metrics. External predictions must have a trustworthy `valid_output` flag; the package cannot reconstruct validity from missing raw outputs. Duplicate keys and conflicting human answers are rejected. You can pass a generator instead of a list. Analysis retains one model's predictions in memory. Run multiple models separately and combine exported tables, using common support when appropriate.
