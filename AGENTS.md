# Development

- Keep this a small research tool. Use plain modules and dictionaries; avoid defensive wrappers, schema frameworks, implicit protocol fallback and runtime version checks.
- Local host: edit and read only. Run project code, tests, model inference, scoring and dataset preparation on Delta after checking its checkout and environment.
- Benchmark modules own prompts, media selection, answer parsing and aggregation. Model adapters own weight loading, chat templates and encoding; they must preserve requested media order and frame selection.
- Single evaluation flow: assume benchmark data is already prepared under `data/<bench>/samples.jsonl` (fail fast if missing), evaluate benchmarks sequentially with one model adapter, and write each completed benchmark's official metrics into one result JSON file (skipping benchmarks already recorded in that file).
- Preserve official scoring behavior, including repeated runs and random answer fallback, and retain all official metrics.
- Never pass scoring targets or annotation-only fields to model adapters.
- Track project documentation in Git. Keep data, model weights and outputs out of Git.
- Do not query or update Notion unless explicitly requested.
