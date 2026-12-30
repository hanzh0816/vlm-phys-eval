# Development

- Keep this a small research tool. Use plain modules and dictionaries; avoid defensive wrappers, schema frameworks, implicit protocol fallback and runtime version checks.
- Use the execution environment specified for the current task. Respect limits on local execution, remote access and file transfers. Keep commands and paths independent of any particular host or checkout location.
- Benchmark modules own prompts, media selection, answer parsing and aggregation. Model adapters own weight loading, chat templates and encoding; they must preserve requested media order and frame selection.
- Evaluate prepared `data/<bench>/samples.jsonl` files sequentially with one model adapter. Save each completed benchmark's metrics in one result JSON. Resume only when the recorded protocols match the suite.
- Use the scoring rules in `docs/protocols.md`. Keep scoring deterministic for a given response. Count unparsed choices as incorrect. Update the affected protocol IDs, tests and documentation when changing scoring. The `official_eval` tag preserves the previous implementation for historical results.
- Never pass scoring targets or annotation-only fields to model adapters.
- Track project documentation in Git. Keep data, model weights and outputs out of Git.
- Do not query or update Notion unless explicitly requested.
