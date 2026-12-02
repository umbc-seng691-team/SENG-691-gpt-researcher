# Smart Context Deduplication

## What changed

After relevance filtering, overlapping passages are removed before context is
sent to the report writer. The first copy is retained so its source metadata is
not replaced by a later duplicate.

The default comparison uses normalized text, sequence similarity, token
overlap, and containment. Semantic comparison is available through the
optional `smart-context` dependency group.

## Error handling

The semantic model is loaded only when duplicate removal is used. If its
optional package or model is unavailable, processing continues with the local
lexical comparison. Empty passages are ignored instead of interrupting the
research run.

Install semantic comparison with:

```bash
pip install -e ".[smart-context]"
```

## Tests

The tests cover:

- Duplicate removal when semantic dependencies are unavailable.
- Retention of the first source for overlapping passages.
- Safe handling of empty passages.
- Semantic comparison when a model is available.

Run them with:

```bash
python -m pytest tests/test_context_noduplicate.py -v
```

## Contributor

Chelsea Okoroji
