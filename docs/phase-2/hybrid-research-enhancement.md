# Hybrid Local and Web Research

## What changed

Hybrid mode now loads local files and searches the web at the same time. Before this change, the web search did not start until the local files had finished loading.

The results from both sources are converted to text and joined before the report is written. Local and web content remain labeled separately so it is clear where the information came from.

## Error handling

The two searches are handled separately. If a local file cannot be read, the report can still use the web results. If the web search fails, the report can still use the local files. The run returns an empty result only when neither source provides usable content.

## Tests

The tests cover the following cases:

- Web research starts while local files are loading.
- Web results are kept when local-file loading fails.
- Local results are kept when web research fails.
- No context is returned when both searches fail.
- List results are converted to clean text before they are joined.

Run the tests with:

```bash
python -m pytest tests/skills/test_hybrid_research.py -v
```

## Sequential versus concurrent timing

From the repository root, run this comparison without provider credentials:

```bash
python -m evals.hybrid_timing --runs 6 > hybrid-timing-replay.json
```

Both modes use the same hybrid retrieval code and query. Sequential mode finishes the local branch before starting the web branch. Concurrent mode uses the application's normal scheduler. Each branch records its start and finish relative to the same monotonic clock. The script uses a fresh conductor for each run, warms up both modes before timing, and alternates which mode runs first in each pair. It reports median retrieval time and overlap in seconds. It stops if either source fails or returns empty context.

The controlled run used Python 3.11 on Linux, the application’s local document loader on one text file, and simulated service delays of 150 ms for local context processing and 250 ms for web retrieval. The base commit was `652d183d`.

| Mode | Median retrieval time | Median overlap |
| --- | ---: | ---: |
| Sequential | 401 ms | 0 ms |
| Concurrent | 251 ms | 151 ms |

The concurrent median was 150 ms lower, a 37.5% reduction in this controlled workload. In the first concurrent run, the local branch finished at 150.9 ms and the web branch ran from 0.2 ms to 251.2 ms. In the corresponding sequential run, the web branch started after the local branch finished, at about 150.7 ms. Those windows show overlap in the scheduler. The percentages apply to the simulated service delays used here.

To collect live results for the report, use the project's usual search, model, and embedding configuration and point `--docs` at a small directory of sample documents. Both modes use the same directory, query, and provider settings. The script makes one warm-up run in each mode plus two runs per measured pair. Live runs make provider calls and may incur charges.

```bash
python -m evals.hybrid_timing --live --docs benchmark-docs --runs 6 > hybrid-timing-live.json
```

Use `--query` and `--config` to match the demo if needed. Record the commit, model and search provider, and document set alongside the live JSON. The benchmark times hybrid retrieval up to the combined context. Report writing and export are outside the measured interval.

## Contributor

Michael Obeng Antwi
