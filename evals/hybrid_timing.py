"""Compare sequential and concurrent hybrid retrieval. Run as evals.hybrid_timing."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from gpt_researcher import GPTResearcher
from gpt_researcher.skills.researcher import ResearchConductor


QUERY = "How do caching and compression affect web performance?"
LOCAL_TEXT = "Caching reduces repeat network requests by reusing a stored response."
WEB_TEXT = "Compression reduces the number of bytes transferred in a response."
REPLAY_DELAY_SECONDS = {"local": 0.15, "web": 0.25}


class TimedConductor(ResearchConductor):
    def __init__(self, researcher, sequential):
        super().__init__(researcher)
        self.sequential = sequential
        self.started = 0.0
        self.windows = {}

    async def _measure(self, name, search):
        start = perf_counter() - self.started
        result = await search()
        end = perf_counter() - self.started
        if not self._context_to_text(result):
            raise RuntimeError(f"{name} retrieval returned no context")
        self.windows[name] = {"start_s": start, "end_s": end}
        return result

    async def _run_hybrid_sources(self, search_local, search_web):
        if self.sequential:
            local = await self._measure("local", search_local)
            web = await self._measure("web", search_web)
            return local, web

        local, web = await super()._run_hybrid_sources(
            lambda: self._measure("local", search_local),
            lambda: self._measure("web", search_web),
        )
        for name, result in (("local", local), ("web", web)):
            if isinstance(result, asyncio.CancelledError):
                raise result
            if isinstance(result, Exception):
                raise RuntimeError(f"{name} retrieval failed") from result
        return local, web


class ReplayConductor(TimedConductor):
    async def _get_context_by_web_search(self, query, scraped_data=None, query_domains=None):
        source = "local" if scraped_data else "web"
        await asyncio.sleep(REPLAY_DELAY_SECONDS[source])
        if scraped_data:
            return "\n".join(document["raw_content"] for document in scraped_data)
        return WEB_TEXT


async def measure_once(options, docs, sequential):
    if options.live:
        researcher = GPTResearcher(
            query=options.query,
            report_source="hybrid",
            config_path=options.config,
            role="Research assistant focused on factual, cited technical information.",
            verbose=False,
        )
        researcher.cfg.doc_path = str(docs)
        conductor = TimedConductor(researcher, sequential)
    else:
        researcher = SimpleNamespace(
            document_urls=None,
            cfg=SimpleNamespace(doc_path=str(docs)),
            vector_store=None,
            prompt_family=SimpleNamespace(
                join_local_web_documents=lambda local, web: f"{local}\n\n{web}"
            ),
        )
        conductor = ReplayConductor(researcher, sequential)

    conductor.started = perf_counter()
    result = await conductor._get_context_by_hybrid_search(options.query)
    elapsed = perf_counter() - conductor.started
    if not options.live and result != f"{LOCAL_TEXT}\n\n{WEB_TEXT}":
        raise RuntimeError("Replay did not return the expected local and web context")

    local, web = (conductor.windows[name] for name in ("local", "web"))
    overlap = min(local["end_s"], web["end_s"]) - max(local["start_s"], web["start_s"])
    return {"elapsed_s": elapsed, "overlap_s": max(0.0, overlap), **conductor.windows}


async def benchmark(options, docs):
    print("Warming up both modes (excluded from results)", file=sys.stderr)
    for sequential in (True, False):
        await measure_once(options, docs, sequential)

    pairs = []
    for pair in range(options.runs):
        order = (True, False) if pair % 2 == 0 else (False, True)
        runs = {}
        for sequential in order:
            mode = "sequential" if sequential else "concurrent"
            print(f"Pair {pair + 1}/{options.runs}: {mode}", file=sys.stderr)
            runs[mode] = await measure_once(options, docs, sequential)
        pairs.append(runs)

    sequential = median(pair["sequential"]["elapsed_s"] for pair in pairs)
    concurrent = median(pair["concurrent"]["elapsed_s"] for pair in pairs)
    return {
        "workload": "live retrieval" if options.live else "replayed service delays with real local file loading",
        "query": options.query,
        "replay_delays_s": None if options.live else REPLAY_DELAY_SECONDS,
        "pairs": pairs,
        "sequential_median_s": sequential,
        "concurrent_median_s": concurrent,
        "time_saved_s": sequential - concurrent,
        "time_saved_percent": 100 * (sequential - concurrent) / sequential,
        "concurrent_median_overlap_s": median(pair["concurrent"]["overlap_s"] for pair in pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=6, help="Number of paired measurements")
    parser.add_argument("--live", action="store_true", help="Use configured search and model providers")
    parser.add_argument("--docs", type=Path, help="Directory of local research documents for live mode")
    parser.add_argument("--query", default=QUERY)
    parser.add_argument("--config", help="GPT Researcher configuration for live mode")
    options = parser.parse_args()
    if options.runs < 1:
        parser.error("--runs must be at least 1")
    if options.live and (options.docs is None or not options.docs.is_dir()):
        parser.error("--live requires --docs pointing to a directory")
    if not options.live and (options.docs or options.config or options.query != QUERY):
        parser.error("--docs, --config, and a custom --query require --live")

    if options.live:
        from dotenv import load_dotenv

        load_dotenv()
        results = asyncio.run(benchmark(options, options.docs.resolve()))
    else:
        with TemporaryDirectory(prefix="hybrid-timing-") as directory:
            docs = Path(directory)
            (docs / "caching.txt").write_text(LOCAL_TEXT, encoding="utf-8")
            results = asyncio.run(benchmark(options, docs))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
