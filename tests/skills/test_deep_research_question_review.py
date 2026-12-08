from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gpt_researcher.skills.deep_research import DeepResearchSkill


def make_researcher(callback):
    return SimpleNamespace(
        cfg=SimpleNamespace(
            deep_research_breadth=1,
            deep_research_depth=2,
            deep_research_concurrency=1,
            strategic_llm_provider="openai",
            strategic_llm_model="gpt",
            reasoning_effort=None,
            config_path=None,
        ),
        review_sub_questions=True,
        question_review_callback=callback,
        websocket=None,
        tone=None,
        headers={},
        visited_urls=set(),
        mcp_configs=None,
        mcp_strategy=None,
    )


@pytest.mark.asyncio
async def test_review_questions_uses_edited_string_questions():
    async def review(questions, stage, parent_query):
        assert stage == "research_plan"
        assert parent_query == "original topic"
        return ["Edited question?"]

    skill = DeepResearchSkill(make_researcher(review))

    result = await skill._review_questions(["Generated question?"], "research_plan", "original topic")

    assert result == ["Edited question?"]


@pytest.mark.asyncio
async def test_recursive_research_uses_edited_queries_and_follow_ups():
    review_stages = []
    recursive_queries = []

    async def review(questions, stage, parent_query):
        review_stages.append(stage)
        if stage == "search_queries":
            edited = [{"query": f"edited {questions[0]['query']}", "researchGoal": "edited goal"}]
            return edited
        if stage == "follow_up_questions":
            return ["Edited follow-up question?"]
        return questions

    skill = DeepResearchSkill(make_researcher(review))

    async def generate_search_queries(query, num_queries=3):
        recursive_queries.append(query)
        return [{"query": f"generated query {len(recursive_queries)}", "researchGoal": "generated goal"}]

    skill.generate_search_queries = generate_search_queries
    skill.process_research_results = AsyncMock(return_value={
        "learnings": [],
        "followUpQuestions": ["Generated follow-up question?"],
        "citations": {},
    })

    with patch("gpt_researcher.GPTResearcher") as researcher_class:
        researcher = researcher_class.return_value
        researcher.conduct_research = AsyncMock(return_value="context")
        researcher.visited_urls = set()
        researcher.research_sources = []

        await skill.deep_research(query="topic", breadth=1, depth=2)

    assert review_stages == ["search_queries", "follow_up_questions", "search_queries"]
    assert "Edited follow-up question?" in recursive_queries[1]
    assert researcher_class.call_args_list[0].kwargs["query"] == "edited generated query 1"
    assert researcher_class.call_args_list[1].kwargs["query"] == "edited generated query 2"
