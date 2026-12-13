import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from doc_qa import answering
from doc_qa.answering import Answer, answer_question
from doc_qa.retrieval import Chunk, DocumentIndex, ingest, split_text

SAMPLE_DOCS = Path(__file__).resolve().parents[1] / "sample_docs"
MODEL_ENV = (
    "OPENAI_API_KEY",
    "OPENAI_MODEL",
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_DEPLOYMENT",
    "AZURE_OPENAI_API_VERSION",
)


@pytest.fixture(autouse=True)
def clear_model_env(monkeypatch):
    for name in MODEL_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def index():
    return DocumentIndex(ingest(SAMPLE_DOCS))


def test_ingest_and_overlap(tmp_path):
    (tmp_path / "policy.md").write_text(" ".join(map(str, range(130))), encoding="utf-8")
    (tmp_path / "note.TXT").write_text("a note", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("skip", encoding="utf-8")
    chunks = ingest(tmp_path)
    assert [chunk.citation for chunk in chunks] == ["note.TXT#1", "policy.md#1", "policy.md#2"]
    assert chunks[1].text.split()[-24:] == chunks[2].text.split()[:24]
    assert chunks[2].text.split()[-1] == "129"
    with pytest.raises(ValueError):
        list(split_text("text", size=5, overlap=5))


def test_search_returns_top_k_positive_sorted_scores(index):
    hits = index.search("nightly hotel cap and expense claims", top_k=2)
    assert [hit.chunk.source for hit in hits] == ["travel.md", "expenses.md"]
    assert 1 >= hits[0].score >= hits[1].score > 0
    assert index.search("quasar") == []
    assert DocumentIndex([Chunk("empty.md", 1, "and the")]).search("quasar") == []


def test_extractive_answer_quotes_top_chunk(index):
    question = "What is the nightly hotel cap?"
    chunk = index.search(question)[0].chunk
    answer = answer_question(index, question)
    assert "$180" in answer.answer
    assert answer == Answer(chunk.text, ("travel.md#1",))


def test_weak_match_abstains_without_constructing_client(index, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    factory = MagicMock(side_effect=AssertionError("should not construct a client"))
    monkeypatch.setattr(answering, "OpenAI", factory)
    assert answer_question(index, "What is the hotel cap?", threshold=1) == Answer("I don't know")
    assert answer_question(index, "quasar", threshold=0) == Answer("I don't know")
    factory.assert_not_called()


@pytest.mark.parametrize("provider", ["OpenAI", "AzureOpenAI"])
def test_llm_receives_only_retrieved_chunks(index, monkeypatch, provider):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-key")
    if provider == "AzureOpenAI":
        monkeypatch.setenv("AZURE_OPENAI_API_KEY", "not-a-real-azure-key")
        monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
        monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "fictional-deployment")

    client = MagicMock()
    factory = MagicMock(return_value=client)
    monkeypatch.setattr(answering, provider, factory)
    create = client.chat.completions.create
    create.return_value = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"answer":"The limit is $180 before taxes.","citations":["travel.md#1"]}'
    ))])
    question = "What is the nightly hotel cap?"
    assert answer_question(index, question, top_k=1) == Answer(
        "The limit is $180 before taxes.", ("travel.md#1",)
    )
    factory.assert_called_once()
    request = create.call_args.kwargs
    assert request["model"] == (
        "fictional-deployment" if provider == "AzureOpenAI" else "gpt-4o-mini"
    )
    assert json.loads(request["messages"][1]["content"]) == {
        "question": question,
        "passages": {"travel.md#1": index.search(question)[0].chunk.text},
    }

    create.return_value.choices[0].message.content = (
        '{"answer":"Unsupported.","citations":["expenses.md#1"]}'
    )
    with pytest.raises(ValueError, match="only retrieved passages"):
        answer_question(index, question, top_k=1)


def test_mcp_tools_over_stdio():
    async def run():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "doc_qa.cli", "--docs", str(SAMPLE_DOCS), "serve"],
        )
        with anyio.fail_after(20):
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    assert {tool.name for tool in (await session.list_tools()).tools} == {
                        "ask_docs", "search_docs"
                    }
                    args = {"question": "What is the nightly hotel cap?", "top_k": 1}
                    answer = await session.call_tool("ask_docs", args)
                    assert not answer.isError
                    assert answer.structuredContent["citations"] == ["travel.md#1"]
                    search = await session.call_tool("search_docs", args)
                    assert not search.isError
                    hit, = search.structuredContent["result"]
                    assert hit["chunk"]["source"] == "travel.md"
                    assert 0 < hit["score"] <= 1

    anyio.run(run)
