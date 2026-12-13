from dataclasses import asdict
from typing import Any

from mcp.server.fastmcp import FastMCP

from .answering import DEFAULT_THRESHOLD, answer_question
from .retrieval import DEFAULT_TOP_K, DocumentIndex


def create_server(index: DocumentIndex) -> FastMCP:
    server = FastMCP("doc-qa")

    @server.tool()
    def ask_docs(
        question: str, top_k: int = DEFAULT_TOP_K, threshold: float = DEFAULT_THRESHOLD
    ) -> dict[str, Any]:
        """Answer a question about the indexed documents and return source citations."""
        return asdict(answer_question(index, question, top_k, threshold))

    @server.tool()
    def search_docs(question: str, top_k: int = DEFAULT_TOP_K) -> list[dict[str, Any]]:
        """Find the most relevant document passages and their cosine similarity scores."""
        return [asdict(hit) for hit in index.search(question, top_k)]

    return server
