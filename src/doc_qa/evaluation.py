from .retrieval import DEFAULT_TOP_K, DocumentIndex

CASES = (
    ("How many days of annual leave do full-time employees receive?", "leave.md"),
    ("How many unused vacation days can I carry over?", "leave.md"),
    ("What flight class is allowed for business travel?", "travel.md"),
    ("What is the nightly hotel cap?", "travel.md"),
    ("How do I report a lost laptop?", "it.txt"),
    ("When are expense reimbursement claims due?", "expenses.md"),
    ("What is the receipt threshold for expenses?", "expenses.md"),
    ("What is the annual professional development budget?", "learning.txt"),
)


def evaluate(index: DocumentIndex, top_k: int = DEFAULT_TOP_K) -> None:
    hits = 0
    for question, expected in CASES:
        sources = [hit.chunk.source for hit in index.search(question, top_k)]
        matched = expected in sources
        hits += matched
        print(f"{'HIT ' if matched else 'MISS'} | {question}")
        print(f"     expected: {expected}; retrieved: {', '.join(sources) or '(none)'}")
    print(f"Retrieval hit rate@{top_k}: {hits}/{len(CASES)} ({hits / len(CASES):.1%})")
