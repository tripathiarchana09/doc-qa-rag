# Doc QA RAG

Ask questions about five fictional Alder Finch Studio policies or point the
tool at your own directory of UTF-8 Markdown and text documents.

```text
.md / .txt --> overlapping word chunks --> in-memory TF-IDF index
                                                      |
question --> TF-IDF query --> cosine-ranked chunks <--+
                                      |
                  below score cutoff? +-- yes --> "I don't know"
                                      |
                                      +-- no --> OpenAI / Azure OpenAI if configured
                                                             or
                                                 quote the top chunk locally
                                                      |
                                                      v
                                               answer + citations
```

## Quick start (PowerShell)

From the project directory:

```powershell
& 'C:\Users\v-archanat\AppData\Local\Programs\Python\Python314\python.exe' -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\doc-qa.exe ask "What is the nightly hotel cap?"
.\.venv\Scripts\doc-qa.exe search "How do I report a lost laptop?" --top-k 2
.\.venv\Scripts\doc-qa.exe eval
.\.venv\Scripts\python.exe -m pytest
```

No activation is needed. Use `doc-qa --docs <directory> ask <question>` to
override `sample_docs\` (relative to the working directory). Files are read
from the selected directory only, with no recursion. Chunks contain up to
120 words with 24 words of overlap. Search returns up to three positive-score
matches by default, and `ask --threshold` sets the minimum best-match score
(default `0.12`). Scores measure word overlap, not certainty: a close match
may still not contain the answer, and paraphrases can be missed.

### Optional model answers

Set environment variables in the process running the CLI or MCP server:

| Provider | Required | Optional |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `OPENAI_MODEL` (default `gpt-4o-mini`) |
| Azure OpenAI | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` | `AZURE_OPENAI_API_VERSION` (default `2024-10-21`) |

A complete Azure configuration takes precedence. Choose a chat model or
deployment that supports JSON mode. With no provider configured, the answer
quotes the best passage. With a provider configured, the question and only
the retrieved passages are sent to that provider. Do not enable this mode
for documents you are not allowed to share. Citations identify retrieved
passages as `filename#chunk-number`. The app does not load `.env` files.

### MCP (stdio)

Configure your MCP client to launch the following server (an example
`command` and `args` object; the enclosing config varies by client):

```json
{
  "command": "C:\\Users\\v-archanat\\Projects\\doc-qa-rag\\.venv\\Scripts\\doc-qa.exe",
  "args": ["--docs", "C:\\Users\\v-archanat\\Projects\\doc-qa-rag\\sample_docs", "serve"]
}
```

- `ask_docs(question, top_k=3, threshold=0.12)` returns answer text and citations.
- `search_docs(question, top_k=3)` returns chunk text, source, chunk number,
  and cosine score. It never uses the model.

Restart the server after changing the documents to rebuild its index.

## Retrieval evaluation

The offline eval runs eight fixed questions with expected source filenames.
A hit means the expected file appeared in at least one of the returned
chunks. This checks retrieval, not answer correctness.

| Setting | Hits | Hit rate |
|---|---:|---:|
| Top 3 (default) | 8/8 | 100% |
| Top 1 | 8/8 | 100% |

These are results on the five bundled fictional policies, not a measure of
performance on other documents.

## License

[MIT](./LICENSE) (Archana Tripathi).
