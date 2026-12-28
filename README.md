# TaxCite

[![CI](https://github.com/coreystevensdev/taxcite/actions/workflows/tests.yml/badge.svg)](https://github.com/coreystevensdev/taxcite/actions/workflows/tests.yml)
![291 tests](https://img.shields.io/badge/tests-291-brightgreen)

Ask a US tax question and get an answer that names the IRS publication and page it came from, so you can check it yourself.

**[Try the live demo](https://taxcite.coreystevens.dev/)**

Built with Python, FastAPI, LangGraph, PostgreSQL (pgvector), Voyage AI and Claude.

![TaxCite's answer to "Can I deduct mortgage interest on my primary home?" Each rule ends with the IRS publication and page it came from, and the answer's three quality scores sit above it.](docs/demo.png)

> [!NOTE]
> Answers come from 2024 IRS publications. TaxCite is a research tool, not tax advice.

## Problem

IRS publications are long, and they often send you from one to another. A simple question can mean reading several of them. An AI chatbot will answer in seconds, but it can be wrong and may not show where the answer came from.

## Solution

TaxCite searches 14 IRS publications for the passages that best fit the question. It shows you those passages first and waits for your approval. Only then does it write an answer, with the publications and pages it used.

## Evaluation

Fifty tax questions went through the whole system, with approval given automatically, and each answer was scored from 0 to 1.

| Score | Result | What it tells you |
| --- | ---: | --- |
| Faithfulness | 0.959 | How much of an answer is backed by the IRS passages it was given |
| Context precision | 0.865 | How well the search put the useful passages first |
| Answer relevancy | 0.646 | How closely an answer sticks to the question. The weakest score: no answer got above 0.75 |

On the first two scores this is the best of six runs. The five weekly runs since scored 0.925 to 0.954 on faithfulness and 0.844 to 0.860 on context precision.

The first full run scored 0.464 on faithfulness and exposed three bugs, including one that mixed up the two columns on each IRS page. Fixing them raised the score to 0.891.

The same AI model wrote the answers and graded them, so read these as self-graded. [Every question's scores](eval/report.json) are published, worst ones included.

## Architecture

```mermaid
---
config:
  flowchart:
    wrappingWidth: 280
---
flowchart TB
    Q["Question"] --> S["Search for the 24 closest passages"]
    S --> R["Rerank and keep the best 8"]
    R --> H["A person approves the passages"]
    H -->|no| X["Stop, no answer"]
    H -->|yes| A["Claude writes the answer<br/>with publication and page"]
```

The approval step is a real pause. The run is held in memory and picks up where it stopped once someone decides.

## Tech stack

| Layer | Technology | Why |
| --- | --- | --- |
| Search | PostgreSQL with pgvector | The text and its search index live in one database, so there is no second service to run |
| Ranking | Voyage AI embeddings and reranker | Embeddings find passages on the topic. The reranker reads each one next to the question, which raised context precision from 0.704 to 0.759 |
| Workflow | LangGraph | Can stop for a person's approval, then continue the same run |
| Answers | Claude | Must reply through a tool call, so citations arrive as data and not as text to parse |
| Evaluation | Ragas | Scores every question the same way, so a change can be compared with the last run |
| API | FastAPI | Checks every question and answer against a typed schema |

## Getting started

```bash
git clone https://github.com/coreystevensdev/taxcite.git
cd taxcite
cp .env.example .env     # add your Anthropic and Voyage AI keys
docker compose up -d     # then open http://localhost:8000
```

The first start downloads and indexes the 14 publications, which takes about 5 to 10 minutes. `/status` shows the progress. If it is interrupted, the next start loads the rest.

## Testing

291 tests (pytest), including tests against a real PostgreSQL database. CI requires 100% statement and branch coverage.

AI tools helped with development. The evaluation is what found the search and page-reading bugs.

## Known limitations

- At most 8 passages are read per question, so a question that spans many publications can miss something.
- The model writes the citations. TaxCite does not confirm that a cited page supports the claim.
- Questions waiting for approval are held in memory, so a restart drops them.
- Scanned pages are skipped, because the PDF reader only handles digital text.
- Answers use the 2024 editions. Newer ones need `TAXCITE_TAX_YEAR` changed and a restart, which loads them again.

[The full list](README-engineering-reference.md#known-limitations) also covers page layout detection, scoring and tracing.

## Documentation

- [Engineering reference](README-engineering-reference.md): routes, evaluation history and tracing
- [Failure modes](docs/failure-modes.md): what happens when each dependency goes down

## License

[MIT](LICENSE)
