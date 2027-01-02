# clinical-guidelines-rag

[![CI](https://github.com/OscarJ290/clinical-guidelines-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/OscarJ290/clinical-guidelines-rag/actions/workflows/tests.yml)

Questions in Spanish over 643 Mexican clinical practice guidelines (Guías de Práctica Clínica, GPC). The answer is a list of short statements, each with the guideline, the page and the exact words that support it. Code checks those words against the source, and a statement that fails is taken out.

![The first three passages for a question about goat milk and allergy, with guideline and page](docs/search_2026_12.png)

*The first three passages for a real question, in search only mode, which needs no API key.*

> **Not medical advice.** This is a technical demo. Do not use it for clinical decisions. Read the original guideline and ask a qualified professional.

## Results

Version 1 searched only by meaning, with vectors. Version 2 adds keywords and a reranker. Both were measured on the same index of 114,208 passages, on 27 Dec 2026.

| 40 held out questions | First result | In the first 3 | In the first 8 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Version 1: vectors and synonyms | 8 (20%) | 13 (32%) | 23 (58%) | 0.30 |
| Keywords only | 20 (50%) | 25 (62%) | 29 (72%) | 0.57 |
| Hybrid | 18 (45%) | 25 (62%) | 33 (82%) | 0.57 |
| Hybrid and reranker | 24 (60%) | 31 (78%) | 35 (88%) | 0.69 |

The 40 questions come from guidelines that were not used to choose the method. "In the first 8" matters most: those are the passages the model gets to read.

<details>
<summary>The 60 questions used to choose the method</summary>

| 60 development questions | First result | In the first 3 | In the first 8 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Version 1: vectors and synonyms | 20 (33%) | 31 (52%) | 36 (60%) | 0.42 |
| Keywords only | 35 (58%) | 42 (70%) | 47 (78%) | 0.65 |
| Hybrid | 31 (52%) | 42 (70%) | 53 (88%) | 0.62 |
| Hybrid and reranker | 41 (68%) | 50 (83%) | 52 (87%) | 0.76 |

</details>

How to read this:

* Each question was written from one guideline of a random sample, and only that guideline counts as right. Other guidelines answer some of the questions too, so the real numbers are a little higher.
* The questions were written with Claude and have not been reviewed by a clinician. They measure whether the search finds the right document, not whether the answer is good medicine.
* Three of the five misses use everyday words that no guideline has: "carnosidad" for pterigión, "anginas" for amígdalas and "costra láctea" for dermatitis seborreica. Putting the question in clinical terms before the search is the next step.

Run it on your index with `uv run python -m evals.run_retrieval`. It is free.

## Three problems found by measuring

**The vectors did not see almost a third of the text.** The embedding model reads 128 tokens and ignores the rest. In a sample of 16,316 passages, 76% are longer than that, and 30% of all the tokens were never embedded. Keyword search reads everything, which is the main reason the hybrid works better.

**Cuts can change the meaning.** Passages are cut by size, and 54% of them started in the middle of a sentence. One lost "No se recomienda el uso d" and began with "e leche de otros mamíferos como cabra", the opposite of what the guideline says. The lost words include a negation in 4,567 passages. Now each passage gets its first and last sentences back from its neighbours before anyone reads it, which leaves 8% with an incomplete start.

**A damaged file check could delete the index.** Version 1 removed the database when it could not open it, for example while another program was using it. Version 2 only reads it, and a test makes sure of that.

## How it works

```mermaid
flowchart LR
    Q[Question] --> V[Search by meaning<br>ChromaDB]
    Q --> K[Search by words<br>SQLite FTS5, BM25]
    V --> F[Join both lists<br>reciprocal rank fusion]
    K --> F
    F --> R[Reranker reads<br>the best 20]
    R -->|score too low| N[Not in the guidelines]
    R --> M[Claude writes statements<br>with quotes]
    M --> C{{Code looks for<br>each quote}}
    C -->|found| A[Answer with sources]
    C -->|not found| X[Statement removed]
```

* **Minimum score.** When even the best passage has little to do with the question, the model is not called. It lets through 98 of the 100 medical questions and stops 12 of 20 about other subjects, such as recipes or taxes. The rest reach the model, which can also say that the passages do not answer.
* **Quotes.** The model must copy the words it relies on, and the code looks for them in that passage. Accents, capital letters and spaces do not count, because the text of a PDF loses and gains them.
* **Local models.** The embedding model and the reranker run on the CPU with ONNX Runtime. PyTorch is not needed. The reranker adds about 1.4 seconds per question on 4 threads, and `RERANK=off` turns it off.
* **Logs.** One JSON line per question with times, tokens and cost. The question is not logged, because it can be about a patient.

## Run it

You need [uv](https://docs.astral.sh/uv/) and the PDF files of the guidelines, which are **not included**. They are public documents of the IMSS and CENETEC catalogs.

```powershell
git clone https://github.com/OscarJ290/clinical-guidelines-rag.git
cd clinical-guidelines-rag
uv sync
copy .env.example .env
```

Write your Anthropic API key in `.env`, put the PDF files in `data\pdfs` and build the index. This is the slow step, because every passage is embedded on your computer. It can be stopped and continued.

```powershell
uv run python -m scripts.build_index
uv run uvicorn backend.main:app --port 8000
```

Open http://localhost:8000. The first start downloads the two models, close to 1 GB.

**Coming from version 1?** Your ChromaDB index still works. Set `CHROMA_DIR` and build the keyword index, which took 5 seconds for 114,208 passages:

```powershell
uv run python -m scripts.build_keywords
```

To search from the terminal, without a key:

```powershell
uv run python -m scripts.try_search "¿Cómo se trata la hipertensión en el adulto mayor?"
```

### API

| Endpoint | Body | Returns |
| --- | --- | --- |
| `POST /ask` | `{"question": "..."}` | Statements with quotes, sources, cost and times |
| `POST /search` | `{"question": "..."}` | The passages, without calling the model |
| `GET /health` | | What is loaded |

Questions are limited to 1,000 characters and to 20 per minute for each address. Other sites cannot call the API unless they are in `ALLOWED_ORIGINS`.

## Tests

```powershell
uv run pytest
```

The tests use invented texts and a scripted client. They block the network and need no key, no models and no guidelines. GitHub Actions runs them on Linux and Windows.

The answers that the model writes have not been measured yet in version 2. This command does it, for less than 0.50 USD:

```powershell
uv run python -m evals.run_answers --save
```

## Limits

* The search is measured, the answers are not. The step that writes the statements has only been tested with a scripted client, not with the live model.
* It runs on one computer. There is no login, so do not expose it to a network as it is.
* Many guidelines are from 2008 to 2013. The tool shows the code, which carries the year, but it does not know if a guideline was replaced.
* A quote that is really in the guideline can still be used to support a wrong statement. The check proves the source, not the reasoning.
* Tables and algorithms are read as plain text, and drawings are not read.

## License

MIT. See [LICENSE](LICENSE). Changes are in [CHANGELOG.md](CHANGELOG.md).
