# docqa

Question answering over a folder of documents (PDF, Markdown, plain text, DOCX, HTML), as a Python library and a command-line tool. Every answer quotes its evidence, the code checks each quote word for word against the source, and the answer cites the file and page (or section) where the quote sits. When the documents don't support an answer, it says "I don't know."

```text
$ docqa ingest docs/
Ingested handbook.pdf (48 pages, 3 read with OCR)
Ingested faq.md (12 chunks)
Ingested onboarding.docx (9 chunks)
$ docqa chat
Ready: 3 documents, 48 pages in .docqa. Ask a question, or type "exit".
>>> How many vacation days do new staff get?
New staff receive 15 vacation days in their first year. [handbook.pdf, p. 12]
>>> And after five years?
After five years of service, the allowance rises to 20 days. [handbook.pdf, p. 12]
>>> Is there a parking allowance?
I don't know.
```

(The documents and answers above are illustrative.)

## Contents

- [Install](#install)
- [Quickstart: command line](#quickstart-command-line)
- [Quickstart: library](#quickstart-library)
- [Formats and citations](#formats-and-citations)
- [Profiles](#profiles)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Evaluation harness](#evaluation-harness)
- [Results on a 172-page policy manual](#results-on-a-172-page-policy-manual)
- [Design choices and their evidence](#design-choices-and-their-evidence)
- [Limitations](#limitations)

## Install

Python 3.11 or later. A CUDA GPU is optional: the embedding model runs in bfloat16 on CUDA, otherwise in float32 on the CPU.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .            # or: pip install -r requirements.txt
cp .env.example .env        # then set LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
```

- **LLM:** any OpenAI-compatible chat endpoint works: OpenAI, Gemini's OpenAI endpoint, OpenRouter, or a local llama.cpp, vLLM or Ollama server. `LLM_REASONING_EFFORT` is sent as the standard `reasoning_effort` parameter; leave it empty for a model that rejects it.
- **Embeddings:** by default `google/embeddinggemma-2`, run locally (Apache-2.0, not gated, ~1.5 GB download on first use). Set `EMBED_PROVIDER=api` to use any OpenAI-compatible `/v1/embeddings` endpoint instead (default model `text-embedding-3-small`; the endpoint and key default to the LLM's). The API path has unit tests with a fake client; it was not run against a live endpoint.

The system was developed and measured with locally served models: **Muse Glimmer 30B** (Q4_K_M) as the LLM, **Inkling 2 mini** as a second LLM, and **EmbeddingGemma 2** for embeddings.

## Quickstart: command line

```bash
docqa ingest docs/ more/report.pdf      # index files and folders; unchanged files are skipped
docqa ingest docs/ --sync               # also drop indexed files under docs/ that were deleted
docqa remove docs/old.md                # drop a file (or a folder) from the index
docqa sources                           # list what is indexed
docqa chat [--highlight] [--debug]      # interactive, with follow-up questions
docqa ask "How long are tools lent for?" [--json]
python chatbot.py handbook.pdf          # one document: ingest it, then chat (the original interface)
```

- **The index** lives in `./.docqa/` by default (`--index DIR` or `DOCQA_INDEX` to change it). A changed file is re-indexed on the next `ingest`; an unchanged one costs only a hash.
- **`--highlight`** writes the cited pages of each answer to `out/answer-<n>.pdf` with the quoted passages highlighted (PDF sources only).
- **`--debug`** shows the retrieved chunks and why an answer was rejected. Full traces go to `docqa.log` in the index folder.
- **`ask --json`** prints the answer, its citations (file, label, page or section, quote) and the retrieved chunks.
- **Errors** are one line and a non-zero exit: a missing, unsupported, damaged or password-protected file, a folder with no supported files, an empty index, an unknown profile, or an unreachable model or rejected key (checked before anything slow). One bad file in a folder is reported while the rest are indexed.

## Quickstart: library

```python
from docqa import Corpus

corpus = Corpus.open(".docqa")                      # creates the index if needed
for r in corpus.add(["docs/"]):                     # per-file results: added / updated / unchanged / error
    print(r.status, r.path, r.detail)

answer = corpus.ask("How long are tools lent for?")
print(answer.status)     # answered | not_in_document | unverified | error | out_of_scope | model_unavailable
print(answer.text)       # the answer with its citations, or "I don't know."
for c in answer.citations:
    print(c.chunk.source, c.page, c.chunk.section, c.quote)

follow_up = corpus.ask("and for power tools?", history=[("How long are tools lent for?", answer.answer)])
```

`Corpus.open(path, profile=None, embedder=None, llm=None, rebuild=False)`, then `.add(paths)`, `.remove(paths)`, `.sync(paths)`, `.sources()`, `.search(question, k)`, `.retrieve(question)` and `.ask(question, history=None, use_cache=False, offline_fallback=False)`.

## Formats and citations

| Format | Read with | Structure used | Cited as |
|---|---|---|---|
| PDF | PyMuPDF; RapidOCR at 300 dpi for pages with no text layer | numbered headings (`3.`, `3.1 Title`); running headers and footers removed | `[file.pdf, p. 12]` |
| Markdown | built-in | `#` headings | `[file.md, section Heading]` |
| Plain text | built-in | `#` headings if present, else blank-line paragraphs | `[file.txt, section Heading]` or `[file.txt]` |
| DOCX | python-docx | Heading *n* and Title styles; tables row by row | `[file.docx, section Heading]` |
| HTML | the standard library's `html.parser` | h1-h6; scripts, styles and similar skipped | `[file.html, section Heading]` |

- **A cited page is where the quote sits**, taken from the chunk's page spans, not from the model.
- **Several citations** of one file are merged: `[handbook.pdf, pp. 12, 13; faq.md, section Leave]`.
- **Running headers and footers** in PDFs are found generically: a line that sits at the top or bottom of at least half the pages (digits ignored, so "Page 3" matches "Page 4").
- **Sub-sections** are labelled with their parent: `section Rain Barrels (in Watering Rules)`.

## Profiles

A profile adds rules for one kind of document without changing the generic path. The hooks (`docqa/profiles/base.py`) are all no-ops by default:

| Hook | What it does |
|---|---|
| `doc_units(doc)` | split a document into labelled sub-documents (e.g. one per policy, memo, glossary term) |
| `refs(text)` | ids of other sub-documents a chunk names |
| `related(hits, chunks)` | chunks to add to the retrieved ones (e.g. amendments naming a retrieved policy) |
| `prompt_rules`, `subject`, `date_note` | extra rule lines and wording for the answering prompt |
| `priority(chunk)` | sentences shown first in the offline passage fallback |
| `ocr_fixes(text)` | fixes applied to OCR text after the generic letter-for-digit fixes |
| `scope_threshold` | the off-topic gate (off by default) |

One profile ships: **`policy_manual`**, for a policy manual of numbered orders (`GO-123` running page labels and numbered sections), memoranda and bulletins that amend them, a glossary and forms. It labels citations with the order or memo id (`[GO-123, p. 45]`), adds any memorandum that names a retrieved order, tells the model that a memorandum overrides the order it names from its effective date, and turns the off-topic gate on at 0.67. Under this profile the code reproduces the measured system exactly (see [Parity](#parity-with-the-measured-system)). Its README is [examples/policy-manual/README.md](examples/policy-manual/README.md).

```bash
docqa ingest manual.pdf --profile policy_manual --index .docqa-manual
docqa chat --index .docqa-manual          # the index remembers its profile
```

An index is built with one profile and one embedding model; opening it with another is an error unless you re-index with `--rebuild`. `DOCQA_PROFILE` sets the profile for a new index.

## Configuration

All settings are environment variables, read from `.env` too (see `.env.example`).

| Variable | Default | Meaning |
|---|---|---|
| `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` | | the OpenAI-compatible chat endpoint |
| `LLM_REASONING_EFFORT` | empty (not sent) | `low`, `medium`, `high` for reasoning models |
| `JUDGE_MODEL`, `JUDGE_REASONING_EFFORT` | the LLM's | the eval's judge |
| `EMBED_PROVIDER` | `local` | `local` (sentence-transformers) or `api` |
| `EMBED_MODEL` | `google/embeddinggemma-2` (`text-embedding-3-small` for `api`) | embedding model |
| `EMBED_BASE_URL`, `EMBED_API_KEY` | the LLM's | for `EMBED_PROVIDER=api` |
| `EMBED_DEVICE` | `auto` | `auto` (CUDA if available), `cuda` or `cpu` |
| `DOCQA_INDEX` | `.docqa` | the CLI's index folder |
| `DOCQA_PROFILE` | none | profile for a new index |
| `DOCQA_SCOPE_THRESHOLD` | the profile's (0 = off) | off-topic gate threshold |
| `DOCQA_TODAY` | today | the date the prompt states (pin it for reproducible evals) |
| `DOCQA_CACHE_DIR` | `.cache` | eval indexes, `chatbot.py` indexes and logs |

## How it works

load (per-format loader; OCR for image-only PDF pages) -> chunk (one chunk per section, ~300-word windows with 40 words of overlap inside long sections; each chunk keeps its file, label, section and page spans) -> index (embeddings plus a BM25 full-text index in one LanceDB table, with a manifest of file hashes) -> retrieve (hybrid search, k=10, plus the profile's related chunks) -> answer (JSON with verbatim quotes; each quote must be found in its excerpt, or the answer becomes "I don't know.").

**The answer contract.** The model returns `answerable`, `answer` and citations as (excerpt id, verbatim quote). Each quote must appear in its excerpt, ignoring case, whitespace, dash and quote styles, line-break hyphenation, and OCR look-alike glyphs (l/i/| and 1, o and 0, folded on both sides). A quote may skip text with an ellipsis if every piece is 3+ words and in order. If a quote can't be found, the user sees "I don't know." with a short note that an answer was found but couldn't be matched to the text, rather than an unverified answer. A malformed reply (invalid JSON, cut off, empty) is retried and, if it stays malformed, reported as "Service temporarily unavailable" (see "When something fails"). An abstention is a plain "I don't know." with no citation: nothing it could cite supports an answer.

**The prompt** states today's date, since documents often take effect on a date. A profile can add rules; the generic prompt has none beyond the answer contract.

**When something fails mid-session** (the CLI turns these on; in the library they are `ask()` options):

1. **A cached answer**, under an hour old, for the same question (after normalising case and punctuation) or a near-verbatim one. A near-verbatim hit needs cosine similarity of at least 0.97, the same top-3 retrieved chunks, and the same numbers in both questions. The cache lives in the index folder and is dropped whenever a file is added, changed or removed. With an embedding model other than EmbeddingGemma 2, only exact repeats are reused, since 0.97 was measured with it.
2. **If the model is unreachable,** the most relevant sentences from the retrieved chunks, chosen by embedding similarity, each with its citation, labelled as passages to read, not an answer.
3. **Otherwise,** "Service temporarily unavailable", with a reference code that is also logged with the full trace.

A malformed reply (invalid JSON, cut off, empty) is retried up to 3 attempts in all, with a larger token budget each time.

**The off-topic gate** declines a question ("I can't help with that request.") when its best cosine similarity to any chunk is below a threshold, without calling the model. It is off by default because a threshold is specific to a collection and an embedding model; `policy_manual` sets 0.67, and `DOCQA_SCOPE_THRESHOLD` overrides it.

## Evaluation harness

```bash
python eval/retrieval_eval.py --corpus docs/ --questions questions.jsonl         # retrieval only, no LLM
python eval/run_eval.py --corpus docs/ --questions questions.jsonl --repeats 3 --tag mine
python eval/run_eval.py --index .docqa --questions questions.jsonl --tag mine    # an existing index
python eval/cache_check.py --corpus docs/ --cases cache-cases.json               # cache traps, no LLM
python eval/scale_test.py --doc handbook.pdf --copies 6                          # ~1,000 pages, no LLM
python -m pytest -q                                                              # unit tests, no model needed
```

A questions file has one JSON object per line: `id`, `question`, `answerable`, `reference_answer`, and gold locations, either `"gold": [{"source": "handbook.pdf", "page": 12}, {"source": "faq.md", "section": "Leave"}]` or, for a one-document corpus, `"pages": [12]`. `run_eval.py` asks every question on its own and writes `results.jsonl` (every answer, citation, retrieved chunk and judge verdict, for re-grading by hand) and `summary.md`.

| Metric | What it checks | Why |
|---|---|---|
| **Correct** | Answerable: a separate judge call grades the answer against the reference (correct, partial, incorrect). Unanswerable: correct only if the system said "I don't know" and a second judge prompt finds no invented claim. | The headline number. |
| **Retrieval: all gold locations in context** | Every gold location is among the chunks given to the model. | Separates retrieval failures from answering failures. |
| **Cites a gold location** (sufficiency) | A verified citation lands on a gold location. With the quote check, the answer points at text that supports it. | The citation metric that counts. |
| *Diagnostic:* cites every gold location | Every gold location is cited. | Shows answers that quote only the decisive line. Not a target. |
| *Diagnostic:* cites only gold locations; citations outside the gold set | Citation noise, listed per question for a hand check. | |
| **Abstained on unanswerable (good) / answerable (bad)** | When it says "I don't know". | Both halves of "says when it doesn't know". |
| **Per-question failure stage** | Whether a wrong result came from retrieval, the quote check, the model abstaining, an unusable reply, or the judge. | Shows where to fix. |

All metrics are counts, not percentages: with 12 questions, one question moves a percentage by about 8 points.

## Results on a 172-page policy manual

All measurements below are on **a 172-page policy manual we tested on (not included)**, with the `policy_manual` profile: numbered orders, memoranda that amend them, a glossary, forms, and 9 scanned pages with no text layer. Two question sets of 12 each:

- **The original set:** 10 answerable, 2 unanswerable, built around retrieval traps (a fact on a scanned page, a memo that overrides an order, a look-alike rule in another section, an exception on the next page, a calculation from a rate table, a definition in the glossary, facts the document doesn't contain).
- **A held-out set** was written later by a separate agent with the same kinds of traps, without seeing the system or its results (9 answerable, 3 unanswerable). A verifier agent checked every reference answer, gold page and absence claim against the PDF. Four of its questions reuse evidence from the original set.

Measured on a laptop (RTX 5090 Laptop GPU, 24 GB) with the LLM served locally next to the embedding model. All runs: Muse Glimmer 30B at reasoning effort low, the same model as judge, 5 repeats per configuration unless noted. Counts are per run; a plain count means every run gave that count, otherwise the cell gives the mean and the range.

### Parity with the measured system

These results were measured before the code was restructured into this general package. Under `--profile policy_manual`, the restructured code gives the same 622 chunks (ids, labels, sections, text, page spans, references), the same retrieved chunk ids, and a **byte-identical answering prompt** (system and user message) for all 24 questions, checked by a parity script against the measured version with both indexes embedded on the CPU. An end-to-end run of the restructured code (Muse Glimmer 30B, both question sets, 2 runs each) then scored **12/12 and 12/12**, and the model's reply was word-for-word identical to the earlier final runs on all 24 questions. The only visible difference is deliberate: an abstention now shows a plain "I don't know." without the model's note and citations. So the numbers below apply to this code. The generic path (no profile) has not been evaluated end to end with an LLM; it has unit tests and a smoke test on synthetic documents.

### Before and after

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/correct-dark.png">
  <img alt="Bar chart: correct answers rise from 11 to 12 of 12 on the original set and from 10.2 to 12 of 12 on the held-out set" src="docs/img/correct-light.png" width="640">
</picture>

| | Original 12: baseline | Original 12: final | Held-out 12: baseline | Held-out 12: final |
|---|---|---|---|---|
| **Correct** | 11/12 | **12/12** | 10.2/12 mean (10-11) | **12/12** |
| Retrieval: all gold pages in context | 10/10 | 10/10 | 9/9 | 9/9 |
| Cites a gold page (sufficiency), answered questions only | 9/10 | 10/10 | 7.2/9 mean (7-8) | 9/9 |
| Cites every gold page (diagnostic) | 10/10 | 10/10 | 6/9 | 6/9 |
| Cites only gold pages (diagnostic) | 5/10 | 5/10 | 7.2/9 mean (7-8) | 6/9 |
| Cited pages outside the gold set, per run (diagnostic) | 4 of 15 | 5 of 18 | 0 of 10.4 mean (0 of 10-12) | 3 of 15 |
| Abstained on unanswerable (good) | 2/2 | 2/2 | 3/3 | 3/3 |
| Abstained on answerable (bad) | 1/10 | 0/10 | 1.8/9 mean (1-2) | 0/9 |
| Seconds per question | 3.3 | 4.9 | 3.3 | 4.9 |

- **Baseline:** k=5 and no date in the prompt. **Final:** today's date in the prompt, k=10, and the OCR look-alike folding in the quote check.
- **The held-out final score is in-sample.** Three held-out questions (h02, h04, h06) were fixed after they were seen failing, so 12/12 there is not an out-of-sample number. The held-out **baseline, 10.2/12, is the out-of-sample number**: it was measured before any change was aimed at that set.
- **Sufficiency counts answered questions only.** The baseline code could attach verified citations to an abstention, and its own summary counted them: it reported 10/10 and 8/9, because one abstention on each set cited a gold page. Counting only answers gives 9/10 and 7.2/9. Abstentions now carry no citation at all.
- **Repeats are not independent samples.** The final runs were word-for-word identical across all 5 repeats on both sets, so temperature 0 was repeatable there; only the baseline runs varied (in wording on 2 original and 7 held-out questions, and in verdict on the held-out set). Five identical runs are one result seen five times.
- **Latency and tokens:** the extra 1.6 s per question is the cost of k=10, which roughly doubles the excerpts. Over all 24 questions the answering prompt averages **1,122 tokens at k=5 and 1,988 at k=10**, with peaks of **1,432 and 2,451** (the model's own tokenizer, without the chat template): about 2% of its 131K window.
- **An earlier snapshot** of the final configuration also scored 12/12 and 12/12 in every one of 3 runs.

### Retrieval and the choice of k

Page-level recall with no LLM: a question counts when every gold page is among the pages of the top-k chunks.

| Setup | Original @3 | @5 | @10 | Held-out @3 | @5 | @10 |
|---|---|---|---|---|---|---|
| BM25 | 8/10 | 9/10 | 9/10 | 7/9 | 7/9 | 8/9 |
| Dense (question-answering prompt) | 9/10 | 9/10 | 10/10 | 8/9 | 8/9 | 9/9 |
| **Hybrid (used)** | 9/10 | **10/10** | 10/10 | 7/9 | **9/9** | 9/9 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/recall-dark.png">
  <img alt="Line charts of page-level recall at k=3, 5 and 10 for BM25, dense and hybrid search on both sets" src="docs/img/recall-light.png" width="640">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/cost-dark.png">
  <img alt="Bar charts: mean answer-prompt tokens 1,122 at k=5 and 1,988 at k=10; seconds per question 3.3 and 4.9" src="docs/img/cost-light.png" width="640">
</picture>

By this measure k=5 is enough, but page-level recall hides misses: another chunk on the gold page counts as a hit even when it isn't the one with the answer. End to end, two answers needed chunks ranked below 5:

- **h06:** the answer chunk ranked 10th, because the question and the document used different words for the same thing, which BM25 can't bridge (dense search alone ranked it 5th; the merge pulled it down). 0/5 correct at k=5, 5/5 at k=10.
- **q12:** the deciding chunk, a glossary definition, ranked 8th. 0/5 at k=5, 5/5 at k=10.

So **k=10**, the smallest round k that covers both. It is tight: h06's chunk sits exactly at 10. Weighting the merge toward dense search, or re-ranking the top 20, might allow a smaller k; neither was tested.

### What failed, and why

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/failures-dark.png">
  <img alt="Grid of runs correct for the four questions that ever failed, across baseline, date plus k=10, and final" src="docs/img/failures-light.png" width="640">
</picture>

Every failure was a wrong abstention: the system said "I don't know" to a question it should have answered. It never gave a wrong answer and never answered an unanswerable question. That is the trade-off the quote check is designed to make.

| Question | Failure | Mechanism | Fix | After |
|---|---|---|---|---|
| **h02** | 4/5 runs abstained | The prompt had no date. The model assumed an earlier year, so it ruled that a memo with a later effective date wasn't in force yet. | Today's date in the prompt | 5/5 |
| **h06** | 5/5 abstained | The answer chunk ranked 10th: the question and the document used different words. Page-level recall hid it, because another chunk on the same page was retrieved. | k=10 | 5/5 |
| **q12** | 5/5 abstained | The exception that decides the answer is written into one subsection and not repeated in the rule the question is about. At k=5 the model, at low, medium and high effort, declined to extend it. An independent reviewer agreed the text doesn't state the reference answer. | None aimed at it. k=10 brings in a glossary definition (rank 8) that excludes the case, and the model then answers correctly and cites it. | 5/5 |
| **h04** | 0/5 after k=10 (a regression) | The answer sat on a scanned page whose OCR read a leading "1." as "l.". The model quoted the corrected text, and the verbatim check rejected a true quote. | Fold OCR look-alike glyphs on both sides of the quote match | 5/5 |

Tried for q12 and rejected, one run each: adding each order's definitions section; reasoning effort medium and high; a prompt separating "fact missing" from "follows from the stated scope". None changed the abstention.

### Citations outside the gold pages

The question set's gold page lists are narrow: they name the page with the final fact, not every page of the supporting evidence. The final runs cite 8 pages outside the gold lists, the same 8 in every run. Each was read by hand, and none points at unrelated text:

| Kind | Cases | Verdict |
|---|---|---|
| The lead-in of the table or section being quoted, on the page before | 2 | Legitimate |
| A cross-reference that the reference answer itself mentions | 2 | Legitimate; the gold list is narrower than the reference |
| Evidence the gold list leaves out (the deciding definition; a waiver the answer depends on) | 2 | Legitimate; the gold list is incomplete |
| A look-alike rule, cited explicitly as a contrast | 2 | Accurate and labelled as a contrast; the closest to noise |

The held-out baseline cited nothing outside the gold lists, but answered fewer correctly; the extra citations came with k=10's extra context. A rule adding the preceding subsection as "see also" made "cites every gold page" complete on the saved results, but was fitted to the three cases it fixed and could add unrelated sections elsewhere, so it was rejected.

### A second model

The same prompt and excerpts with **Inkling 2 mini**, judged by Inkling at reasoning effort low throughout:

| | Muse, effort low | Inkling, effort low | Inkling, effort none |
|---|---|---|---|
| Final, original 12 | 12 | 12 | 10 |
| Final, held-out 12 | 12 | 11 (one judge "partial" that a hand check calls correct) | 12 |
| Baseline (k=5, no date), original 12 | 11 | 11 | 10 |
| Baseline, held-out 12 | 10.2 | 11 | 11 |
| LLM seconds per question | ~4.7 (estimated) | 2.2 | 1.2 |
| Output tokens per answer | — | 294 | ~130 |

- **At effort low, the changes help the second model too:** 11 and 11 at baseline, 12 and 11 (12 by hand) in the final configuration. At effort none the picture is mixed: the held-out set improves (11 to 12), the original set doesn't (10 and 10).
- **At effort none, Inkling made one arithmetic error with valid citations:** it quoted the right figures and combined them wrongly. The quote check proves that a quote exists in the document, not that it was applied correctly.
- **The Inkling judge also graded all of Muse's final answers correct (12/12),** a cross-check on the Muse self-judging used everywhere else.

### Other checks

- **About 1,000 pages** (`eval/scale_test.py`, the manual repeated 6 times, embeddings on the GPU): 1,032 pages became 3,732 chunks. First ingestion took **201 s**, including OCR of 54 scanned pages; reopening is near-instant. Retrieval takes **108 ms per question**; peak RAM was 3.1 GB. Re-measured on the restructured code: the same 3,732 chunks, **221 s** first ingestion (on a GPU running at a lower power limit that day), **97 ms** retrieval, 4.4 GB peak RAM. On the CPU alone, ingestion had not finished after 25 minutes, almost all of it embedding, so expect a long first ingestion without a GPU; after that the index makes it a one-time cost.
- **Answer cache** (`eval/cache_check.py`): 5 questions stored, then 5 trap variants looked up, each worded like a stored question but with a different answer (another role, another kind of record, another number). All 5 missed, including one that differed from a stored question only in a number and scored 0.981: the number guard stopped it. 2 of 5 rephrasings reused the cached answer.
- **Off-topic gate:** calibrated on this manual with EmbeddingGemma 2 on **28 on-topic questions** (the 24 eval questions plus follow-ups and borderline ones), which scored 0.733-0.877, and **12 off-topic ones**, which scored 0.530-0.609. 0.67 sits in the gap. An `in_scope` flag in the answer prompt also worked, but the extra instruction flipped the fragile q12 back to abstaining (0/3), so the gate became a separate embedding check.
- **The eval itself:** every baseline verdict was checked by hand, and a separate reviewer agent re-graded all 12 from the raw results and checked every quote against the PDF. It agreed on all 12 verdicts, found two metric bugs (fixed) and one judge reason that misstated an answer (the verdict stood). For the held-out set, one reference was loosened where the document is silent, and one question reworded so it no longer hinted at its answer.
- **Limits of the eval:** with 24 questions, these numbers show the failure modes, not a precise accuracy. The two biggest wins came from questions written after the original 12 were already passing.

## Design choices and their evidence

**LLM interface: any OpenAI-compatible chat endpoint.** It is the de facto standard (OpenAI, Gemini's OpenAI endpoint, OpenRouter, Groq, vLLM, Ollama, llama.cpp), so switching providers is three lines in `.env`. Reasoning effort low cut output tokens by ~60% on a test question with the same answer; medium and high didn't fix the hardest question (q12), so there was no evidence that more thinking helped. Temperature 0 and JSON output, so the code can check every citation.

**Embeddings: EmbeddingGemma 2**, open (Apache-2.0), ~740M parameters, multilingual, bfloat16 on the GPU and float32 on the CPU. Questions use its question-answering prompt; chunks are embedded as `title: <label, title, section> | text: ...`, so a chunk carries its document and section into the vector. Measured, not assumed: on the gold pages, dense search alone found every gold page for 10/10 questions at k=10, against 9/10 for BM25. It returns NaN or degraded vectors in float16 without an error (model card), so float16 is never used and every batch is checked for NaN.

**Vector store: LanceDB with hybrid search.** Questions mix exact terms (ids, defined terms) with paraphrase. Hybrid search, BM25 plus vectors merged by reciprocal rank, found every gold page for 10/10 at k=5 (9/9 on the held-out set), against 9/10 (7/9) for BM25 alone. LanceDB gives vector search, BM25, a hybrid query, metadata columns and on-disk storage in one embedded library, with no server and a light install. Alternatives compared: Chroma (~32 dependencies), Qdrant's local mode (needs a separate sparse model for keyword search), FAISS / hnswlib / usearch (index libraries: no metadata, keyword search or persistence), sqlite-vec plus FTS5 (a hand-written merge; some Python builds disable SQLite extensions). At ~4k chunks for 1,000 pages a brute-force NumPy search would be fast enough too; the choice is about not hand-building keyword search, storage and the merge.

**Retrieval rather than the whole document in context.** The test manual is ~104k tokens and 1,000 pages ~600k: beyond most models' context, and slow and costly per question.

**Section chunks.** One chunk per section keeps a rule and its exception together, even across a page break, and gives each chunk its citation label. Each chunk stores its page spans, so the cited page is where the quote sits. Text without structure falls back to ~300-word windows; on the test manual that happened only on the first 5 pages (cover, contents, introduction).

**OCR for image-only pages** (RapidOCR at 300 dpi, installed with pip alone). 200 dpi dropped a whole line on one scanned page. Letter-for-digit slips (`l5th`, `2o26`) are fixed only where a digit is adjacent.

**The related-chunk lookup** (in the policy profile: memoranda naming a retrieved order). Plain top-k can return a rule without the later memo that overrides it; any memo naming a retrieved order is added to the context.

**Quotes checked in code.** A confident wrong answer is worse than "I don't know", so an answer whose evidence can't be found word for word is withheld. The same quotes drive `--highlight`.

**Incremental multi-document index.** One table with a `source` column and a manifest of file hashes: adding or editing one file re-embeds only that file, then rebuilds the full-text index. The chunker version, profile and embedding model are recorded per file, so a changed setting can't serve a stale index.

## Limitations

- **One-word quotes** (a table cell such as a single name or amount) pass the check but prove little on their own.
- **The quote check proves a quote exists, not that it was applied correctly:** the second model at effort none combined correctly quoted figures into a wrong total.
- **The judge** is the system's own model for the main results; it was cross-checked by hand, by an independent reviewer and by the second model's judge for the reported runs, but not for every probe.
- **Scanned pages** can be cited but not highlighted, since they have no text layer to search; the output PDF notes the passage instead.
- **One question (q12) is fragile.** It passes only because k=10 brings in a definition. With that in context the model sits between "No" and "the text doesn't say": 4 of the 5 one-line prompt additions tried (an off-topic flag, several citation rules) each tipped it back to abstaining. This is why the policy profile's prompt is kept byte-identical.
- **Answers sometimes cite only the decisive line,** not the general rule next to it ("cites every gold page" 6/9 on the held-out set). Every such answer still cites a page that supports it. Several citation wordings, and higher reasoning effort, either broke q12 or didn't help, so the prompt is unchanged.
- **The fallback passages** can include a look-alike rule next to the answer; that's why they are labelled as passages, not an answer.
- **Thresholds were measured on one manual** with EmbeddingGemma 2 (the gate's 0.67 and the cache's 0.97). The gate is therefore off by default, and with another embedding model the cache reuses exact repeats only.
- **The generic path is untested end to end with an LLM.** Its chunking heuristics (numbered PDF headings, running-line detection) were checked on synthetic documents only; a PDF without numbered headings falls back to page windows, and a line like "2024 Annual Report" can be mistaken for a numbered heading.
- **Citation labels use the file name,** so two indexed files with the same name in different folders get the same label.

## License

MIT. See [LICENSE](LICENSE).
