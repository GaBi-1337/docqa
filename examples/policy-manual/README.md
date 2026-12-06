# Example: the `policy_manual` profile

The profile for a policy manual laid out as numbered orders, with memoranda that amend them, a glossary and forms. docqa was first built for, and measured on, one such manual (172 pages, not included). The profile is `docqa/profiles/policy_manual.py`.

## What the profile expects

A PDF in which:

- each page starts with a running header whose first line ends in "Policy Manual" and whose second line is the section label, e.g. `GO-202  Pay and Allowances` (a "Page N" footer is removed);
- an order's sections are numbered (`1. Purpose`, `4.2 Rates`);
- an appendix holds memoranda and training bulletins headed `Memorandum 2030-01` / `Training Bulletin 2030-02`, each with a `Subject:` line, which name the orders they change (`GO-202`, `General Order 202`);
- a page labelled `Glossary` lists `Term: definition` entries, and forms start with `FORM 12-A`.

What it changes, against the generic path:

| | Generic | `policy_manual` |
|---|---|---|
| Chunks | sections by numbered heading, per file | one sub-document per order (split at numbered headings), memorandum, bulletin, glossary term and form; other pages fall back to page windows |
| Citation label | the file name | the order or memo id: `[GO-202, p. 31]`, `[Memorandum 2030-01, p. 160]` |
| Retrieval | top 10 | top 10, plus every memorandum or bulletin that names a retrieved order |
| Prompt | generic rules, "Today's date is ..." | adds "A memorandum or training bulletin overrides the General Order it names, from its effective date ..." and "A memorandum applies from its effective date." |
| Off-topic gate | off | 0.67 |
| Offline passages | by similarity | memoranda first |
| OCR fixes | letter-for-digit next to digits | also `Go-205` -> `GO-205`, `0rder` -> `Order` |

Under this profile the answering prompt is the original prompt byte for byte. That matters: one question (q12) flips from a correct "No" to "I don't know" with 4 of the 5 one-line prompt additions tried, so any prompt change needs a full re-run of both question sets.

## Running it on your own copy

```bash
docqa ingest /path/to/manual.pdf --profile policy_manual --index .docqa-manual
docqa chat --index .docqa-manual --highlight
docqa ask "Does a memo change the rate in GO-202?" --index .docqa-manual --json
python chatbot.py /path/to/manual.pdf --profile policy_manual     # the original one-document interface
```

The first ingestion of a 172-page manual takes under a minute on a GPU, and several minutes on the CPU (almost all of it embedding); later runs reuse the index. Keep the PDF and any question files with their answers out of version control.

## Evaluating it on your own copy

Write a question file (one JSON object per line: `id`, `question`, `answerable`, `pages` or `gold`, `reference_answer`; see `eval/common.py`), then:

```bash
python eval/retrieval_eval.py --corpus manual.pdf --profile policy_manual --questions my-questions.jsonl
python eval/run_eval.py --corpus manual.pdf --profile policy_manual --questions my-questions.jsonl --repeats 3 --tag mine
python eval/scale_test.py --doc manual.pdf --profile policy_manual --copies 6
```

## Parity with the measured code

The results in the main README were measured with the earlier single-manual version of this code. A parity check confirmed that the general code with this profile behaves identically, with no LLM call (the model was replaced by a recorder of the prompt it would receive).


Result (both sides embedded on the CPU, `DOCQA_TODAY=2026-11-20`): the same 622 chunks (ids, labels, sections, text, page spans, references), and for every question:

| question | chunks given to the model | chunk texts | retrieved chunk ids | answer prompt (system + user) |
|---|---|---|---|---|
| q01 | 10 | identical | identical | identical |
| q02 | 10 | identical | identical | identical |
| q03 | 10 | identical | identical | identical |
| q04 | 10 | identical | identical | identical |
| q05 | 10 | identical | identical | identical |
| q06 | 10 | identical | identical | identical |
| q07 | 10 | identical | identical | identical |
| q08 | 10 | identical | identical | identical |
| q09 | 10 | identical | identical | identical |
| q10 | 10 | identical | identical | identical |
| q11 | 10 | identical | identical | identical |
| q12 | 10 | identical | identical | identical |
| h01 | 10 | identical | identical | identical |
| h02 | 10 | identical | identical | identical |
| h03 | 10 | identical | identical | identical |
| h04 | 11 | identical | identical | identical |
| h05 | 10 | identical | identical | identical |
| h06 | 10 | identical | identical | identical |
| h07 | 10 | identical | identical | identical |
| h08 | 10 | identical | identical | identical |
| h09 | 10 | identical | identical | identical |
| h10 | 10 | identical | identical | identical |
| h11 | 10 | identical | identical | identical |
| h12 | 10 | identical | identical | identical |

An end-to-end run of the restructured code with this profile (Muse Glimmer 30B, both question sets, 2 runs each) then scored 12/12 and 12/12, with the model's replies word-for-word identical to the earlier runs.
