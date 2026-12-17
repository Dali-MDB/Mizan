# Approach note

**Goal we optimised for:** an answer is only worth something if it is right *and* checkable. So the model
never writes a citation, and nothing leaves the workbench without a second model approving it against the text.

## What we built, and why

1. **Collection (www.joradp.dz only, 2020-01-01 → 2026-11-30).** 1,235 issues, FR + AR
   (`collection/download_jo.py`). A structure-aware parser (`rag/jo_chunker.py`) reads each issue's table of
   contents, splits it into texts and **one passage per article**, keeps the chapter heading, the text's type,
   number and date, the PDF page, and links each French text to its Arabic edition. It also extracts
   *repeals / amends / completes* between texts, so a passage carries its legal status on 30 Nov 2026.
   A QA report per issue (`rag/out/qa_*.csv`) lists what could not be parsed.
2. **Search.** Hybrid: `bge-m3` embeddings (one model for French and Arabic) + BM25 keywords, fused by RRF.
   Each search is also run *rewritten in the gazette's own style* by a small model, then fused.
3. **Agent.** One Executor (Qwen3.8-27B) with five request-agnostic tools (search, open a passage, read the
   user's document, list a document's requirements, assess clauses in batches). No branch per request type:
   the same loop answers, checks a contract clause by clause, or drafts.
4. **Proof.** Citations and passage IDs are built from the passages' metadata. A Judge (Gemma 4 31B, a
   different model family) checks each claim against the passages it cites and can send the answer back
   twice; timeouts or malformed verdicts never count as approval. In the interface every claim carries a
   numbered source; one click opens the gazette PDF at the right page with the passage highlighted.

## How we measured

Our own sets with known answers, scored by script (`legal-workbench/scripts/score.py`): answer, refusal,
recall/precision of the cited articles, language. `dev/test40` (26 questions, 7 documents, 7 briefs, FR + AR),
`dev/older15` (2020–2023 texts), `dev/edge` (14 refusals, injections, invented references), and a 31-question
retrieval set (`dev/retrieval_eval.json`). One change at a time, re-measured on the same sets.

| Change | Before → after |
| --- | --- |
| Query rewriting in the gazette's style (retrieval set, top 8) | found 71 % → 77 %, MRR 0.45 → 0.51 |
| Temperature 0.2 → 0 | test40 stopped swinging by 2–3 tasks between identical runs |
| Re-parsed collection (Arabic digit-order fix) | older15: 12/15 → 14/15, 2× fewer tokens; test40: 40/40 → 35/40 |
| Chapter heading shown to the Executor and the Judge | test40: 35/40 → 36/40 (the lost document task came back) |
| Edge cases | 14/14 |

We kept the re-parsed collection: it fixed wrong article numbers in Arabic that the old one got right only
on the texts in test40, and it was clearly better on texts we had not tuned on (older15).

## What did not work

- **Scanning uploaded PDFs for "active content" byte patterns** refused legitimate files (compressed streams
  match by chance; 3 of 300 gazette issues). Replaced by a structural check of the PDF's actions.
- **Rewrites alone** (without the original query) lost Arabic hits: the small model sometimes "adds" what
  the law probably says. Fusing both keeps the original's hits.
- **Remaining known issue:** a few 2025–26 Arabic issues still have lines with reversed digits (e.g. an
  article number read backwards); the Judge then rejects the passage, so the cost is a refusal, not a wrong answer.

## Readings that shaped it

- *Liu et al. 2023, Verifiability in generative search*: fluent answers are often unsupported, so the
  interface shows a source on every claim and we score cited-article precision, not only answers.
- *Gao et al. 2023, ALCE*: citation support must be checked → the Judge checks each claim against its passage.
- *Min et al. 2023, FActScore*: judge long outputs claim by claim → the Judge's verdict is per claim.
- *Koreeda & Manning 2021, ContractNLI*: test a contract against the exact clause and its exceptions → the
  check workflow lists the law's requirements, then assesses the document clause by clause.
- *Abu Shairah et al. 2025, ALARB*: in Arabic statutory law, finding the article is not applying it → the
  Judge sees the chapter and the passage, not only the article number, and answers stay in the task's language.
