# Questions to send in hour 1

Record every answer in `docs/decisions.md`. Until an answer arrives, build on the default.

## To the organizers

**Q1. Errors and refusals.** What should an entry in `answers.json` look like when we refuse a request or cannot produce a verified answer? Can `answer` be empty when `refused` is `true`? Is there an official error field, or must we use only `id`, `answer`, `refused`, `citations`, `passages`?
*Default:* `refused: true`, a one-sentence explanation in the request language, empty `citations` and `passages`.

**Q2. Request kinds.** Besides legal questions, document analysis and drafting, what other kinds of request can appear in `tasks.json`? Could you share one example entry of each, with the exact field names?
*Default:* any fields are possible; every entry has an `id`.

**Q3. Volume.** Roughly how many tasks will the 45-minute run contain? Are attached files only PDF, or also DOCX/TXT? Can PDFs be scanned images?
*Default:* up to 60 tasks; PDF, DOCX, TXT; scanned PDFs are refused.

## To Team 2

**Q4. Sample chunks.** Could you send 5 to 10 chunks in your exact final format? Please include one Arabic chunk, and one article that is split across two or more chunks.

**Q5. Chunk metadata.** Does every chunk carry: a stable chunk ID, the text, the language, the law title, the law number (e.g. `90-11`), the law type, the article number(s) it covers, and its position inside the article? Our citations are built only from these fields, so the law number and article numbers are essential.

**Q6. Access.** How will we query you: an HTTP endpoint, a Python function we import, or a chunks file (JSONL) that we index ourselves? If HTTP: URL, request and response format, expected latency. Will chunk IDs stay stable until the competition?

**Q7. Attachments.** Do you parse PDFs only for the corpus, or can we send you task attachments (`files/d01.pdf`) to parse? If not, we will parse them ourselves with `pypdf`.

Our expected chunk format (Pydantic, `wb/contracts.py`):

```json
{
  "chunk_id": "loi-90-11_a39_c0",
  "text": "...",
  "language": "fr",
  "law_title": "Loi n° 90-11 du 21 avril 1990 relative aux relations de travail",
  "law_number": "90-11",
  "law_type": "loi",
  "article_numbers": ["39"],
  "position": 0
}
```

## Inside Team 1

**Q8. Models and keys.** Executor: `Qwen/Qwen3.8-27B`. Judge: `google/gemma-4-31B`. Fast model: `Qwen/Qwen3.5-9B`. Run `python scripts/check_models.py` to confirm that all three answer and that the Executor model returns tool calls.

## Follow-up to Team 2, after their sample (2026-12-11)

**F1. French.** The sample is Arabic only. Will there be French chunks, with the same fields and `lang: "fr"`? Do Arabic and French versions of the same text share a `text_id`?

**F2. Text extraction artefacts.** 98 of 238 chunks contain words broken by a space (`الماد ة`, `مؤر خ`, `ا لأحكام`), and parentheses are reversed (`)الفقرة 2(`). This hurts keyword search and shows up in citations built from `text_title`. Can the extraction be fixed, or can you add a normalized text field?

**F3. Long articles.** Every article in the sample is one chunk (`parts` = 1), up to about 2,000 characters. Will long articles be split in the full corpus, and if so, will `part` / `parts` always be filled?

**F4. Search access.** Will you expose search over these chunks (endpoint or function), or should we index the JSONL ourselves? Will the `id` values stay stable until the competition?

**F5. Corpus size.** How many issues and chunks will the full corpus have? The sample covers JO 2026 issues 17 and 57 only.

## To the organizers, after the sample

**Q9. Citation language.** The corpus is in Arabic, so citations built from it are in Arabic (`مرسوم تنفيذي رقم 26-107`, `المادة 1`). For a question in French or English, is an Arabic citation acceptable, or must `citations` be in the request language?
