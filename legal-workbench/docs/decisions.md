# Decisions

| # | Topic | Decision | Source | Date |
| --- | --- | --- | --- | --- |
| Q1 | Error / refusal format | Default: `refused: true`, one sentence, empty citations and passages | Pending organizers | |
| Q2 | Request kinds | Default: open-ended, any fields, `id` always present | Pending organizers | |
| Q3 | Volume and attachment types | Default: up to 60 tasks; PDF, DOCX, TXT | Pending organizers | |
| Q4 | Sample chunks | Received: 238 Arabic chunks, 62 texts, JO 2026 issues 17 and 57 (`data/chunks_ar.jsonl`). `Chunk` in `contracts.py` now uses Team 2's field names. | Team 2 | 2026-12-11 |
| Q5 | Chunk metadata | Every chunk has `text_id`, `text_type`, `text_title`; article chunks have `article`. `text_number` is missing on 38 article chunks (arrêtés): the citation then uses the dated title. One chunk = one article in the sample (`part`/`parts` = 1). | Team 2 sample | 2026-12-11 |
| Q6 | Access to Team 2 | Their `rag/retrieval.py` in-process over the full indexed collection (`rag.mode: collection`); the sample file stays for tests | Team 1 | 2026-12-11 |
| Q7 | Attachment parsing | Default: local `pypdf` / `python-docx` | Pending Team 2 | |
| Q8 | Models | Executor Qwen3.8-27B, Judge Gemma 4 31B, fast Qwen3.5-9B | Team 1 | |
