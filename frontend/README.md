# Frontend

Two single-file pages, no build step. The backend serves them (`backend/`, `uvicorn ... --port 8000`).

| Page | URL | What it does |
| --- | --- | --- |
| `mizan-workbench.html` | `/` | Sign-in and onboarding; the chat in French or Arabic. Answers are structured (headings, lists, bold), each claim carries a numbered source, and one click opens the gazette PDF at the cited page with the passage highlighted. Documents (PDF, Word) can be attached to be checked. Each answer, or the whole conversation, can be saved as a PDF; a drafted document (internal rules, a policy, a contract) can also be downloaded as a document ready to review and sign, with its legal basis in an annex. Before the first question, "Sujets du moment" shows the legal domains asked about the most, with AI-suggested questions to start from. Admins get a "Tableau de bord" button to `/admin`. |
| `mizan-admin.html` | `/admin` | Moderation dashboard, for administrators only (`MIZAN_ADMINS` in `backend/.env`). What users ask about (legal domains, with rising ones marked), charts of flagged requests (per day, category, severity, review status, most-flagged users), the users to review with their e-mail and IP addresses, each request to confirm or dismiss, and the reports prepared for the authorities. Nothing is sent automatically. |

Other files:

- `logo.svg`, `logo.png`: the Mizan logo.
- The PDF report template (from the design team) lives in `backend/mizan_api/pdf/`.

Everything the pages show from users or models is inserted as text, never as HTML: the chat's Markdown is
rendered by a small escaping renderer, and the dashboard builds its nodes with `textContent`.
