# Contributing to TicketIQ

Thank you for your interest in contributing to **TicketIQ**! Contributions from independent developers—including code, tests, bug fixes, retrieval benchmarks, and documentation improvements—are welcome.

## Where to Start

Before writing code, review the project design and roadmap so your changes align with the architecture:

- [README.md](README.md) — Project overview, system diagram, and 5-phase checklist
- [docs/architecture.md](docs/architecture.md) — System architecture specification
- [docs/phases.md](docs/phases.md) — Detailed breakdown of Phases 1–5 and acceptance criteria
- [ml/data/README.md](ml/data/README.md) — Dataset schema and data cleaning rules

## Local Development Setup

1. Clone your fork (see [Pull Request Workflow](#pull-request-workflow) below) and enter the repository:
   ```bash
   cd ticketiq
   ```
2. Create and activate a Python virtual environment (Python 3.11+):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python3 -m pip install --upgrade pip
   ```
3. Install ML baseline dependencies:
   ```bash
   pip install -r ml/requirements.txt
   ```
4. If you update Markdown planning/architecture docs under `docs/`, rebuild the generated HTML and PDF outputs (requires `markdown` and `pygments`):
   ```bash
   python3 scripts/build_docs_and_pdfs.py
   ```

## Areas Needing Contributions

Look at [docs/phases.md](docs/phases.md) for active roadmap items, including:

- **Phase 1 (ML Classifier)**: Text preprocessing utilities, `all-MiniLM-L6-v2` embedding classifier comparison, confusion matrix evaluation, and automated `pytest` tests for `ml/train.py`.
- **Phase 2 (Vector Search)**: PostgreSQL + `pgvector` schema migration, batch ingestion script (`scripts/ingest_historical_tickets.py`), and Hit@3 retrieval evaluation.
- **Phase 3 (FastAPI + RAG)**: FastAPI application layout, OAuth2/JWT RBAC, grounded LangChain + Gemini resolution endpoints, and mocked `pytest` integration tests.
- **Phase 4 (Flutter Dashboard)**: Support agent queue UI, ticket triage badges, and resolution suggestion flow.
- **Documentation & Tooling**: Unit test setup, CI workflow (`.github/workflows/`), and clarifications to setup instructions.

## Pull Request Workflow

Use the standard GitHub Fork & Pull Request model:

1. **Fork the repository** on GitHub (`Ad895731/ticketiq`) to your own GitHub account.
2. **Clone your fork** locally and add `upstream` so you can stay synced:
   ```bash
   git clone https://github.com/<your-username>/ticketiq.git
   cd ticketiq
   git remote add upstream https://github.com/Ad895731/ticketiq.git
   ```
3. **Create a dedicated branch** from an up-to-date `main`:
   ```bash
   git checkout main
   git pull upstream main
   git checkout -b feat/short-descriptive-name
   ```
4. **Make focused, meaningful changes**:
   - Keep each PR scoped to one feature, bug fix, test suite, or documentation improvement.
   - Follow `.gitignore` rules—do not commit raw datasets (`ml/data/raw/`), model binaries (`.joblib`, `.pkl`), or `.env` secrets.
   - Add or update tests and verify everything runs locally before committing.
5. **Commit and push** your branch to your fork:
   ```bash
   git add <changed-files>
   git commit -m "feat: concise summary of your change"
   git push -u origin feat/short-descriptive-name
   ```
6. **Open a Pull Request** on GitHub from `<your-username>:feat/short-descriptive-name` into `Ad895731:main`, and fill out the PR template checklist with how you tested the change.

## License

By contributing to TicketIQ, you agree that your contributions will be licensed under the [MIT License](LICENSE).
