# constitution-pk-rag-chatbot

A chatbot that answers questions about the 1973 Constitution of Pakistan using only
the Constitution's text, and shows the exact article behind every answer.
It provides information only, not legal advice.

## Architecture
(Paste the architecture diagram here.)

## Quick start
```bash
cp .env.example .env        # then fill in your keys
make setup                  # install packages and git hooks
make artifacts              # parse, chunk, index, train (run once, before the app)
make serve                  # API on http://localhost:8000
make ui                     # Streamlit UI on http://localhost:8501
```

## Commands
See the Makefile. `make test`, `make lint`, `make eval` (testing phase only).

## Team
- Member 1: Muhammad Yar Khan
- Member 2: Zain Ul Hadi
