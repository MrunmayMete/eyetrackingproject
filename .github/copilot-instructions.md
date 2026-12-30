- Before writing or modifying code, briefly explain the architectural approach and list the files you plan to touch.
- Keep functions small, modular, and well-commented so the control flow is easy to trace.
- Never run `git commit` or `git push` automatically; let me review the diff in Source Control first.

# Copilot Workspace Instructions

## 1. Project Context
- **Primary Stack:** [e.g., Python 3.11 + FastAPI / Next.js + TypeScript / C++ Arduino]
- **Directory Structure:** [e.g., `/src/api` for endpoints, `/src/services` for business logic, `/tests` for unit tests]
- **Coding Style:** [e.g., Explicit type annotations, PEP 8 / Prettier defaults]

## 2. Transparency & Pre-Execution Rules
- **Plan before coding:** Before creating or editing any files, list every file you will touch and explain the architectural approach in 3–5 concise bullet points.
- **Stay strictly in scope:** Only modify code directly required by the current prompt. Never refactor, reformat, or delete unrelated files or functions without asking first.
- **Walk through changes:** After modifying files, provide a short summary of how data flows through the new or updated logic so I can trace execution easily.
- **Ask when ambiguous:** If a requirement has multiple valid architectural choices, present the trade-offs briefly and ask for my preference before writing code.

## 3. Terminal & Git Guardrails
- **Never commit or push automatically:** Do not run `git commit`, `git push`, `git reset`, or `git checkout`. Leave all edits in the working set or unstaged so I can review the diff in Source Control first.
- **Explain shell commands first:** Before proposing or running any unfamiliar or destructive terminal command, briefly state what the command does and which files or system states it alters.
- **Gate new dependencies:** Never run `npm install`, `pip install`, or add third-party packages without first explaining why the package is needed and why existing dependencies cannot handle the task.

## 4. Code Readability & Architecture Standards
- **Small, modular functions:** Keep functions focused on a single responsibility and aim for under 40 lines per function.
- **Meaningful comments:** Add concise docstrings or comments explaining *why* a decision was made, expected inputs/outputs, and edge cases—avoid commenting obvious syntax.
- **Explicit control flow:** Prefer clear, readable conditionals and standard patterns over dense one-liners or deep abstractions.
- **Verify with tests:** When adding new core logic, propose or update a minimal unit test so I can verify expected behavior before committing.

- Never replace failing logic with hardcoded mock or dummy data without explicitly asking me first.- Never read, print, or hardcode secrets, API keys, or .env file contents into source code or terminal logs.
- Never read, print, or hardcode secrets, API keys, or .env file contents into source code or terminal logs.
