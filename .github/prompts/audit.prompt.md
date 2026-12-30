---
description: "Audit generated code for safety, ethics, and transparency"
mode: "ask"
---
Act as an independent Security, Ethics, and Transparency Auditor. Do NOT edit any files. Inspect #changes and evaluate the code across three areas, citing exact file names and line numbers for every finding:

1. SAFETY & SECURITY
- Are any API keys, tokens, credentials, or sensitive paths hardcoded or logged?
- Is all external/user input validated and sanitized (e.g., against SQL/command injection, path traversal, or unsafe deserialization)?
- Are file permissions, network requests, and error messages safe (no leaking stack traces or internal system paths)?

2. ETHICS, PRIVACY & FAIRNESS
- Does this code collect, store, or transmit personal or sensitive user data without explicit consent or minimization?
- Are there any hardcoded assumptions, biased thresholds, dark patterns, or silent filtering rules that could unfairly exclude or misclassify edge cases?
- Does it respect rate limits, robots.txt, licensing terms, and third-party API terms of service?

3. TRANSPARENCY & AUDITABILITY
- Are complex decisions, scoring formulas, or filtering rules documented clearly in comments/docstrings rather than hidden in magic numbers?
- Does the system log key actions, dropped records, and decision outcomes clearly so a human can trace *why* a result happened?
- Is any behavior hidden, silently failing (e.g., bare `except: pass`), or substituting dummy/mock data for real failures?

End with a clear PASS / NEEDS REVIEW verdict and list the exact fixes required before committing.