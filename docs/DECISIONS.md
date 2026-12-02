# Decisions log

Format: decision | chosen | rejected | why.

- Account | AWS Free plan (project-based sign-in), never upgraded | Paid plan | Free plan cannot be charged; worst case credits run out.
- Identity | CLI profile clinical-nlp via aws login, role AccountFullAccessRole | IAM user with keys | The account is managed; org policy blocks IAM login profiles.
- Region | us-east-2 (project home region) | us-east-1 | Home region avoids regional restrictions; to be confirmed in Phase 4.
- Compute | Lambda container image behind a function URL | EC2, Fargate, App Runner | Only option that scales to zero.
- Abuse control | API key header + 50,000-char input limit + invocation alarm | Reserved concurrency | Account limit is 10, so reservation is not possible.
- SHAP | Off on AWS (DISABLE_SHAP=1) | On | Broken in containers and slow on CPU.
- Python | 3.12 for image, venv and CI | 3.10 | 3.10 reached end of life Oct 2026.
- Pin: pandas==2.3.3 | pandas 3.x needs numpy 2, which breaks the pinned stack.
- Pin: scipy==1.13.1 | 1.10.1 has no Python 3.12 wheels.
- Pin: huggingface-hub<2.0 (1.33.0 tested) | transformers 5.12.1 and tokenizers require it.
- Pin: spacy==3.7.5 must be re-pinned AFTER PyRuSH | PyRuSH pulls spacy 3.8, which breaks the scispaCy 0.5.4 models.
- Imports | mlflow, matplotlib, shap to become lazy imports in src | Shipping them in the image | The API import chain loads them at module level; keeps the image small.
- Lint | ruff pinned to 0.17.6, CI gate on src/ and tests/, ignoring only F401 | continue-on-error and unpinned ruff | The masked step hid 37 errors; a new ruff release must not turn CI red by itself.
- Lint | F401 (unused imports) stays ignored | Removing them | Test patch targets and re-exports can depend on them.
- Lint | BLE001 marked noqa on the API error handlers | Rewriting error handling | They log and return a 500 on purpose.
- CI | shap not installed in CI | Installing it | Tests never import it, and it needs numpy 2.
- CI | Re-pin spacy/thinc/blis/confection/weasel after PyRuSH | Trusting the install order | PyRuSH 1.0.13 pulls spaCy 3.8.18 on Python 3.12 (seen in the CI log).
