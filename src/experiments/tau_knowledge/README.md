# tau_knowledge — banking_knowledge document representation 2x2 (prose vs facts)

Design: `PLAN-banking-facts.md` (repo root). Background and failure re-analysis of the earlier memory experiment: `experiment-notes/RESEARCH-banking-knowledge-2026-11-07.md`, `experiment-notes/RETRO-tau-memory.md`.

One independent variable: the content of the 698 knowledge-base documents. `facts` is every prose document rewritten into typed records (`schema.md`) with the same id, title and file name. The agent, prompt, tools and pipeline are identical across arms; only the directory the knowledge base is loaded from changes (`--retrieval-config-kwargs '{"documents_dir": ...}'`).

| arm | corpus | retrieval config |
|---|---|---|
| A | prose (`data/tau2/domains/banking_knowledge/documents`) | `openai_embeddings` |
| B | facts (`.../documents_facts`) | `openai_embeddings` |
| C | prose | `golden_retrieval` |
| D | facts | `golden_retrieval` |
| T | title-prepended prose (`.../documents_title`, control) | `openai_embeddings` |

Arm T exists because the dense index embeds `content` only: 81% of the "X: ..." titled documents never name X in their content, and the facts rewrite copies the product name into the content. T separates that title effect from the schema structure at zero LLM cost.

| file | role |
|---|---|
| `schema.md` | the facts schema (Product / Procedure / Tool / Other), frozen before task files were read |
| `make_facts.py` | prose -> facts corpus with one cached LLM call per document; validation that every tool token and number survives; `documents_facts_MANIFEST.json` |
| `make_title_corpus.py` | control corpus: prose with `# <title>` prepended to the content (arm T), no LLM call |
| `models.py` | model presets: (name, effort) -> litellm model id and the arguments that vendor accepts. Presets `haiku55` `sonnet55` `mini` `gpt54` `gpt52`, efforts `none low medium high` |
| `run_2x2.sh` | `smoke` (10 stratified tasks x 2 trials) and `main` (97 x 4) runs per arm A B C D T, seed 300. Agent and user simulator are presets (`AGENT`, `EFFORT`, `USERSIM`, `USER_EFFORT`; default Claude Haiku 5.5 without thinking for both) |
| `analysis.py` | 2x2 table, pass^k, flip rate, document recall, search and discoverable-tool calls, tokens, cost, wall-clock, paired bootstrap CIs for B-A, D-C, C-A, D-B |
| `tests/` | validator tests; the corpus-swap isolation tests live in `tests/test_domains/test_banking_knowledge/test_documents_dir.py` |

Core change behind it (tau2): `RetrievalVariant.documents_dir` + `resolve_variant(documents_dir=...)`, `get_knowledge_base(documents_dir)` (fails loudly on a missing or empty directory), `warm_kb_cache(documents_dir=...)` in the batch runner, and `get_or_create_docs` validating the in-process document cache against the knowledge base it is asked for (previously a warmed cache could serve another corpus to the search index).

Commands (repo root):

```bash
uv run --with pytest python -m pytest tests/test_domains/test_banking_knowledge/test_documents_dir.py src/experiments/tau_knowledge/tests -q
uv run python -m experiments.tau_knowledge.make_facts --limit 5          # format and unit-cost check
uv run python -m experiments.tau_knowledge.make_facts                    # all 698 docs, Claude Sonnet 5.5 unless --model says otherwise, cached
uv run python -m experiments.tau_knowledge.make_facts --validate-only    # re-check an existing facts dir
uv run python -m experiments.tau_knowledge.make_facts --show doc_bank_accounts_bank_accounts_\(general\)_001
uv run python -m experiments.tau_knowledge.make_title_corpus              # arm T corpus, instant
bash src/experiments/tau_knowledge/run_2x2.sh smoke A C                  # 40 sims on 10 stratified tasks, regime check (plan: A pass^1 >= 20%)
EFFORT=low bash src/experiments/tau_knowledge/run_2x2.sh smoke A C       # the same with adaptive thinking at low effort
AGENT=mini USERSIM=mini bash src/experiments/tau_knowledge/run_2x2.sh smoke A C   # the same on gpt-5.4-mini
bash src/experiments/tau_knowledge/run_2x2.sh main ALL                   # 1,552 sims (A B C D); add T for the title control (+388)
S=haiku55-none_haiku55-none                                              # <agent>-<effort>_<usersim>-<effort>, the suffix of every result directory
uv run python -m experiments.tau_knowledge.analysis A=data/simulations/bk_facts_main_A_$S/results.json B=data/simulations/bk_facts_main_B_$S/results.json C=data/simulations/bk_facts_main_C_$S/results.json D=data/simulations/bk_facts_main_D_$S/results.json --out experiment-notes/RESULTS-banking-facts.md
```

Minimal path (golden pair only, see `PLAN-banking-facts.md` "최소 경로"; its cost figures, about $17 for two trials and $31 for four, were estimated for gpt-5.4-mini):

```bash
uv run python -m experiments.tau_knowledge.make_facts --required-only      # 218 docs the tasks require
TRIALS=2 bash src/experiments/tau_knowledge/run_2x2.sh main C              # prose golden, 194 sims: base rate + unit cost
TRIALS=2 bash src/experiments/tau_knowledge/run_2x2.sh main D              # facts golden, if C >= 20%
uv run python -m experiments.tau_knowledge.analysis C=data/simulations/bk_facts_main_C_$S/results.json D=data/simulations/bk_facts_main_D_$S/results.json --out experiment-notes/RESULTS-banking-facts.md
TRIALS=4 bash src/experiments/tau_knowledge/run_2x2.sh main C D            # adds trials 3-4 only (resume by task, trial, seed)
```

Notes
- Models: pass a preset and an effort, not raw arguments. Claude 5.5 models reject `temperature` and what litellm makes of `reasoning_effort`, and for GPT-5 models litellm drops `temperature`; `models.py` holds the spelling each vendor accepts and `tests/test_models.py` checks the resulting requests against a mocked transport. Claude presets need `ANTHROPIC_API_KEY` in `.env`. Two calls stay on OpenAI whatever the preset: the dense retrieval embeddings (text-embedding-3-large) and tau2's NL-assertion judge (gpt-4.1). `make_facts.py` extracts with the `sonnet55` preset (Claude Sonnet 5.5 at low effort) unless `--model` says otherwise; its cost on that model has not been measured (the earlier estimates, about 1 cent for 5 documents, $6 for all 698 and $3 for the 218 required ones, were for gpt-5.4).
- `make_facts.py` exits 1 and lists the documents whose facts still miss a tool name or number after `--max-retries` (default 2). Inspect them with `--show`; `run_2x2.sh` runs `--validate-only` and refuses to start B/D while any document is missing or failing. The manifest is written beside the directory (`documents_facts_MANIFEST.json`), never inside it, because the knowledge base loads every `*.json` in the directory as a document.
- The facts corpus gets its own embedding cache entry (content hash), computed once by the runner's warm-up before the simulations start.
- `data/.facts_cache/` holds the raw LLM responses (gitignored); delete it to force re-extraction.
