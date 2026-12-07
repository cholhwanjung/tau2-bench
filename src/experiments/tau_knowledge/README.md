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
- Prompt caching: the Claude presets add `cache_control_injection_points`, with which litellm marks the system prompt (the tool definitions come before it, so they are covered) and the last message of every request. tau2 saves each reply's `raw_data`, so the cache counts are in the results file without a core change: `raw_data.usage.cache_read_input_tokens`, `cache_creation_input_tokens` and `prompt_tokens_details.cached_tokens`; `usage.prompt_tokens` is the sum of fresh, read and written tokens. Checked against a mocked transport only (`tests/test_models.py`); the first live check is the stage 0 run below.
- `make_facts.py` exits 1 and lists the documents whose facts still miss a tool name or number after `--max-retries` (default 2). Inspect them with `--show`; `run_2x2.sh` runs `--validate-only` and refuses to start B/D while any document is missing or failing. The manifest is written beside the directory (`documents_facts_MANIFEST.json`), never inside it, because the knowledge base loads every `*.json` in the directory as a document.
- The facts corpus gets its own embedding cache entry (content hash), computed once by the runner's warm-up before the simulations start.
- `data/.facts_cache/` holds the raw LLM responses (gitignored); delete it to force re-extraction.

## Ontology of the knowledge base, its card and scoped search

Design: `PLAN-banking-ontology-plan-cache.md` (repo root), stage 1. The ontology is built from the 698 documents only; no task file is read. Rules over document ids, titles and tool names give the backbone (families, products, tools, candidate procedure documents); a language model fills the slots of Procedure and Tool records for the candidate documents and nothing else. `competency_questions.json` was frozen before the build and names every check.

| file | role |
|---|---|
| `split.json` | train 22 / test 66 / unpassable 9 tasks (seed 0). Everything that is built or tuned may use the train tasks only |
| `competency_questions.json` | requirements, the ten competency questions with their checks, and the human audit protocol; the ontology records this file's sha256 |
| `ontology.py` | `backbone` (rules), `extract` (records of the candidate documents through `make_facts.py`), `build` (`ontology.json` and `checks.json`; exits 1 if an exhaustive check fails) |
| `ontology_audit.py`, `audit_sheet.html` | `sheet` writes the page a person fills in (30 sampled documents, six judgments each, exported as JSON); `score` turns the export into accuracy against the 90% bar |
| `ontology_retrieval.py` | the ontology card for the system prompt and ontology-scoped `KB_search` |
| `result_formats.py` | search-result formats for the scoped `KB_search` (`pointer`, `top3`, `records`, `listed`, `when`, `when_rule`) and the `KB_open` tool that reads documents by ID; `when_rule` also states in the policy and the tool descriptions how to read a result without document text |
| `when_lines.py` | `write` (billed): one line per document saying in which situation to read it, written per family from the documents and the ontology only (`when.json` in the ontology directory); the format `when` shows it in search results |
| `tests/test_ontology.py` | rules, record parser, every check failing on a broken fact, audit score, scoping, the retrieval hook |
| `tests/test_result_formats.py` | what each format shows on a first and a repeated search, what `KB_open` returns, which formats get the tool, the full-text budget, the retrieval hook |

Core change behind it (tau2): `RetrievalVariant.ontology_dir` + `resolve_variant(ontology_dir=...)`. With it `build_policy` appends the card to the policy and `build_tools` wraps the `KB_search` pipeline. The tools and the number of results are those of the baseline. `RetrievalVariant.result_format` + `resolve_variant(result_format=...)` swaps that wrapper for one that shows less text per search, and for `top3` and `records` the toolkit gains `KB_open`.

```bash
uv run python -m experiments.tau_knowledge.ontology backbone                # counts from the rules, no LLM call
uv run python -m experiments.tau_knowledge.ontology extract                 # billed: 60 candidate documents, Claude Sonnet 5.5, cached
uv run python -m experiments.tau_knowledge.ontology build                   # ontology.json + checks.json, no LLM call
uv run python -m experiments.tau_knowledge.ontology_audit sheet             # experiment-notes/audit/ontology_audit_sheet_first.html
uv run python -m experiments.tau_knowledge.ontology_audit score experiment-notes/audit/ontology_audit_judgments_first.json
uv run python -m experiments.tau_knowledge.ontology_retrieval               # print the card
```

An arm with the ontology is the baseline arm plus one kwarg:

```bash
--retrieval-config openai_embeddings --retrieval-config-kwargs '{"ontology_dir": "data/tau2/domains/banking_knowledge/ontology"}'
```

Notes
- Outputs live in `data/tau2/domains/banking_knowledge/ontology/`: `procedure_facts/` (one record file per candidate document) with `procedure_facts_MANIFEST.json` beside it, `ontology.json`, `checks.json`. The extraction of the 60 documents cost $0.99 on 2026-12-02 (129k input and 73k output tokens).
- The audit judges the extracted records, so a new extraction needs a new audit: the sheet's key includes a hash of the records, and judgments saved for other records do not load into it. `--reserve` writes the sheet for the 30 reserve documents, which are audited only after a miss.
- The card names no tool. Scoped search changes results only when a query names a product exactly as the card writes it: among the top results, documents of other products give way to documents of the named product, at most five of them and lowest-ranked first. Documents that belong to no product (general topics, procedures) keep their place. The rule was chosen on the train tasks; the measurement is `experiment-notes/scripts/scope_recall_train_2026-12-02.py`.
- A result format changes what a search shows, not which documents it returns (`"result_format"` next to `"ontology_dir"` in the kwargs; arms `A1P`, `A1T`, `A1R` of `run_plan_cache.sh`; `A2T` is `A2` with `top3`). `pointer`: a document the conversation has already received comes back as its ontology line and a note. `top3`: that, and only the first three documents of a search come with their text; the others are listed by title and ontology line and `KB_open` returns their text. `records`: no document text in search results; a document with procedure records shows them, the others are listed, and `KB_open` returns the original text. `"full_text_budget": N` next to a format delays it: results stay in full, repeats included, until the conversation has received N characters of document text, and the format applies from the next search on. What a conversation has received is kept on its pipeline (tau2 builds one environment per conversation); `KB_search` and `KB_open` only read, so the grader's replay skips them.

## Runs and analysis for the ontology and plan-cache experiment

Design: `PLAN-banking-ontology-plan-cache.md`, stages 0, 2, 3 and 4. Capability is varied by model size, not by effort: the small model (`haiku55`) runs the arms; the large model (`sonnet55`) solves the train tasks, its passing runs seed the plan cache, and it gives the baseline `S0`. Both use one effort. Arms: `G` golden retrieval (the oracle of stage 0 and the setting in which the large model collects successes), `A0` baseline (`openai_embeddings`), `A1` the baseline plus the ontology card and scoped search. `A2` is `A1` plus the plan cache, `R1` is `A1` plus the raw replay of one train conversation (the control for `A2`); the script refuses both until their stores are built. `A2V` is `A2` on plan cache v2 (`$PLAN_CACHE_V2`, default `$PLAN_CACHE-v2`, built with `--v2`), `A2VT` is `A2V` with `top3` after 125,000 characters (`full_text_budget`), and `A2V-NAME` is `A2` on a cache with one v2 switch, read from `$PLAN_CACHE_V2-NAME`.

| file | role |
|---|---|
| `strata.py`, `strata.json` | how far a plan cache built from the train tasks could reach each test task: A same step sequence 23, B new sequence from tools seen in train 27, C some tools unseen 7, D base tools only 5, E no tool seen 4; and the 12 contrast tasks, where a train task uses the same tools in another order or with other repeat counts. Computed from gold actions, test tasks included, so it may only split reported results |
| `run_plan_cache.sh` | `train` (22 tasks) or `test` (66 tasks) for the given arms. The arms of one call run at the same time with the same concurrency, so their latency is measured under the same API load. `TRIALS` defaults to 2; a later call with `TRIALS=4` adds trials 3 and 4 (resume) |
| `plan_cache_analysis.py` | per arm: pass^k, hold rate, tasks that always pass / always fail / do both, action agreement, cost with and without prompt caching, agent latency (median, p90), required-document recall, searches, excess and missing tools, failure kinds, misapplication on the contrast tasks; pass^1 by stratum; paired bootstrap over tasks for A1-A0, A2-A1, A2-A0, A2-R1, A2-S0, S0-A0 (`S0` is the `A0` configuration run with the large model). For the plan-cache arm: the look-up cost and time, which are added to the agent's wherever arms are compared, the hit kind per simulation, the resolver's precision and recall (`--plans`), and the break-even task count (`--build-cost`). Every definition is in the module docstring |
| `plan_cache.py` | `build`: plan fragments from the large model's passing train runs, keyed by ontology procedure (`plans.json`), and the same runs as raw records (`replay.json`). No model call; gold actions are not read; a run of a task outside the train split is refused. `embed` (billed, OpenAI) adds the embedding of each record's first utterance for `R1`. `show` prints the block an agent is shown. The rules that share out a run's steps and merge runs into a fragment are in the module docstring. Cache v2 (`build --v2`, or one of `--common-steps-always`, `--shared-tool-keys`, `--argument-sources`, `--ordered-loop`; all off by default, and off the cache and every block are those of v1): the common steps at the first utterance, hit or miss; a state-changing tool shared by several procedures filed under all of them, except a procedure whose own state-changing tool the run did not use; per argument of a state-changing step, where its value was first seen in the passing runs (which look-up's result, the customer, a document, an option of the tool, yes-no, or the agent), with counts, and the look-ups that gave a value in most runs listed first as required; a per-item step the customer runs shown as a loop over one record at a time. The switches that are on are listed in `meta.switches` of `plans.json` |
| `plan_agents.py` | the agents of `A2` and `R1`. `plan_cache_agent`: at each of the first four customer utterances a resolver (one `haiku55` call with thinking off, its procedure list cached) names the procedures the conversation involves; cached fragments not shown yet are appended to that utterance in the agent's own history, a miss adds nothing. `raw_replay_agent`: at the first utterance, the passing train conversation with the most similar first utterance is appended, values included. Both read `TAU2_PLAN_CACHE` and never the task. `resolve` (billed) replays the resolver on saved train conversations and reports its precision and recall |
| `agent_factories.py` | the two factories as `tau2.registry` imports them: nothing is imported until an agent is built, because the registry is itself imported by modules the agents need |
| `tests/test_strata.py`, `tests/test_plan_cache_analysis.py` | the strata rules and the shipped file; every metric on synthetic simulations shaped like `results.json` |
| `tests/test_plan_cache.py`, `tests/test_plan_agents.py` | the fragment rules on synthetic conversations; the agents with the model, the resolver and the embedder scripted, the requests they send (through a mocked transport), and the registry under every import order |
| `tests/test_plan_cache_v2.py` | each v2 switch on synthetic conversations, no customer value in a fragment, and with every switch off the v1 cache and blocks byte for byte (fixture hashes, and a rebuild of the saved cache when it and its train runs are present) |

```bash
D=data/simulations; U=haiku55-low                                                           # U: the customer simulator's preset and effort
uv run python -m experiments.tau_knowledge.strata                              # print the strata table; --write rewrites strata.json
EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh train G A0                  # stage 0, small model: 88 sims (22 tasks x 2 trials x 2 arms), billed
AGENT=sonnet55 EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh train G      # stage 0, large model: 44 sims; TRIALS=4 (up to 8) later adds trials for stage 2
EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh test A0 A1                  # stage 3, small model: 264 sims
AGENT=sonnet55 EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh test A0      # stage 3, large-model baseline S0: 132 sims
TRIALS=4 EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh test A0 A1         # stage 4: adds trials 3 and 4
uv run python -m experiments.tau_knowledge.plan_cache build $D/bk_plan_train_G_sonnet55-low_$U/results.json   # stage 2: plans.json and replay.json; --passes FILE takes another grader's verdicts
uv run python -m experiments.tau_knowledge.plan_cache show                                  # the fragments, as an agent would be shown them
uv run python -m experiments.tau_knowledge.plan_agents resolve $D/bk_plan_train_A0_haiku55-low_$U/results.json   # billed: the resolver's precision and recall on train conversations
uv run python -m experiments.tau_knowledge.plan_cache embed                                 # billed (OpenAI): needed once for R1
EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh test A2 R1                  # stage 3: the plan-cache arm and its control
uv run python -m experiments.tau_knowledge.plan_cache build $D/bk_plan_train_G_sonnet55-low_$U/results.json --passes P.json --v2 --out $PLAN_CACHE-v2   # cache v2, the same runs
uv run python -m experiments.tau_knowledge.plan_cache build $D/bk_plan_train_G_sonnet55-low_$U/results.json --passes P.json --ordered-loop --out $PLAN_CACHE-v2-loop   # one switch, for arm A2V-loop
EFFORT=low bash src/experiments/tau_knowledge/run_plan_cache.sh test A2V A2VT                # cache v2, and cache v2 with the late top3 format
uv run python -m experiments.tau_knowledge.plan_cache_analysis A0=$D/bk_plan_test_A0_haiku55-low_$U/results.json A1=$D/bk_plan_test_A1_haiku55-low_$U/results.json A2=$D/bk_plan_test_A2_haiku55-low_$U/results.json S0=$D/bk_plan_test_A0_sonnet55-low_$U/results.json --build-cost 17 --out experiment-notes/RESULTS-plan-cache.md
```

Notes
- Whatever is chosen or tuned is chosen on the train tasks: the stage 0 runs (the two models' baselines, the common effort, the customer simulator's setting via `USER_EFFORT`) use them, not a sample of all tasks, so that no test task is seen before the reported runs. A first stage 0 run at `EFFORT=none` (small model only) predates the switch from effort to model size.
- The plan cache is keyed by procedure, and a run reaches a procedure through the discoverable tools the ontology names it under. A passing run that used base tools only (a card application, a referral, a plain transfer) gives no fragment, and a task whose gold has base tools only cannot be hit; on those `A2` acts as `A1`.
- A fragment holds no customer value: steps carry argument names only. It does carry what the passing runs did, including an optional argument they all passed; with successes chosen by a corrected grading (`--passes`), a plan can name an argument that the stock grader penalises (the free-text `reason` of `close_bank_account_7392`).
- A state-changing call is counted from the saved conversation: a call ran when its result has neither tau2's error flag nor a text starting with `Error` or `Failed` (the banking tools report failure as text). Calls through `call_discoverable_*` count as the tool they name.
- Gold is taken as written. Replaying it shows two passable tasks whose gold contains calls that fail: train `task_051` (one duplicate request) and test `task_083` (four dispute calls without the tool's required `customer_max_liability_amount`). `task_083` is graded by matching calls, not by the database, so an agent that passes the required argument cannot match its gold; read that task's row with this in mind.
