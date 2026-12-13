# Agent Caching Report: Retrieval Caching and Procedure Caching on τ-Banking

An LLM agent does not behave the same way twice. Given the same customer request, it may read different documents and call different tools, and so pass one time and fail the next. This project tries to make a tool-calling customer-service agent more reproducible by caching what already worked. A small model call judges whether the current situation matches one seen before, and the system then reuses the documents that situation needs (retrieval caching) or the actions that passed before (procedure caching).


## 1. Summary

**The problem.** On τ-Banking, a customer-service benchmark with a simulated customer, the baseline agent (a small model with plan caching) passes 31% of conversations, but only 12% of tasks pass in all four repeated trials. When one trial of a task passes, another trial of the same task passes 66% of the time.

**The idea.** Two caches sit on top of the baseline agent. Both look up a key at every customer message. In both, a small model call picks or confirms the key and code does the rest.

- **Retrieval caching** keeps, for each step a customer can ask for, the procedure documents that step needs. A classifier call names the step, and code attaches the cached documents to the customer's message. The agent still searches for product documents itself.
- **Procedure caching** keeps every finished conversation as a path of tool calls with its grade, under the customer's key. When the same customer comes back in the same state, a judge call checks that the next step of a path that passed fits this customer, and code re-issues the recorded calls.

**Results at a glance.** The figures compare these conditions.

| Name in the figures | What it is |
|---|---|
| Haiku 5.5 | The small model with search over the knowledge base. No cache. |
| + plan caching | The baseline. Adds plan fragments: step lists without values, built from a larger model's passed conversations on training tasks. Also adds an ontology card and scoped search (Appendix B). |
| + retrieval caching | The baseline plus the retrieval cache. |
| + procedure caching | The baseline plus the procedure cache. |
| Sonnet 5.5 | The larger model with search only, shown for scale (2 trials). |

![Figure 1. Task success and retrieval quality](experiment-notes/figures/fig-perf-retrieval-quality.png)

**Figure 1. Task success and retrieval quality of retrieval caching (66 test tasks).**

![Figure 2. Cost and latency](experiment-notes/figures/fig-perf-retrieval-cost.png)

**Figure 2. Cost and latency of retrieval caching (66 test tasks).**

![Figure 3. Procedure caching on requests seen before](experiment-notes/figures/fig-perf-procedure-seen.png)

**Figure 3. Procedure caching on requests seen before (the 42 test tasks with a stored passed path).**

**How the two caches work.**

![Figure 4. Structure of the retrieval cache](experiment-notes/figures/retrieval-cache-architecture.png)

**Figure 4. Retrieval cache.** Only procedure documents are cached, by step and case. At every customer message one classifier call picks the step and case, code checks its quote and assembles the documents, and the documents are attached to the message. Product documents are left to the agent's own search (Section 3).

![Figure 5. Structure of the procedure cache](experiment-notes/figures/procedure-engine.png)

**Figure 5. Procedure cache (trajectory tree).** Finished conversations are stored as paths in a tree under the customer's key. At every customer message a judge call decides whether the next step of a passed path fits this customer, and if it does, code re-issues the calls (Section 4). The nodes and counts in the figure are examples.


## 2. Setup

- **Benchmark.** τ-Banking is the `banking_knowledge` domain of tau2-bench. An agent talks with a simulated customer, searches a knowledge base of 698 documents, and calls tools that read or change the bank's records.
- **Models.** The agent and the simulated customer are Claude Haiku 5.5 at low effort. The classifier, resolver and judge calls are Haiku 5.5 too. Offline writing (document records, procedure extraction and compilation) uses Claude Sonnet 5.5. Search embeddings are OpenAI text-embedding-3-large.
- **Metrics.**
  - pass^1: the share of conversations that pass.
  - pass^k: the chance that k trials of the same task all pass. For each task it is C(passes, k) / C(trials, k), averaged over tasks. With four trials, pass^4 is the share of tasks that pass all four.
  - Hold rate: when one trial of a task passes, the share of the other trials of that task that pass too (in experiments run in rounds, the later rounds).
  - Retrieval precision and recall: of the documents a conversation received (search results and delivered documents), the share the task requires (`required_documents`), and of the required documents, the share received.
  - Cost per task: the estimated bill for one conversation.
  - Cost per success: a run's total cost divided by its passed conversations.
  - Latency: the time one conversation spends in model calls on the agent side, without tool execution and without the customer's turns.
- **Intervals.** 95% bootstrap intervals over tasks (tasks resampled 10,000 times).
- **Grading.** Corrected grading: the saved conversations were graded again with three defects of the grader undone (integer formatting of amounts, a free-text reason on account closing, and traces left by look-ups that gold never makes).


## 3. Retrieval Caching

### 3.1 Why cache procedure documents

When the agent finds its documents by search, most of what it reads is not needed: only 15% of the documents the baseline agent received were documents the task requires (precision 0.147). The knowledge base has two kinds of documents that behave differently.

- **Procedure documents (96)** say how to carry out a step. Tasks that use the same tool mostly need the same ones: 71% of the required task and document pairs on this side are required by at least 90% of the other tasks that use the same tool.
- **Product documents (551)** depend on the customer's own products. The same figure is 0.6%.

So the procedure side can be cached by kind of request, and the product side is left to search. The other 51 documents belong to neither group and are left to search too.

### 3.2 How it works

1. **Offline Processing.** A record is written for each of the 96 procedure documents: which step it is the instruction for, and in which cases it is needed. Each step gets a line on when to use it and when not, a list of named cases and the dependencies between documents.
2. **Classify.** The classifier picks the step, kind and case that the message newly asks for. Every pick carries a quote copied from the conversation, and code checks that the quote is really there.
3. **Assemble.** The step's instruction document, the documents and look-up instructions of the train examples, the documents of the picked case, and one hop of dependencies.
4. **Deliver.** Only the documents not given yet are attached after the customer's message.
5. **Product documents.** They stay with the agent's `KB_search`.


![Figure 6. A worked example of the retrieval cache](experiment-notes/retrieval-cache.png)

**Figure 6. A worked example: the first customer message of test task 095.** Top: the offline entries this request used. Bottom: the two model calls with their real prompts. The plan resolver picks procedure P062. The step classifier picks step S07 and case S07.C2 and backs each with a quote from the customer's words. Nine documents were delivered and eight of them were required by the task, so this is a favorable case.

### 3.3 Results (66 test tasks × 4 trials)

| Metric | + plan caching (baseline) | + retrieval caching | Difference [95% interval] |
|---|---|---|---|
| pass^1 | 0.307 | 0.318 | +0.011 [−0.053, +0.076] |
| pass^4 | 0.121 | 0.121 | 0.000 [−0.061, +0.061] |
| Hold rate | 0.658 | 0.611 | −0.047 [−0.164, +0.064] |
| Retrieval precision | 0.147 | 0.200 | +0.053 [+0.038, +0.071] |
| Retrieval recall | 0.765 | 0.840 | +0.075 [+0.041, +0.112] |
| Documents received per conversation | 46.8 | 37.7 | −9.1 [−12.9, −5.8] |
| Searches per conversation | 6.6 | 4.6 | −2.0 |
| Cost per task (billed estimate) | $0.0262 | $0.0219 | −$0.0043 [−$0.0100, −$0.0001] |
| Cost per success | $0.0855 | $0.0689 | −$0.0166 [−$0.0502, +$0.0045] |
| Latency | 49.6 s | 63.3 s | +13.7 s [+10.7, +16.8] |


## 4. Procedure Caching

### 4.1 Why replay passed paths

Half of the test tasks pass at least once in four trials (0.500), but only 0.121 pass all four. Two trials that pass end in the same state 0.938 of the time, and two trials that fail only 0.189 of the time: the agent fails differently each time. If a pass that grading has confirmed could simply be kept, pass^4 could rise toward 0.500. So the procedure cache replays what already passed, not a general procedure written from documents.

### 4.2 How it works

- **Store.** When a conversation ends it is stored as a path, whether it passed, failed or has no grade yet. The key is the verified customer plus a snapshot of that customer's records, which code reads through four fixed look-ups.
- **State.** Under a key, the state is the set of calls so far that changed the customer's records. Order and free-text arguments are left out. The position is computed again from the calls at every turn.
- **Branch.** The next turn's group of calls, or the end. Each branch counts the paths that went through it, the paths graded and the paths passed.
- **Select (deterministic).** Only branches with a passed path are replayed. The candidates are the three passed paths whose customer wording is closest, ordered by pass rate, visits and time of storing.
- **Judge (Haiku 5.5, one or more calls per customer message).** The judge is shown the next recorded step and asked whether it is right for this customer now. It has four answers.
  - SAME: code issues the calls and gives the recorded reply word for word. The agent model is not called.
  - ACTION: code issues the calls, and the model writes the reply for this customer from the recorded one.
  - NOT_YET: the model answers and the path waits.
  - DIFFERENT: this path is dropped at this point and another path is asked about.
- **Advice.** When there is no turn to replay and the model answers, it is told once the remaining calls and replies of the path it was following, and the calls that only ever got a failing grade at that point.

![Figure 7. A worked example of the procedure cache](experiment-notes/figures/fig-example-procedure-caching-en.png)

**Figure 7. A worked example of the procedure cache: the request of test task 095 comes in a fourth time.** Top: three stored runs of the request under one key, one failed and two passed, and the tree that code reads off them. Bottom: run 4 at its first decision.

### 4.3 Results (42 test tasks with a stored passed path)

The tree held every conversation of the baseline's four trials and of the four rounds of an earlier design (the record graph, Appendix D.3). One round was run on the 42 tasks that had a passed path in it.

| | Pass rate |
|---|---|
| + plan caching (baseline), 4 trials | 81 / 168 = 0.482 |
| Earlier design (record graph), 4 rounds | 97 / 168 = 0.577 |
| Earlier design, conversations whose task had a stored pass | 60 / 90 = 0.667 |
| **+ procedure caching, 1 round** | **34 / 42 = 0.810 [0.690, 0.929]** |


## 5. Reproducing the Experiments

Each step below is one command of `src/experiments/tau_knowledge/reproduce.sh`, run from the root of a clone of the repository. The scripts name the conditions by the arm ids of Appendix A: A0 is Haiku 5.5, A2 is + plan caching, A2DP is + retrieval caching and BRT is + procedure caching. Steps marked billed call the Claude and OpenAI APIs. What needs no model call was checked. On a fresh clone: the installation, the tests and where a step stops when a cache or a run is missing. On the saved runs of this report: the scoring, the plan cache build and the tree build, which give the reported values again. No billed command was run again.

### 5.1 What you need

- **Tools and keys.** `uv` (it installs Python 3.12 and the dependencies), an Anthropic API key and an OpenAI API key for the search embeddings.
- **In the repository.** The benchmark (698 documents, 97 tasks), the task split, the code of the three caches, the scripts that run the steps below, the corrected grading and the analysis of the baseline experiment.
- **Not in the repository.** The built caches (ontology, plan cache, retrieval cache, stored tree) and the saved conversations of the reported runs. Section 5.3 builds the caches again. A model writes parts of them, so a rebuilt cache is not word for word the one behind the reported numbers.

### 5.2 Setup

```bash
git clone https://github.com/cholhwanjung/tau2-bench.git && cd tau2-bench
bash src/experiments/tau_knowledge/reproduce.sh setup
```

The step installs the dependencies, makes `.env` from `.env.example` and runs the tests. Set `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env` before a billed step. The tests make no model call. On a fresh clone 140 pass and 10 are skipped, because they need the plan cache of the reported runs.

### 5.3 Build the caches (billed, once)

```bash
bash src/experiments/tau_knowledge/reproduce.sh build
```

| Part | What it builds | Cost of the reported run |
|---|---|---|
| `ontology` | Sonnet 5.5 extracts the procedures of 60 documents, then rules build and check the ontology. | about $1 |
| `plan` | Sonnet 5.5 solves the 22 train tasks 8 times with the required documents given (176 conversations). The plan cache is built from the conversations that pass the corrected grading. | about $16 |
| `retrieval` | Sonnet 5.5 writes the document records, lines, cases and dependencies of the retrieval cache. | about $2.50 |

- The step runs the three parts in this order. Naming a part runs it alone, as in `reproduce.sh build plan`.
- The ontology and the retrieval cache are written to `data/tau2/domains/banking_knowledge/ontology/`, and the plan cache to `data/tau2/domains/banking_knowledge/plan_cache/`. The builders keep every model answer on disk, so running one again costs nothing.
- On the saved train run of this report, the `plan` part gives the reported cache again: 101 passed conversations on 17 tasks and the same 28 fragments.
- **One edit by hand.** The agent of + retrieval caching starts only with the classifier prompt of the reported runs (`STEP_PROMPT` in `src/experiments/tau_knowledge/delivery_agent.py`). The prompt contains lines that a model writes in this step, so with a rebuilt cache the step ends by printing the new hash. Put that value into `STEP_PROMPT`.

### 5.4 Run the conditions (billed)

```bash
bash src/experiments/tau_knowledge/reproduce.sh run
```

| Part | What it runs on the 66 test tasks | Cost of the reported run |
|---|---|---|
| `baseline` | Haiku 5.5 (A0), the ontology alone (A1) and + plan caching (A2), 4 trials each, side by side | $5 to $7 a run |
| `sonnet` | Sonnet 5.5 with search only, 2 trials | about $33 |
| `rerun` | + plan caching once more, to see how far it moves by itself (saved as A2c), 4 trials | $5 to $7 |
| `retrieval` | + retrieval caching (A2DP), 4 trials: the baseline's settings with the agent that delivers the cached documents | $5 to $7 |
| `procedure` | + procedure caching (BRT): the tree is filled from the four trials of A2, then one round runs on the tasks that have a passed path | under $1 |

- The step runs the five parts in this order. Naming a part runs it alone, as in `reproduce.sh run retrieval`. The `procedure` part needs the runs of the `baseline` part.
- The costs are those of the reported runs, for the Haiku 5.5 runs by the billed estimate.
- Each run writes `data/simulations/<run name>/results.json` with a log next to it. Starting a part again resumes it.
- The tree of the reported round also held the four rounds of the earlier record-graph design: 513 paths and 42 tasks with a passed path. With the baseline's four trials alone it holds 264 paths, and in the reported baseline run 33 tasks had a passed path.
- The record-graph agent and the other arms that appear only in the appendix (A2D, A2DX, BT, BX, BR) were removed from the main branch. Their code is in commit `94a969d`.

### 5.5 Score the runs (no model call)

```bash
bash src/experiments/tau_knowledge/reproduce.sh score
```

- **Corrected grading.** For each run that exists, the step prints the pass count, pass^1, pass^4 and the hold rate (pass^2 for the two trials of Sonnet 5.5). For the procedure caching round it prints the baseline on the round's tasks, then the round. On the saved runs of this report it prints 46 / 264 for Haiku 5.5, 81 / 264 with pass^4 0.121 and hold rate 0.658 for the baseline, 84 / 264 for retrieval caching, and on the 42 tasks of the round 81 / 168 for the baseline against 34 / 42.
- **Baseline tables.** The step also writes `data/simulations/analysis.md`, the tables of the baseline experiment with intervals, cost and latency. They use the stored grading, so their pass^1 is the row "pass^1 by the stored grading" of Appendix B.2.
- **Not in the repository.** The scripts behind retrieval precision and recall, the billed estimate, the intervals under the corrected grading and the figures. Section 2 gives the definitions.

### 5.6 What to expect

Two runs of one command do not give the same conversations, because the agent and the simulated customer are sampled models: three runs of the baseline setting gave pass^1 0.303 to 0.318, and pass^4 0.121 and 0.182. The rebuilt caches differ from the reported ones as well. So compare a reproduction with the direction and the size of the differences in Sections 3.3 and 4.3, not with their point values.


## 6. Limitations

- **One domain, one model, a simulated customer.** τ-Banking, Haiku 5.5 at low effort, and the customer is a model too. The simulated customer's own choices differ from run to run, which limits how reproducible any agent can be.
- **Reuse of the test set.** The 66 test tasks were used by ten runs of the baseline experiment and were read several times while the two caches were designed. The test results of both caches are measured after the fact. The criterion for each verdict was written down before its run.
- **The baseline moves.** The baseline is one saved run. Reruns of the same setting gave pass^1 0.303 to 0.318 and pass^4 0.121 and 0.182. A difference inside that range cannot be read as an effect. Cost moves too: against a rerun of the baseline, the cost difference of retrieval caching is not distinguishable (−$0.0014 [−$0.0052, +$0.0014]).
- **Evidence for procedure caching.** One round on 42 tasks, mixed with a larger store. The verdict turned on a single task.
- **Path ranking in procedure caching.** The three paths offered to the judge are picked by plain word overlap of the customers' first messages (shared words ÷ all words), with no floor: 199 of the round's 472 judge calls asked about a path of another request, and 194 of those were answered DIFFERENT. The overlap tells requests apart here because the simulated customer opens 38 of the 66 requests with the same words in every run, so it is untested on customers who word a request differently. Keeping only ontology terms did no better on the stored paths (the most alike path was of the same request 0.949 of the time, against 1.000; post hoc, no model call).
- **The key does not hold the request.** The procedure cache's key is the verified customer plus a hash of four fixed look-ups, read the same whatever the customer asks for, so different requests of one customer share a key: in the stored tree 6 verified keys hold more than one request (one holds 49 paths of 7 requests). Telling the requests apart is left to the word overlap and the judge: after verification, 12 judge calls of the round asked about a path of another request, and all 12 were answered DIFFERENT.
- **Cost.** The billed estimate applies the pricing rule and was not checked against invoices. Offline build costs are not in the cost per conversation.
- **Grading.** The corrected grading is this project's own regrading, and the local evaluator is tau2 1.0.0.
- **Not combined.** The two caches were never run together, so their joint pass rate, cost and reproducibility are unknown.



## Appendix

The appendix names each condition by the id it had in the experiments (Appendix A). "Gold" is a task's reference solution: its expected actions and its required documents. "Discoverable tools" are tools the agent can call only after it finds their names in the documents. "Saved cost" is the cost tau2 records with a run. It leaves out the higher rate of requests over 100,000 tokens, which the billed estimate adds.

## A. Conditions and Arm IDs

| Arm | Name in the figures | What it is |
|---|---|---|
| A0 | Haiku 5.5 | Haiku 5.5 agent with embedding search over the knowledge base |
| A1 | | A0 + ontology card + scoped search |
| A2 (B0 in Appendix D) | + plan caching | A1 + resolver + plan cache. The baseline of both caches |
| A2c | | A rerun of A2's setting, used to check cost and latency differences |
| R1 | | A1 + one raw passed train conversation with its values (control for A2) |
| S0 | Sonnet 5.5 | A0's setting with Sonnet 5.5 as the agent, 2 trials |
| A2DP | + retrieval caching | A2 + delivery of cached procedure documents, search kept |
| A2D | | Procedure and product documents delivered, search kept |
| A2DX | | Procedure and product documents delivered, no search |
| BT | | Advice arm: compiled procedure entries returned to the agent as text |
| BX | | Executable cache: the same entries executed by an engine |
| BR | | Record graph: a conversation is bound to one passed record and replays it. 4 rounds |
| BRT | + procedure caching | Trajectory tree. One round on the 42 test tasks with a passed path |


## B. Baseline: Ontology (A1) and Plan Cache (A2)

The baseline experiment tested three claims. C1: an ontology can deliver domain knowledge to the agent. C2: when domain knowledge, task types and plans are structured and abstracted, successful trajectories transfer to similar task types, with a larger model producing them and a smaller model using them. C3: as a result, actions are reproduced and cost falls.

### B.1 Structure

**Built once.**

1. **Ontology.** It is built from the 698 documents alone, and task files are not read. Ten competency questions (the questions the ontology must answer) and the way to check them were fixed in a file before construction. The backbone comes from rules: 71 product families from document IDs, 64 products from titles, and 48 discoverable tools from tool names written in the documents. Only the content of procedures (trigger, preconditions, steps, exceptions) was extracted by Sonnet 5.5 into a fixed template. 60 candidate documents gave 97 procedures.
2. **Validation of the ontology.** All 1,038 check units that rules can decide passed, and so did the check that tool names and numbers of the source text survive. A sample audit of the extracted content (30 documents, two independent judgments by Opus 5.5, an item counted as failed if either judgment failed it) gave an accuracy of 0.867 (144 of 166), below the bar of 0.90 set in advance. Eleven of the 22 failures are one field: who calls the tool. The project went ahead with this version.
3. **Plan cache.** Sonnet 5.5 was given the required documents and solved each of the 22 train tasks 8 times. Only the 101 conversations that passed grading (17 tasks) are used. The only feedback used is pass or fail, and the gold action list is not used. With no model call, rules erase the argument values, split the calls by procedure through the ontology's links between tools and procedures, and align the passes of one procedure to mark the steps that always occur and the steps that vary. The result is 28 fragments. A fragment is one procedure's step list (who calls, which tool, argument names, a repeat mark) with that procedure's preconditions and exceptions and the title of their source document. It carries no customer values.

**Done in each conversation.**

4. **Ontology card (A1, A2).** Appended to the system prompt: definitions of the kinds, the products and topics by category, and the name and one-line trigger of each of the 97 procedures. It is 2,843 tokens. Tool names are left out, so that its effect is not mixed with telling the agent the tool names.
5. **Scoped search (A1, A2).** If the query contains a product name exactly, then among the top 10 results of the base search, documents of other products are replaced by that product's documents, lowest rank first, up to 5. Documents that belong to no product (general topics, procedures) are not touched. Each result gets a one-line header (family, category, product, procedures) and the source text is given unchanged.
6. **Resolver (A2).** At each customer message one Haiku 5.5 call sees the conversation and the list of 97 procedures (name and one-line condition, no tool names) and picks the IDs of the procedures that apply. It is called only up to the fourth customer message. On train conversations its precision was 0.735 and its recall 0.745. Stopping at the fourth message lowers recall to 0.675 and the cost per conversation from $0.0019 to $0.0005.
7. **Look-up and delivery (A2).** Code does the look-up. If the cache has a fragment for a picked ID, the fragment is appended to that customer message. A fragment is given once per conversation, and the common fragment (customer look-up, current time look-up, verification record) goes in with the first hit. The wording is fixed. It tells the agent to confirm the varying steps against this customer's account state and the source document, and not to copy values or counts. If there is no fragment, nothing is added.

**Control arms.** R1 gives A1 the one passed train conversation whose first message is most similar, raw and with its values. The conversations behind A2 and R1 were all produced by the larger model on train tasks, so A2 − R1 leaves only the share of structuring and abstraction. S0 runs A0's setting with Sonnet 5.5, with 2 trials.

> **Reference note: ontology card and scoped search (A1).** Compared with the references the baseline's design names. The construction followed the procedure of ontology engineering, and the way of giving the ontology to the agent was decided after reading work that uses ontologies or graphs for retrieval. Reference structures and figures are as their authors report them, copied from the project's reading notes. Only OG-RAG was checked again against the paper notes. The originals of ontology engineering (Grüninger and Fox, NeOn, eXtreme Design) were not read again.
>
> | Reference and its structure | What this design took | What fit | What did not fit |
> |---|---|---|---|
> | Competency question methodology (the requirements specification of NeOn, Grüninger and Fox, eXtreme Design, the type classification of Keet and Khan, arXiv 2412.13688). The questions an ontology must answer are fixed first and the same questions validate it | Ten questions and their checks were fixed before construction and turned into check functions. No class or relation that the questions do not need | All 1,038 check units that rules can decide passed, and the place that fell short (sample audit 0.867) is on record as a number. The quality of the ontology could be reported apart from the agent's results | An ontology that answers its questions did not raise the agent's pass rate (A1 − A0 +0.008 [−0.038, +0.053]). The source of the questions also differs. In industry they come from real work questions. Here they were limited to the policy, the tool definitions, the documents and the train tasks, so as not to fit the evaluation tasks |
> | NeOn's re-engineering of non-ontological resources, and Ontogenia (arXiv 2503.05388), which reports that ontologies generated by an LLM carry up to 40–55% unneeded classes and properties | The backbone (families, products, procedure candidates, tools) is recovered by rules from document IDs, titles and tool names. An LLM is used only to extract the content of procedures into a fixed template | The documents keep traces of the original schema, so rules alone gave the backbone. All 40 tools that appear in gold are in it, and the extracted records kept every tool name and number of the source | Rules are tied to notation. The first rules missed another spelling of the "Internal" mark and tool names without a suffix, which dropped 4 documents, and were fixed. Eleven of the 22 extraction failures fell on one field (who calls the tool). The later retrieval work found that 87 of the 335 required pairs on the procedure side are documents with no procedure record in the ontology |
> | OG-RAG (arXiv 2412.15235). Facts are bound to the slots of an ontology given by experts, and the bundles that match a query are selected. It reports recall +55% and answer accuracy +40% | The product links of the ontology change the composition of the search results (scoped search). No fact bundles are made, and documents are given in their source text | Recall moved the same way. The share of required documents received went from 0.642 to 0.782 (+0.140 [+0.090, +0.191]) | The pass rate, the counterpart of accuracy, stayed. The agent received more, not more precisely: documents received rose from 39.7 to 47.3 and precision went from 0.146 to 0.147. The ontology was recovered from documents, not given by experts. That paper measures answers to generated questions, not an agent that acts through tools |
> | Zep and Graphiti (arXiv 2501.13956) and LightRAG (arXiv 2410.05779). The first stores fact edges with validity times and reports a context cut from 115k to 1.6k tokens. The second searches over profiles of entities and relations extracted without a schema (an independent rerun did not reproduce its quality lead) | The opposite choice: a small typed schema, and the graph does not replace the source text. The basis is a report that a graph without the source chunks lost most of its accuracy (18/20 to 3–4/20, small scale) | Not settled by measurement. No arm used extraction without a schema or a graph without the source text. A format that gives procedure records instead of the source text was tried on train only and did not separate the pass rates | The gain of that family, a smaller context, did not appear. The card, the headers and the extra documents raised the billed cost per conversation by 31%. The forecast drop in searches (−20 to −40%) did not happen either (6.4 to 6.8) |
> | Sarvam's τ-Banking case (self-reported). The only public case the plan found that compares the same model with and without an ontology layer. Passes were 39 against 38 and tokens fell 64% | The forecast that the effect of C1 would show in recall, search count and cost rather than in the pass rate | Same: the pass rate did not move | Tokens rose instead of falling. The prompt tokens read by the agent's calls in one conversation went from 540 thousand to 720 thousand |

> **Reference note: plan cache (A2).** Compared with the references the baseline's design gives as its basis. Reference structures and figures are as their authors report them, copied from the project's reading notes. The first three and Zep Agent Skills were checked again against the paper notes. WISE-Flow was read after the experiment ended, so it did not shape the design and is compared after the fact.
>
> | Reference and its structure | What this design took | What fit | What did not fit |
> |---|---|---|---|
> | Agentic Plan Caching (arXiv 2506.14852). Plan templates with entities and numbers removed are stored from a large planner's successful runs. They are found by exact match on intent keywords that a small model extracts, and on a hit a small planner fills the template for the current task | Plan fragments distilled from the passed conversations of the larger model (Sonnet 5.5) are given as text to the small model (Haiku 5.5). The key is not a keyword but a procedure node built from the documents | Same direction: a plan taken from the large model's successes and reused by the small model beats the small model alone (their GAIA 19.39% to 36.97%, here pass^1 0.174 to 0.307). That repeat consistency did not rise is also in line with this family: the paper reports no pass^k, and here pass^4 was not distinguishable | The result that a template beats the whole execution record (85.5% against 72.0%) did not reproduce. Fragments and raw conversations passed equally (A2 − R1 −0.008 [−0.072, +0.061]). Their cost −50.3% is against the large planner. Here, small model against small model, the billed cost per conversation rose 33% |
> | AgentReuse (arXiv 2512.21309). The arguments are stripped from a request, a past plan is found, and only the arguments are swapped in. The gain came from stripping the arguments (recall 0.83 to 0.95) | Fragments carry no values | Fragments without values raised the pass rate on test tasks that were not in train (A2 − A1 +0.125 [+0.064, +0.189]) | That stripping values is a condition for reuse was not confirmed. The raw conversation with its values (R1) raised the pass rate as much. Values are also where the failures remain: writing the source of each value into the fragment left the share of arguments equal to gold where it was (68.1% to 67.3%) |
> | PreAct (arXiv 2606.17929). Successful runs are stored as programs, but only those that pass the evaluator when run again from the initial state. This gate separated gain from loss in reuse | Only conversations that passed grading enter the cache | A principle that carried into the later designs. The promotion rule of BX (only when a replay from the initial state gives exactly the graded calls) is a gate of the same shape. Choosing the path to replay by grade gives a pass rate of 0.492, and choosing by visit count gives 0.381 | A check at write time does not stop errors at look-up time. Fragments reached 47% of gold's procedure keys |
> | Agent Workflow Memory (arXiv 2409.07429). Workflows of sub-tasks are stored with values turned into variables. There is no look-up key: all workflows of the site go into the prompt | The unit is the procedure, not the task, so that one task's plan is a combination of fragments. Not everything is given: only the fragments whose key (procedure ID) matched | Combinations carried over to tasks with an order not seen before. On the 27 tasks whose discoverable tools appear in train but in a new order, A2 − A1 is +0.130 [+0.056, +0.222] (visible only under the corrected grading) | Having a key brought key errors. Fragments reached 47% of the procedure keys gold requires, and for 30% the cache had the fragment but the resolver did not pick it. That paper reports step counts only, so there is nothing to compare for cost or repeat consistency |
> | Zep Agent Skills (arXiv 2611.01386). A teacher (Opus 5.5) solves tasks and writes Skill contracts with evidence, and the executor sees an index of names and descriptions and reads one with `read_skill`. On τ-Banking it reports +8.6 points, pass^4 up in 7 of 8 cells and tokens per pass down 7–45% | The same arrangement of a teacher that writes and an executor that uses. But the teacher solves only train tasks and the executor solves test tasks it has not seen, and the resolver and code give the fragment instead of the model deciding whether to read | Same direction on unseen tasks: the executor passes more when it uses the teacher's successes (+0.125 [+0.064, +0.189]) | The rise in pass^4 and the token saving did not follow (A2 − A1 pass^4 +0.030 [−0.030, +0.091], billed cost +1.2%). In that paper the executor solves again the very tasks the teacher solved. This experiment did not measure that setting, and the later procedure cache did (Section 4). A limit that paper names remains here too: fragments carry tool names, so the share of the procedure and the share of the tool names cannot be separated |
> | Operating cases from a survey note on GraphRAG (Mirae Asset Securities, KT). The LLM interprets and code decides: the LLM extracts only the key elements, and code assembles the query and settles the answer | The resolver only picks procedure IDs from a closed list, and code finds and gives the fragment | The model's part, a choice from a closed list, could be measured on its own (precision 0.706 and recall 0.705 on the first two test trials) and was cheap ($0.0005 per conversation) | The loss stayed on the interpreting side. The resolver finds almost every procedure the customer states, but misses the procedures of earlier look-ups the customer does not mention and the later procedures of tasks that mix several requests (measured on train) |
> | WISE-Flow (arXiv 2601.08158). Several trajectories are collected per task and an LLM induces a workflow (order of milestones, preconditions per action, branches). It is found by a summary of the ongoing conversation, and an LLM judges whether the preconditions of the next action hold | Nothing was taken. Among the references it is the closest: reuse of procedures in a customer-service setting with a user simulator | Same direction: reuse of procedures raises pass^1 in a conversational setting too (their τ² telecom 0.462 to 0.564) | In that paper structured experience beat raw logs (93.5% against 88.9%, ToolSandbox) and pass^3 rose (0.272 to 0.421). Neither appeared here. That paper reuses the experience of the evaluated tasks themselves and measures neither cost nor latency. Since it came first, this project does not claim to be the first on a conversational benchmark |

### B.2 Results (66 test tasks × 4 trials, S0 2 trials)

| | A0 | A1 | A2 | R1 | S0 |
|---|---|---|---|---|---|
| Conversations passed | 46 / 264 | 48 / 264 | 81 / 264 | 83 / 264 | 51 / 132 |
| pass^1 | 0.174 | 0.182 | 0.307 | 0.314 | 0.386 |
| pass^4 | 0.076 | 0.091 | 0.121 | 0.106 | – |
| Hold rate | 0.580 | 0.694 | 0.658 | 0.602 | – |
| Tasks that always fail / are mixed / always pass | 44 / 17 / 5 | 46 / 14 / 6 | 33 / 25 / 8 | 28 / 31 / 7 | – |
| pass^1 by the stored grading | 0.159 | 0.170 | 0.246 | 0.261 | 0.333 |
| Share of gold tools called | 0.433 | 0.570 | 0.708 | 0.779 | – |
| Trial pairs with the same state-changing calls | 0.232 | 0.242 | 0.359 | 0.374 | – |
| Recall (share of required documents received) | 0.642 | 0.782 | 0.765 | – | – |
| Precision | 0.146 | 0.147 | 0.147 | – | – |
| Documents received | 39.7 | 47.3 | 46.8 | – | – |
| Billed cost per conversation (agent and plan look-ups) | $0.0186 | $0.0244 | $0.0247 | – | $0.2495 |
| Mean latency | 43.7 s | 48.0 s | 49.6 s | – | – |

The costs in this table leave out the simulated customer's calls. With it, as in Section 3 and the figures, the three Haiku 5.5 arms cost $0.0204, $0.0260 and $0.0262 per conversation and S0 costs $0.251. Pass counts, pass^k, hold rates, the split of tasks and the retrieval intervals were computed again from the saved runs for this report. The other intervals below are the ones the baseline experiment reported, from 2,000 or 4,000 resamples; computing the pass^k contrasts again gives the same point values and interval ends within 0.015. That experiment counted the hold rate over consecutive trials only and reported A2 − A0 as +0.052 [−0.151, +0.280].

| Claim | Contrast | Value | Reading |
|---|---|---|---|
| C1 knowledge delivery | A1 − A0, pass^1 | +0.008 [−0.038, +0.053] | Not distinguishable |
| C1, the mechanism | A1 − A0, recall and precision | +0.140 [+0.090, +0.191], +0.001 [−0.008, +0.011] | More received, not more precise |
| C2 transfer of success (the main metric, fixed before the run) | A2 − A1, pass^1 | +0.125 [+0.064, +0.189] | Above 0. By the stored grading too: +0.076 [+0.019, +0.140] |
| C2, the share of structuring and abstraction | A2 − R1, pass^1 | −0.008 [−0.072, +0.061] | Not distinguishable |
| C3 reproducibility | A2 − A0, pass^4 and hold rate | +0.045 [−0.015, +0.121], +0.079 [−0.071, +0.267] | Not distinguishable |
| C3 cost and latency | A2 − A0, billed cost per conversation and mean latency | +32.8% [+5.6, +62.8], +13.5% [+5.1, +23.5] | Rose instead of falling |
| The share of model size | S0 − A0, pass^1 (2 trials each) | +0.212 [+0.114, +0.318] | Above 0 |

- **The ontology brought more documents and the pass rate stayed.** The share of required documents received (0.642 to 0.782) and the share of gold tools called (0.433 to 0.570) rose, but the agent only received 7.6 more documents and precision is the same. The kinds of failure shifted. Wrong arguments (call counts within gold, but an argument that is not in gold) rose from 89 to 117 conversations and the other three kinds fell: wrong actions (more state-changing calls than gold) from 43 to 28, handed to a human from 55 to 46, unfinished from 31 to 25.
- **The gain of the plan cache is where a fragment arrived.** Of the 480 procedure keys that gold requires, a fragment was delivered for 225 (47%). For 143 (30%) the cache had the fragment but the resolver did not pick it, and for 79 the resolver picked it but the cache had none. A2 − A1 is +0.208 on the 18 tasks where all four trials received their fragments and +0.028 on the 9 tasks where none did (post hoc; the script was not kept).
- **Even when every fragment arrives, values go wrong.** Of the 72 conversations whose fragments covered all of gold's procedures, 53 failed: 25 with wrong arguments and 21 handed to a human (a tally from the experiment log, not computed again). Over all of A2, 87 of the 183 failed conversations have wrong arguments. The 101 wrong argument values are product choice 39, values of dispute rules 29, computed amounts and rates 27, and choice of record 6.
- **It moved tasks from "always fail" to "mixed".** Tasks that failed all four trials fell from 44 in A0 to 33, mixed tasks rose from 17 to 25 and tasks that always pass from 5 to 8. Trial pairs with the same state-changing calls rose over A1 (+0.116 [+0.040, +0.194]), but pass^4 and the hold rate are not distinguishable. Of the 49 tasks that received a fragment, 17 received the same fragments in all four trials.
- **It does no better than showing the raw conversation.** R1 calls more gold tools (+0.071 [+0.010, +0.132]) but passes as often. A2 and R1 each have 16 conversations with a state change that gold does not make. The remaining difference is that a fragment does not carry another customer's values.
- **The added cost came from the ontology layer.** The billed cost per conversation is +31.2% for A1 − A0 and +1.2% for A2 − A1. Conversations with a request over 100,000 tokens, priced at 5 times the rate, rose from 17 to 26.
- **Distance to the larger model.** Of the 0.212 between S0 and A0 (2 trials each), A2 closes 0.13, at about a tenth of S0's billed cost per conversation. R1 closes as much.
- **Reruns of the same setting.** Three runs of A2's setting gave pass^1 0.307, 0.318 and 0.303. pass^4 was 0.121 and 0.182 in the two runs that have four trials.

### B.3 Where it departed from the claims, and what was not shown

- **C1.** The ontology brought in more of the required documents, but that did not turn into passes, and it raised cost. Knowledge delivery is not supported by the pass rate.
- **C2.** Supported: the successes of a larger model transfer to tasks the small model has not seen. Not supported: that structuring and abstraction are the cause. The effect was the same as showing the raw conversation.
- **C3.** pass^4 and the hold rate were not distinguishable, and cost and latency rose.
- **Mixed with tool names.** Fragments carry tool names. A2 − A1 holds both the share of the procedure and the share of telling the tool names, and no arm separates them. A2 and R1 reveal tool names equally, so their comparison is not affected.
- **A departure from the rule set in advance.** The sample audit of the ontology reached 0.867 against a bar of 0.90, and the project went ahead with that version. The bar was not lowered afterwards. It is recorded as missed.
- **What depends on the grading.** The gain on the 27 tasks with a new order shows only under the corrected grading. Arms that receive plans make more look-ups that gold does not make, and the stored grading counts their traces as failures.
- **Forecasts that missed.** Cost and latency were forecast to fall 15–35% and rose 32.8% and 13.5%. The hold rate was forecast at 0.75–0.90 and was 0.658. The ontology was forecast to cut searches by 20–40%, and they went from 6.4 to 6.8. Trimming the search results (a later variant) was forecast twice to cost 0.01 of pass^1 and cost 0.057 both times. Two forecasts held: the level of A0 (14–22%) and the size of A2 − A1 (8–18 points).
- **Use of the test set.** Ten runs of this experiment used the 66 test tasks.
- **What carried over.** That only 15% of the documents search brings are required is the starting point of retrieval caching (Appendix C.1). That a task which passed once does not pass again (hold rate 0.658) is the starting point of procedure caching (Appendix D.1).


## C. Retrieval Caching: Details

### C.1 Hypothesis and starting measurements

Only 15% of the documents that search brings are required (precision 0.147 for A2). The hypothesis was to split the documents in two: cache the procedure documents that tasks of the same kind share, and let a different pipeline pick the documents that differ from customer to customer. Measurements made without any billed run supported the premise.

- Split by the document families of the knowledge base, the procedure side has 96 documents (39% of the required pairs) and the product side 551 (61%).
- 71% of the required pairs on the procedure side are required by at least 90% of the other tasks that use the same tool. On the product side the figure is 0.6%.
- In 42% (Haiku 5.5) and 65% (Sonnet 5.5) of passed conversations the required documents arrive in two or more phases. So delivery has to happen turn by turn.

### C.2 All arms (66 test tasks × 4 trials)

| Run | pass^1 | pass^4 | Precision | Recall | Documents received | Searches | Billed estimate per conversation | Billed estimate per success |
|---|---|---|---|---|---|---|---|---|
| A0 | 0.174 | 0.076 | 0.146 | 0.642 | 39.7 | 6.4 | $0.0204 | $0.1169 |
| A1 | 0.182 | 0.091 | 0.147 | 0.782 | 47.3 | 6.8 | $0.0260 | $0.1428 |
| A2 | 0.307 | 0.121 | 0.147 | 0.765 | 46.8 | 6.6 | $0.0262 | $0.0855 |
| **A2DP** | 0.318 | 0.121 | 0.200 | 0.840 | 37.7 | 4.6 | $0.0219 | $0.0689 |

Two configurations were not adopted.

| Run | Configuration | Documents received | Precision | Recall | pass^1 | pass^4 | Billed estimate per success |
|---|---|---|---|---|---|---|---|
| A2D | Procedure and product documents delivered, search kept | 31.9 | 0.248 | 0.853 | 0.235 | 0.121 | $0.0979 |
| A2DX | Procedure and product documents delivered, no search | 14.5 | 0.448 | 0.687 | 0.140 | 0.015 | $0.1218 |

A2DX has the highest precision, but its pass rate falls below half of the baseline's. In A2D the agent answered from the delivered product overview alone, and its better offline precision and recall did not predict the loss in passes.

> **Reference note: retrieval cache (A2DP).** Compared with the structures read in the project's two literature surveys. No precedent was found that splits the documents confirmed in successful conversations by kind, decides how to reuse each kind, and scores the result by precision and cost on an agent that acts through tools. So each part is compared with the nearest structure.
>
> | Reference and its structure | What this design took | What fit | What did not fit |
> |---|---|---|---|
> | Cache-augmented generation (arXiv 2412.15605) and static plus dynamic caching (SDC, ACM TOIS 2006, known from the survey only). Knowledge fixed in advance is loaded whole and only the rest is fetched at run time. In the words of that literature, this design is "CAG for the document set of a request type, RAG for the rest" | The cache gives the procedure documents that the request type determines, and the rest stays with search | Documents fixed in advance were more precise than search: 57% of the delivered documents are required, against 15% of the documents search brings. The agent received 9 fewer documents while precision and recall both rose | Replacing search with the cache failed (A2DX pass^1 0.140). Loading everything once does not fit either: if only the first message is classified, 47% of conversations receive no documents, so delivery happens at every message. The saving in cost and latency that this literature aims at was not shown. Latency rose, and the billed estimate is below the baseline's (Section 3.3) but not distinguishable from a rerun of the baseline (A2DP − A2c −$0.0014 [−$0.0052, +$0.0014]). The survey found no figures for a structure that mixes the two, so there is nothing to compare |
> | ExperienceIndex (arXiv 2610.10091). From finished reasoning traces an LLM extracts the experience of each document (what it was used for) and guides new tasks to the relevant documents. The closest structure in the survey | An offline record for each document (which step it is the instruction for, in which cases it is needed) | The records per document worked as keys. When the variant is picked right, the precision of the instruction document is 0.989 | The material differs. The records are written from the documents, the ontology and the tool list, not from finished conversations, and the example table is built by code from the gold of train tasks. Passed conversations received 79–86% of the required documents, so analyzing conversations alone would fall short on recall. That paper's online cost of −50.5% and its quality gain did not appear (by saved cost the difference from the baseline is +$0.0005 [−$0.0010, +$0.0018], and pass^1 is without loss). Its measurements are QA and text-to-SQL, not an agent that acts |
> | Intercom Fin Procedures (product documentation). Procedures fire on intent, knowledge is searched when needed, and customer data is read through connectors. People define the three-way split, and AI drafts procedures from past conversations and documents | The same three-way split, drawn by measurement (71% of the required pairs shared on the procedure side, 0.6% on the product side) | The final structure matches this split. The classifier picks the requested step, the counterpart of intent, well (79% of gold's requested steps) | The trigger conditions that people write could not be left to the model's free judgment. Documents brought in by free-text conditions were required only 27% of the time. A priority rule for when a cached procedure and a searched document disagree (a failure Intercom's documentation names) was not built |
> | Proximity (arXiv 2503.05530). The documents a previous query got back are served again by query similarity | Not taken. The goal was stated as not reusing search results as they are | The caution that deciding hits by similarity alone gives wrong hits was adopted. The classifier picks the key, and code checks that the quote is in the conversation | A cache of search results inherits the precision of the retriever, and that value (0.147) is what this experiment set out to raise |
> | QCR (arXiv 2608.12847) and Salesforce Einstein Article Recommendations (product training material). The first attaches "values to refill" and applicability conditions to procedures. The second learns recommendations from the articles that agents attached to closed cases | Applicability conditions became a list of named cases per step, and documents learned from examples became a table that code builds from train gold. Slots filled at run time for the part that differs by customer were tried on the product side | Picks from the named cases were mostly right (247 of 299) | Slots cut the pass rate in live conversations (A2D pass^1 0.235). 40–49% of the required product documents belong to products never named in the conversation, so there is no value to fill. The examples were also too few: Salesforce asks for at least 1,000 closed cases and train has two tasks per type. Common documents built from train alone have a precision of 0.657, against 0.911 with all tasks |
> | H-EPM (arXiv 2512.07287). Experience is found by step, not by whole trajectory. The position is the last tool called | Documents are given at every customer message, not once at the start. The requirement was set during the design and confirmed on saved trajectories | The step was the right unit. In 42% (Haiku 5.5) and 65% (Sonnet 5.5) of passed conversations the required documents arrive in two or more phases | Not every trigger is caught. In passed Haiku 5.5 conversations, 26% of the required procedure documents first arrived after a look-up of the customer's records or a processing result, not after something the customer said, and delivery hangs on customer messages only. A key that fires on tool results was not built. The classification of later messages also wavers: a step picked at the first message is stable 0.935 of the time, and at the second and third messages 0.424 |
> | Read as cautions for the design: the three stages of a cache hit (AWS's verified cache), checking the document version at serving time (GroundedCache, arXiv 2605.27494), stale answers from a cache trusted by its success count (Many Steps into One, arXiv 2610.17544), and prompt caching that puts shared documents at the front of the prompt | Not built | – | They could not be measured, or the structure differs. The knowledge documents of the benchmark do not change, so no stale cache arises. The delivered block follows the customer message, so it shares no prompt prefix |


## D. Procedure Caching: Details

### D.1 Hypothesis and starting measurements

The premise was that reproducibility needs actions constrained by code or a graph engine. It became concrete as: decide the action from the current state and the customer's reply, and once an action has been graded correct, make it the same the next time. Taking the four trials of a task as four repeats of the same request, the baseline (B0 = A2) was measured without any billed run.

- pass^4 is 0.121 and the hold rate is 0.658 [0.526, 0.763]. Half of the tasks (0.500) pass at least once in four trials, so only keeping a graded pass could take pass^4 that far.
- Two passing trials end in the same state 0.938 of the time, and two failing trials 0.189 of the time. Each failure is a different failure. The state compared is the database after a replay of the calls. Appendix B.2 compares the calls themselves, so the two shares differ.
- 25 tasks diverge at the first call. The most common cause is that the model invents the time for the verification record. All 36 such conversations failed, and fixing the time alone would take pass^1 from 0.307 to 0.341.
- The call history alone is not enough of a state. 57.7% of the decisions are made at a state that another trial reaches too, and there the next call is the same 61.1% of the time. What the customer said has to enter the state.

### D.2 Earlier designs on all 66 test tasks

BR ran four rounds: it starts from an empty graph, and conversations that pass go into the graph of the next round. The other arms ran four trials.

| | B0 (A2) | BT | BX | BR |
|---|---|---|---|---|
| pass^1 | 0.307 | 0.269 | 0.295 | 0.367 |
| pass^4 | 0.121 | 0.091 | 0.121 | 0.182 |
| Hold rate | 0.658 [0.526, 0.763] | 0.610 | 0.658 | 0.739 [0.613, 0.848] |
| Trial pairs that end in the same state | 0.318 | 0.295 | 0.303 | 0.414 |
| Saved cost per conversation | $0.0192 | $0.0194 | $0.0183 | $0.0176–0.0200 |

- BX − B0: pass^1 −0.011 [−0.061, +0.034], pass^4 0.000 [−0.061, +0.061]. Better reproducibility is not supported.
- BX − BT (the same content, executed or given as advice): pass^1 +0.027 [−0.038, +0.095], pass^4 +0.030 [−0.030, +0.091]. Not distinguishable.
- BR: the criterion written before the run was a hold rate of 0.85 or more for support and 0.765 or less for no support. It was 0.739, so it is not supported. BR − B0 is pass^1 +0.061 [−0.004, +0.129] and pass^4 +0.061 [−0.015, +0.152]: the direction is right and the intervals include 0. Fifteen BR conversations were lost to an implementation defect and counted as failures.

### D.3 Where the two earlier designs failed

- **Executable cache (BX).** The thirty fragments of a second build of the plan cache (it marks the source of each argument and has two more fragments than the baseline's 28) were compiled from the documents and the train conversations into procedure entries with conditions, loops and rules for values (25 promoted). The agent calls an entry as a tool and an engine executes it. On the 21 test tasks that the entries cover, a replay with gold's key and values reached the correct state on 9. In live conversations the agent called the engine in only 44 of the 84 covered conversations, sometimes picked another entry with a similar name, and ran with the values given at the start, which missed decisions the customer changed later.

> **Reference note: executable cache (BX) and advice arm (BT).** The premise rested on Salesforce's case and on Procedural Graphs. Two surveys during the design added the rest.
>
> | Reference and its structure | What this design took | What fit | What did not fit |
> |---|---|---|---|
> | Salesforce Agentforce and Rasa CALM (vendor documentation). The LLM issues only fixed commands, and code runs the flow and the transitions | The agent only calls an entry as a tool (procedure and values), and the engine runs the calls, conditions, loops and arguments | Inside the engine it held. Replayed with gold's key and values, 9 of the 10 tasks that ran to the end reached the correct state | Issuing the command stayed with the model. It called the engine in only 44 of the 84 covered conversations and sometimes picked another entry with a similar name. Values were taken once at the start, so decisions the customer changed later were missed |
> | STAGE (arXiv 2608.22538) and JourneyBench (arXiv 2601.00596). An orchestrator follows a fixed graph and gives each node only that node's policy and tools. STAGE raised Pass3 on τ² telecom from 25.0–32.5 to 57.5–92.5 | The engine follows the steps of the procedure | STAGE's ablation named the weak link in advance: on the same graph, letting the LLM choose the next node takes 92.5 down to 45.0. In BX that is what the model chose (when, and which entry). JourneyBench found no difference in normal contexts (0.871 against 0.873), and BX equalled the baseline | STAGE's gain rests on a graph that people reviewed and that covers every task. Here the compiled entries cover 21 of the 66 test tasks, and even on those 21 pass^1 was 0.214, below the baseline's 0.262 (point estimates) |
> | Declarative Skills (arXiv 2606.06923). A code state machine sets the stage of the conversation and restricts the instructions and tools of each stage. On τ-Banking all five models scored below the baseline | Designed the opposite way. The graph handles only the calls of a procedure and does not bind the turns of the conversation. With no entry, the baseline agent runs unchanged | Same direction: on τ-Banking the engine brought no gain. In that paper the accuracy of write arguments fell (72.2% to 53.3%), and here too the engine wrote wrong values: the harmful failures on tasks 045 and 049, which ran with the values given at the start | Not binding the turns was not enough to produce a gain. That paper measured pass^1 only. pass^4, measured here, is 0.121, equal to the baseline |
> | Progressive Crystallization (arXiv 2607.07052). Only behavior verified repeatedly is promoted to a deterministic workflow, and it is demoted when it degrades. Promotion needs at least 10 successes and at least 90% identical action sequences | An entry is promoted only when a replay from the initial state of a train task gives exactly the graded calls (25 of 30) | Verified entries stopped instead of going wrong. On the 21 covered tasks: 9 matched, 9 stopped, 2 fell short, 1 failed harmfully | The amount of verification is far below the reference. As noted at planning time, nearly half of the entries are verified by a single train task. When the compiler was given more documents, table rows that train never executed were promoted and harmful failures went from 1 to 2. Demotion was not built. That report's cost saving (over 70% per case) did not appear either ($0.0183 against $0.0192 per conversation) |
> | Advice against execution. Procedural Graphs (arXiv 2609.09153) finds the position from recent actions and only guides with the graph. The Strands article and Compile, Then Page (arXiv 2607.11346) report that procedures given as text raise repeated pass rates too. No study was found that compares advice and execution of the same content by pass^k | The contrast of BT (the entry returned as text) and BX (the engine executes it) | As the reading that advice is not a weak baseline suggested, execution and advice were not distinguishable (BX − BT pass^1 +0.027 [−0.038, +0.095]). It also matches the weak model falling under the runtime in Compile, Then Page (75.2 to 48.8) | The text side brought no gain either. BT's pass^1 of 0.269 and pass^4 of 0.091 did not beat the baseline (0.307, 0.121). Finding the position from recent actions is weak here too: with a state made of the call history alone, the next call is the same 61.1% of the time (Appendix D.1) |
> | Guards. ToolGuard (arXiv 2507.16459), PolicyGuard (arXiv 2606.29225). Code or a verifier checks a tool call just before it runs and blocks it | An arm that uses the same graph as a gate (BG) was proposed and not built | – | The gain from guards is concentrated in tasks where refusing is correct. The failures of A2 are mostly missing calls and wrong values, so few failures could be fixed by blocking (measured beforehand) |

- **Record graph (BR).** Passed conversations are stored as records, and a conversation is bound to one record and replays it. All 27 conversations replayed to the end passed. Of the 90 chances to hold a pass, 32 left the record and only 16 of those passed. The judge's question was "has this customer said everything the recorded customer said?", so a customer who made the same request in another order or in other words was judged DIFFERENT, and a conversation that left its record could not come back.

> **Reference note: record graph (BR).** BR did not take the structure of a reference. It came from the project's own idea: act on the current state and the customer's reply alone, and make an action that was once correct the same the next time. Below it is compared with structures read in the two surveys.
>
> | Reference and its structure | Its counterpart in this design | What fit | What did not fit |
> |---|---|---|---|
> | Record and replay systems (muscle-mem, Stagehand, workflow-use, Skyvern; vendor material). Code replays a stored trajectory of tool calls and hands over to the agent when it fails. In the survey, every case where consistency rose had code executing the stored actions | Code re-issues the calls of a passed conversation and hands states that are not in the record to the model | What code replayed was right. All 27 conversations replayed to the end passed, and no conversation applied another task's record. The key that puts correctness before hit rate (verified customer plus record snapshot) paid off, in line with Stagehand's stated policy | That family replays in environments with no user and hands over when execution fails. In a conversation the split happens at what the customer says, not at execution. Of the 90 chances to hold, 32 left the record and only 16 of those passed. The survey found no case that looks up a cache by conversation state, so there was no design to compare with |
> | DeltaReplay (arXiv 2610.11707). At each step the model chooses among replaying, replaying with changed arguments, and discarding the memory | At every customer message a judgment of whether the conversation still matches the record | The check before replay prevented wrong application (0 cases) | The unit of discarding did not fit. After one DIFFERENT, BR drops the whole record and cannot return, and customers who said the same thing in another order fell into this. BRT drops only that path at that point |
> | Declarative Skills (arXiv 2606.06923). A code state machine that drives the conversation lowered the scores on τ-Banking | For states not seen before the engine does not drive and hands over to the model | The pass rate did not fall (BR − B0 pass^1 +0.061 [−0.004, +0.129]) | What followed the handover cut reproducibility. In conversations that left the record, the model gave a different recommendation on its own and the customer followed it |

### D.4 The BRT round in detail (42 tasks with a passed path)

One round was run with a tree that held every conversation of B0's four trials and BR's four rounds.

| | Pass rate | Saved cost per conversation |
|---|---|---|
| B0, 4 trials | 81 / 168 = 0.482 | $0.0172 |
| BR, 4 rounds | 97 / 168 = 0.577 | $0.0167 |
| BR's chances to hold a pass (the reference point of BRT's criterion) | 60 / 90 = 0.667 | – |
| **BRT, 1 round** | **34 / 42 = 0.810 [0.690, 0.929]** | $0.0148 |

- The reading was fixed before the round: against BR's 0.667, a pass rate of 0.80 or more with at most two conversations that apply another task's path counts as an improvement, and 0.70 or less as none. The round gave 0.810 with one such conversation. It is close to the line: one more failed task would have given 0.786 and no verdict.
- 26 conversations were replayed to the end (25 passed), 2 ended on a path (2 passed), and 14 ended on no path (7 passed). None was lost.
- The judge was called 472 times: SAME 125, ACTION 29, NOT_YET 87, DIFFERENT 231.
- One conversation applied another task's path. Under a key with no verified customer it gave another task's first reply word for word. No call was made and the conversation passed.
- By saved cost BRT is 14% below B0 on the same 42 tasks (−$0.0025 [−$0.0050, +$0.0000]). The upper end of the interval touches 0.
- By billed estimate the result depends on the baseline run. Against B0 it is 29% lower with an interval clear of 0 (−$0.0060 [−$0.0113, −$0.0018]). Against A2c, a rerun of the same setting, it is 15% lower with an interval that includes 0 (−$0.0026 [−$0.0057, +$0.0003]). The gap comes from conversations with a request over 100,000 tokens: 14 of 168 in B0, 6 in A2c, and none of the 42 in BRT, whose largest request had 99,597 tokens, just under the line.
- The 42 tasks were chosen as the tasks that passed at least once in the conversations of B0 and BR. The pass rates of B0 and BR are measured on the very conversations used for the choice, so they lean high, and only BRT is a new round.

> **Reference note: trajectory tree (BRT).** The structure was taken from one place, GDP-Zero (arXiv 2305.13660). At every turn it chooses the next dialogue act by open-loop MCTS, and it builds a new tree each turn and keeps nothing between conversations. Taken: the definition of a node, the visit count and value of each branch, and the cache of responses at a node. Not taken: the search. Compared element by element.
>
> | Element of GDP-Zero | What this design took | What fit | What did not fit |
> |---|---|---|---|
> | A node is not an utterance but the sequence of dialogue acts up to that turn (open-loop). Utterances are generated again at each visit | The state is the set of calls that changed the customer's records, and what the customer said is not in the state. The position is computed again from the calls at every turn | What the customer says differs between trials (of 144 turns, in only 108 did the customer of another trial say the recorded value word for word). With the wording out of the state, a conversation stayed on its path when the wording changed. Conversations replayed to the end were 27 of 90 chances to hold in BR and 26 of 42 conversations in BRT | Dialogue acts come in 7 kinds, so conversations gather in one tree. Here an action is a group of calls with arguments, and it does not gather across tasks: even in a tree of all tasks built from tool names alone, 0.585 of the states are reached by another task and there the next tool is the same 0.509 of the time. So the tree exists only under a customer's key and knows nothing of requests it has not seen. The authors also note that the method may not suit task-oriented dialogue with a large action space |
> | Each branch has a visit count N and a value Q, back-propagated after each simulation. At the end the act with the largest N is chosen | One real conversation stands where one simulation would. Each branch keeps the number of paths through it, the number graded and the number passed | Failed conversations and conversations without a grade are kept as statistics instead of being discarded. The choice among several passed paths of one request is deterministic | Choosing by N was weak. On the four saved trials, choosing by visit count gives a pass rate of 0.381 and choosing by grade gives 0.492. So only a graded pass earns replay. Q, a success probability estimated by an LLM, is not used |
> | Each node has a cache of simulated responses | What real customers said at that point is kept with the passed paths. The three passed paths closest in wording are the candidates and the evidence for the judge | Asking "does the next step fit this customer" instead of matching text replayed 61 of the 62 pairs with the same correct action in the offline evaluation | The cache is material for a model's judgment, not a key. The judgment itself wavers (NOT_YET once and SAME once on the same question). The structure could not stop the 8 conversations where the simulated customer chose differently |
> | The search: selection by PUCT, expansion with an LLM as prior policy, a simulated user | Not taken | – | Calls that change state cannot be tried out in advance. Dozens of LLM calls per turn run against the first claim (lower cost), and an exploration term runs against reproducibility |
> | The tree is built again each turn and not kept between conversations | The opposite. Keeping it between conversations is the purpose of this structure | The pass rate on requests seen before is 0.810 | The reference has no counterpart, so there is nothing to compare. The survey found no work that keeps a tree built per turn across conversations. This measurement is one round with a different store size (Appendix D.6) |
>
> Two structures read in the survey are compared as well, though the design record does not cite them. DeltaReplay (arXiv 2610.11707, screen operation tasks, no user) found that replaying stored actions without a check was worse than no memory (9.1% against 63.6%), and that choosing at each step among replaying, replaying with changed arguments and discarding reached 86.4%. BRT's four verdicts stand in that place, and none of the 307 calls that code re-issued failed. WISE-Flow (arXiv 2601.08158) raised pass^3 on τ² telecom from 0.272 to 0.421 with the experience of the evaluated tasks themselves. BRT's figure is of the same kind: a replay of requests seen before, not a score on new ones.

### D.5 BR by round and by record on the same 42 tasks (post hoc)

BR's 0.577 mixes in conversations whose task had no record in the graph. BR's records come only from the passes of earlier rounds, and its first round starts from an empty graph.

| BR round | Passed | Conversations whose task had a record | Conversations without a record | Lost |
|---|---|---|---|---|
| First (empty graph) | 24 / 42 = 0.571 | – | 24 / 42 = 0.571 | 2 |
| Second | 24 / 42 = 0.571 | 16 / 24 = 0.667 | 8 / 18 = 0.444 | 2 |
| Third | 22 / 42 = 0.524 | 20 / 32 = 0.625 | 2 / 10 = 0.200 | 2 |
| Fourth | 27 / 42 = 0.643 | 24 / 34 = 0.706 | 3 / 8 = 0.375 | 1 |
| Second to fourth | 73 / 126 = 0.579 | 60 / 90 = 0.667 | 13 / 36 = 0.361 | 5 |

- More records did not raise BR's pass rate: 0.571 in the first round, which has no records, and 0.579 in the second to fourth rounds. The 7 lost conversations count as failures. Without them the four rounds give 97 / 161 = 0.602.
- The 90 conversations with a record are the chances to hold in the table of D.4. 27 were replayed to the end (27 passed), 32 left the record (16 passed), 15 ended on the record (13 passed), 13 were never bound to a record (4 passed), and 3 were lost.

BR's fourth round, where it had the most records, against BRT on the same tasks:

| Tasks | Count | BR, fourth round | BRT | BRT − BR, fourth round |
|---|---|---|---|---|
| Tasks where BR had a record too (passed in the first to third rounds) | 34 | 24 / 34 = 0.706 | 28 / 34 = 0.824 | +0.118 [−0.029, +0.265] |
| Tasks where BR had no record (a passed path only in B0's trials or BR's fourth round) | 8 | 3 / 8 = 0.375 | 6 / 8 = 0.750 | +0.375 [+0.125, +0.750] |
| All 42 tasks | 42 | 27 / 42 = 0.643 | 34 / 42 = 0.810 | +0.167 [+0.024, +0.310] |

- The difference in passes is 7 (34 against 27). Four come from the 34 tasks where both had a record (28 against 24) and three from the 8 tasks where only BRT had a path (6 against 3). On those 8 tasks BR had nothing to replay, so that part of the difference compares the size of the stores, not the structures.
- On the 34 tasks where both had a record, the interval includes 0. Even there BRT's tree holds more paths (those of B0's trials and of BR's fourth round), so +0.118 is not the share of the structure alone (Appendix D.6). The interval on the 8 tasks is for reference only, because the tasks are few.
- Against the mean of BR's four rounds, BRT − BR is +0.232 [+0.101, +0.357].

### D.6 Where it departed from the hypothesis, and what was not shown

- The state is not "a summary of the conversation so far" but a canonical form built from the calls. A summary is not the same twice, and even the agent's look-ups were the same across four trials in only 16 tasks.
- The gate opens on a model's judgment, not on matching text. Of 144 turns, in 108 the customer of another trial said the recorded value word for word.
- What the engine enforces is not a general procedure made from documents but actions that grading has already found correct. Replay holds for the same customer in the same situation.
- The judge model itself wavers. On the same question it answered NOT_YET once and SAME once.
- The number of stored conversations differs. BR was measured with the records of one to three earlier rounds, and BRT with a tree that held all of B0's four trials and BR's four rounds. The share of the structure and the share of the store cannot be separated.
- One round on 42 tasks, measured after the fact. The tree was built from graded test conversations, so the result is a replay of requests seen before and not a score of generalization. BRT's own hold rate and pass^4, and the 24 tasks without a passed path, were not measured.
