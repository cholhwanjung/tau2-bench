#!/usr/bin/env bash
# The steps that reproduce the report's experiments on banking_knowledge, one command each.
# Usage: bash src/experiments/tau_knowledge/reproduce.sh <step> [part]
#   setup         Install the dependencies, make .env from .env.example and run the tests. No model call.
#   build [part]  Build the caches (billed, once). Parts, in the order they need each other:
#                   ontology   Sonnet 5.5 extracts the procedures of 60 documents, then rules build and check
#                              the ontology (about $1).
#                   plan       Sonnet 5.5 solves the 22 train tasks 8 times with the required documents given
#                              (176 conversations, about $16). The plan cache is built from the conversations
#                              that pass the corrected grading.
#                   retrieval  Sonnet 5.5 writes the document records, lines, cases and dependencies of the
#                              retrieval cache (about $2.50).
#   run [part]    Run the conditions on the 66 test tasks (billed). Parts:
#                   baseline   Haiku 5.5 (A0), the ontology alone (A1) and + plan caching (A2): 4 trials each,
#                              side by side ($5 to $7 a run).
#                   sonnet     Sonnet 5.5 with search only, 2 trials (about $33).
#                   rerun      + plan caching once more, saved as A2c ($5 to $7).
#                   retrieval  + retrieval caching (A2DP), 4 trials ($5 to $7).
#                   procedure  + procedure caching (BRT): the tree is filled from the four trials of A2, then one
#                              round runs on the tasks that have a passed path (under $1). Needs the baseline part.
#                              Saved as BRT_b0, apart from the report's own round, whose tree held more runs.
#   score         The corrected grading of the runs that exist, and the tables of the baseline experiment.
#                 No model call.
# Without a part, build and run do all their parts in the order above. A part that was stopped goes on where it
# was when it is started again. The dollar figures are what the report's own runs cost, for the Haiku 5.5 runs by
# the billed estimate.
# Keys: ANTHROPIC_API_KEY and OPENAI_API_KEY (search embeddings) in .env.
# PLAN_CACHE=dir puts the plan cache elsewhere (default data/tau2/domains/banking_knowledge/plan_cache).
# The agent of + retrieval caching starts only with the classifier prompt it is pinned to (STEP_PROMPT in
# delivery_agent.py). The prompt holds lines that a model writes in build retrieval, so that part ends by checking
# it: with a cache that was built anew it names the new hash, which goes into STEP_PROMPT by hand.
# Results: data/simulations/<run name>/results.json with a log next to it; score writes data/simulations/analysis.md.

set -euo pipefail
cd "$(dirname "$0")/../../.."
export LOGURU_LEVEL=${LOGURU_LEVEL:-WARNING}  # tau2 logs its registry at every start
export PLAN_CACHE=${PLAN_CACHE:-data/tau2/domains/banking_knowledge/plan_cache}  # the run scripts read it too
ONTOLOGY=data/tau2/domains/banking_knowledge/ontology
K=src/experiments/tau_knowledge
D=data/simulations
H=haiku55-low_haiku55-low

py() { PYTHONPATH=src uv run python -m "experiments.tau_knowledge.$1" "${@:2}"; }
say() { echo "== $*"; }
usage() { sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; }

setup() {
  uv sync --extra knowledge
  [ -f .env ] || cp .env.example .env
  uv run --with pytest python -m pytest $K/tests -q
  echo "Put ANTHROPIC_API_KEY and OPENAI_API_KEY into .env before a billed step."
}

build_ontology() {
  say "ontology: extraction by Sonnet 5.5 (billed), then the build and its checks"
  py ontology extract
  py ontology build
}

build_plan() {
  local run=$D/bk_plan_train_G_sonnet55-low_haiku55-low
  say "plan cache: Sonnet 5.5 on the 22 train tasks, 8 trials (billed)"
  AGENT=sonnet55 EFFORT=low USER_EFFORT=low TRIALS=8 bash $K/run_plan_cache.sh train G
  say "plan cache: built from the conversations that pass the corrected grading"
  py score "$run/results.json" --passes "$run/passes.json"
  py plan_cache build "$run/results.json" --passes "$run/passes.json" --out "$PLAN_CACHE"
}

build_retrieval() {
  say "retrieval cache: records, lines, cases and dependencies by Sonnet 5.5 (billed), then the train examples"
  py doc_records write
  py when_lines write
  py doc_delivery lines
  py doc_delivery cases
  py doc_delivery deps
  py step_examples
  say "the classifier prompt against STEP_PROMPT in $K/delivery_agent.py"
  uv run python -c "from experiments.tau_knowledge.delivery_agent import pipelines; pipelines()" 2>&1 | tail -n 1 \
    || { echo "Put the first hash into STEP_PROMPT in $K/delivery_agent.py: + retrieval caching starts only with the prompt it is pinned to."; exit 1; }
}

run_baseline() {
  say "Haiku 5.5 (A0), the ontology alone (A1), + plan caching (A2): 4 trials each (billed)"
  EFFORT=low USER_EFFORT=low TRIALS=4 bash $K/run_plan_cache.sh test A0 A1 A2
}

run_sonnet() {
  say "Sonnet 5.5 with search only: 2 trials (billed)"
  AGENT=sonnet55 EFFORT=low USER_EFFORT=low TRIALS=2 bash $K/run_plan_cache.sh test A0
}

run_rerun() {
  say "+ plan caching once more, saved as A2c: 4 trials (billed)"
  EFFORT=low USER_EFFORT=low TRIALS=4 bash $K/run_plan_cache.sh test A2:c
}

run_retrieval() {  # A2's settings with the agent that delivers the cached documents
  local name=bk_deliv_test_A2DP_$H spec llm args tasks
  [ -f "$ONTOLOGY/step_examples.json" ] && [ -f "$PLAN_CACHE/plans.json" ] || { echo "no retrieval cache in $ONTOLOGY or no plan cache in $PLAN_CACHE: start with the step build"; exit 1; }
  spec=$(py models haiku55 low)
  llm=$(sed -n 1p <<<"$spec"); args=$(sed -n 2p <<<"$spec")
  tasks=$(uv run python -c "import json; print(' '.join(json.load(open('$K/split.json'))['test']))")
  mkdir -p $D
  say "+ retrieval caching (A2DP): $(wc -w <<<"$tasks" | tr -d ' ') tasks x 4 trials (billed), log in $D/$name.log"
  TAU2_PLAN_CACHE="$PLAN_CACHE" py delivery_agent run \
    --domain banking_knowledge --log-level WARNING --save-to "$name" --auto-resume \
    --agent delivery_procedure_agent --agent-llm "$llm" --agent-llm-args "$args" \
    --user-llm "$llm" --user-llm-args "$args" --seed 300 \
    --retrieval-config openai_embeddings --retrieval-config-kwargs "{\"ontology_dir\": \"$ONTOLOGY\"}" \
    --max-concurrency 6 --task-ids $tasks --num-trials 4 > "$D/$name.log" 2>&1 || { tail -n 3 "$D/$name.log"; exit 1; }
}

run_procedure() {
  local a2=$D/bk_plan_test_A2_$H/results.json tree=$D/tree_test.json tasks
  [ -f "$a2" ] || { echo "no run of + plan caching (A2) at $a2: start with the part baseline"; exit 1; }
  say "+ procedure caching (BRT): the tree of the four trials of A2"
  py trajectory_tree add --offline --label b0: "$a2" "$tree"
  tasks=$(uv run python -c "import json; print(' '.join(sorted({p['source'].split(':')[1].split('/')[0] for p in json.load(open('$tree'))['paths'] if p['grade']})))")
  say "+ procedure caching (BRT): one round on the $(wc -w <<<"$tasks" | tr -d ' ') tasks with a passed path (billed)"
  TREE=$tree ROUNDS=1 TAG=_b0 TASKS="$tasks" bash $K/run_tree_rounds.sh test
}

score() {
  local runs=() pairs=() name tasks brt
  for name in bk_plan_test_A0_$H bk_plan_test_A1_$H bk_plan_test_A2_$H bk_plan_test_A2c_$H bk_plan_test_A0_sonnet55-low_haiku55-low bk_deliv_test_A2DP_$H; do
    if [ -f "$D/$name/results.json" ]; then runs+=("$D/$name/results.json"); fi
  done
  [ ${#runs[@]} -gt 0 ] || { echo "no run under $D yet: start with the step run"; exit 1; }
  say "corrected grading"
  py score "${runs[@]}"
  for brt in $D/bk_engine_test_BRT_b0_r1_$H/results.json $D/bk_engine_test_BRT_r1_$H/results.json; do  # this script's round, and the report's own where it is saved
    if [ -f "$brt" ]; then
      tasks=$(uv run python -c "import json; print(' '.join(sorted({s['task_id'] for s in json.load(open('$brt'))['simulations']})))")
      say "on the $(wc -w <<<"$tasks" | tr -d ' ') tasks of the procedure caching round: + plan caching (A2), then the round"
      py score --tasks "$tasks" "$D/bk_plan_test_A2_$H/results.json" "$brt"
    fi
  done
  for name in A0 A1 A2; do
    if [ -f "$D/bk_plan_test_${name}_$H/results.json" ]; then pairs+=("$name=$D/bk_plan_test_${name}_$H/results.json"); fi
  done
  if [ -f "$D/bk_plan_test_A0_sonnet55-low_haiku55-low/results.json" ]; then pairs+=("S0=$D/bk_plan_test_A0_sonnet55-low_haiku55-low/results.json"); fi
  if [ ${#pairs[@]} -gt 0 ]; then
    say "tables of the baseline experiment (stored grading, intervals, cost, latency): $D/analysis.md"
    py plan_cache_analysis "${pairs[@]}" --plans "$PLAN_CACHE" --out "$D/analysis.md" > /dev/null
  fi
}

step=${1:-}; part=${2:-}
case "$step" in
  setup) setup ;;
  build)
    for one in ${part:-ontology plan retrieval}; do
      case "$one" in ontology|plan|retrieval) "build_$one" ;; *) usage; exit 2 ;; esac
    done ;;
  run)
    for one in ${part:-baseline sonnet rerun retrieval procedure}; do
      case "$one" in baseline|sonnet|rerun|retrieval|procedure) "run_$one" ;; *) usage; exit 2 ;; esac
    done ;;
  score) score ;;
  *) usage; exit 2 ;;
esac
