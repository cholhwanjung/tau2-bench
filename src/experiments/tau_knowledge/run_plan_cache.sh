#!/usr/bin/env bash
# Runs for the ontology and plan-cache experiment on banking_knowledge (PLAN-banking-ontology-plan-cache.md).
# Usage: [AGENT=haiku55] [EFFORT=none] [USERSIM=haiku55] [USER_EFFORT=none] [TRIALS=2] [CONC=6] \
#          bash src/experiments/tau_knowledge/run_plan_cache.sh <train|test> <ARM...>
#   train: the 22 train tasks of split.json. Whatever is chosen or tuned is chosen on these: the effort
#          (stage 0 smoke) and, later, the passing runs the plan cache is built from (stage 2).
#   test:  the 66 test tasks. Reported runs only (stages 3 and 4).
#   ARM:   G   golden_retrieval: the required documents are in the prompt (the oracle of the effort smoke)
#          A0  openai_embeddings on the original documents (baseline)
#          A1  A0 + ontology card + ontology-scoped KB_search (ontology_retrieval.py)
#          A2, R1  plan cache and raw replay: not built yet
#   The arms of one call run at the same time, each with $CONC simulations, so that latency is measured
#   under the same API load in every arm.
#   Models: AGENT and USERSIM are preset names from models.py, EFFORT and USER_EFFORT one of none low medium high.
#   Stage 0: EFFORT=none ... train G A0; then EFFORT=low ... train G, and so on until G passes 25%.
#   Stage 3: ... test A0 A1.  Stage 4: TRIALS=4 ... test A0 A1 adds trials 3 and 4 to the same files (resume).
# Fixed: seed 300.
# Results: data/simulations/bk_plan_<mode>_<arm>_<agent>-<effort>_<usersim>-<effort>/results.json, log next
#          to it. Re-running resumes; another model or effort gets its own directory.
set -u
cd "$(dirname "$0")/../../.."
MODE=${1:?mode train|test}; shift
case "$MODE" in train|test) ;; *) echo "mode must be train|test"; exit 1 ;; esac
[ $# -gt 0 ] || { echo "give at least one arm (G A0 A1)"; exit 1; }
AGENT=${AGENT:-haiku55}; EFFORT=${EFFORT:-none}
USERSIM=${USERSIM:-haiku55}; USER_EFFORT=${USER_EFFORT:-none}
CONC=${CONC:-6}; TRIALS=${TRIALS:-2}
ONTOLOGY=${ONTOLOGY:-data/tau2/domains/banking_knowledge/ontology}
arm_config() {  # sets RC and KW, or stops before anything is started
  case "$1" in
    G)  RC=golden_retrieval;  KW="" ;;
    A0) RC=openai_embeddings; KW="" ;;
    A1) RC=openai_embeddings; KW="{\"ontology_dir\": \"$ONTOLOGY\"}"
        [ -f "$ONTOLOGY/ontology.json" ] || { echo "no ontology at $ONTOLOGY: run 'python -m experiments.tau_knowledge.ontology build' first"; exit 1; } ;;
    A2|R1) echo "arm $1 needs the plan cache, which is not built yet"; exit 1 ;;
    *) echo "unknown arm $1"; exit 1 ;;
  esac
}
for arm in "$@"; do arm_config "$arm"; done
spec() { uv run python -m experiments.tau_knowledge.models "$1" "$2"; }
AGENT_SPEC=$(spec "$AGENT" "$EFFORT") || exit 1
USER_SPEC=$(spec "$USERSIM" "$USER_EFFORT") || exit 1
AGENT_LLM=$(sed -n 1p <<<"$AGENT_SPEC"); AGENT_ARGS=$(sed -n 2p <<<"$AGENT_SPEC")
USER_LLM=$(sed -n 1p <<<"$USER_SPEC"); USER_ARGS=$(sed -n 2p <<<"$USER_SPEC")
TASKS=$(uv run python -c "import json; print(' '.join(json.load(open('src/experiments/tau_knowledge/split.json'))['$MODE']))") || exit 1
mkdir -p data/simulations
echo "agent $AGENT_LLM $AGENT_ARGS | user $USER_LLM $USER_ARGS"
echo "$MODE: $(wc -w <<<"$TASKS" | tr -d ' ') tasks x $TRIALS trials, $CONC at a time in each arm"
pids=(); names=()
for arm in "$@"; do
  arm_config "$arm"
  name="bk_plan_${MODE}_${arm}_${AGENT}-${EFFORT}_${USERSIM}-${USER_EFFORT}"
  echo "[$(date +%H:%M:%S)] start $name retrieval=$RC kwargs=${KW:-none}"
  uv run tau2 run --domain banking_knowledge --log-level WARNING --save-to "$name" --auto-resume \
    --agent llm_agent --agent-llm "$AGENT_LLM" --agent-llm-args "$AGENT_ARGS" \
    --user-llm "$USER_LLM" --user-llm-args "$USER_ARGS" --seed 300 \
    --retrieval-config "$RC" ${KW:+--retrieval-config-kwargs "$KW"} \
    --max-concurrency "$CONC" --task-ids $TASKS --num-trials "$TRIALS" > "data/simulations/$name.log" 2>&1 &
  pids+=($!); names+=("$name")
done
status=0
for i in "${!pids[@]}"; do
  wait "${pids[$i]}"; rc=$?
  echo "[$(date +%H:%M:%S)] done  ${names[$i]} exit=$rc"
  [ $rc -eq 0 ] || status=1
done
exit $status
