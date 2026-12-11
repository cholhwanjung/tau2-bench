#!/usr/bin/env bash
# Runs for the ontology and plan-cache experiment on banking_knowledge (PLAN-banking-ontology-plan-cache.md).
# Usage: [AGENT=haiku55] [EFFORT=none] [USERSIM=haiku55] [USER_EFFORT=none] [TRIALS=2] [CONC=6] \
#          bash src/experiments/tau_knowledge/run_plan_cache.sh <train|test> <ARM...>
#   train: the 22 train tasks of split.json. Whatever is chosen or tuned is chosen on these: the common
#          effort and the customer simulator's setting (stage 0) and, later, the passing runs of the large
#          model the plan cache is built from (stage 2).
#   test:  the 66 test tasks. Reported runs only (stages 3 and 4).
#   ARM:   G   golden_retrieval: the required documents are in the prompt (the oracle of stage 0 and the
#              setting in which the large model collects successes)
#          A0  openai_embeddings on the original documents (baseline)
#          A1  A0 + ontology card + ontology-scoped KB_search (ontology_retrieval.py)
#          A2  A1 + plan cache: a resolver call at each of the first four customer utterances, then the cached
#              plan fragments of the procedures it names (plan_agents.py, agent plan_cache_agent)
#          R1  A1 + raw replay: the passing train conversation with the most similar first utterance, values
#              included (agent raw_replay_agent)
#          A2 and R1 read $PLAN_CACHE, which `python -m experiments.tau_knowledge.plan_cache build` writes
#          from the large model's passing train runs; R1 also needs `... plan_cache embed`.
#          ARM:TAG  the arm ARM once more, saved under the name ARMTAG (A2:c writes bk_plan_<mode>_A2c_...):
#              a repeat at the same time as the other arms of the call, kept apart from the earlier run of ARM
#   The arms of one call run at the same time, each with $CONC simulations, so that latency is measured
#   under the same API load in every arm.
#   Models: AGENT and USERSIM are preset names from models.py, EFFORT and USER_EFFORT one of none low medium high.
#          Capability is varied by model size, not by effort: the small model (haiku55) runs the arms, the
#          large one (sonnet55) collects the train successes and gives the baseline S0. Both use one EFFORT.
#   Stage 0: EFFORT=low ... train G A0, and AGENT=sonnet55 EFFORT=low ... train G.
#   Stage 2: AGENT=sonnet55 EFFORT=low TRIALS=4 ... train G adds trials to the same file (resume), up to 8.
#   Stage 3: EFFORT=low ... test A0 A1, and for S0 AGENT=sonnet55 EFFORT=low ... test A0.
#   Stage 4: TRIALS=4 ... test A0 A1 adds trials 3 and 4 to the same files (resume).
# Fixed: seed 300.
# Results: data/simulations/bk_plan_<mode>_<arm>_<agent>-<effort>_<usersim>-<effort>/results.json, log next
#          to it. Re-running resumes; another model or effort gets its own directory.
set -u
cd "$(dirname "$0")/../../.."
MODE=${1:?mode train|test}; shift
case "$MODE" in train|test) ;; *) echo "mode must be train|test"; exit 1 ;; esac
[ $# -gt 0 ] || { echo "give at least one arm (G A0 A1 A2 R1, or ARM:TAG)"; exit 1; }
AGENT=${AGENT:-haiku55}; EFFORT=${EFFORT:-none}
USERSIM=${USERSIM:-haiku55}; USER_EFFORT=${USER_EFFORT:-none}
CONC=${CONC:-6}; TRIALS=${TRIALS:-2}
ONTOLOGY=${ONTOLOGY:-data/tau2/domains/banking_knowledge/ontology}
PLAN_CACHE=${PLAN_CACHE:-data/tau2/domains/banking_knowledge/plan_cache}
arm_config() {  # sets RC, KW and AG, or stops before anything is started
  AG=llm_agent; KW=""
  case "$1" in
    G)  RC=golden_retrieval ;;
    A0) RC=openai_embeddings ;;
    A1|A2|R1) RC=openai_embeddings; KW="{\"ontology_dir\": \"$ONTOLOGY\"}"
        [ -f "$ONTOLOGY/ontology.json" ] || { echo "no ontology at $ONTOLOGY: run 'python -m experiments.tau_knowledge.ontology build' first"; exit 1; } ;;
    *) echo "unknown arm $1"; exit 1 ;;
  esac
  case "$1" in
    A2) AG=plan_cache_agent
        [ -f "$PLAN_CACHE/plans.json" ] || { echo "no plan cache at $PLAN_CACHE: run 'python -m experiments.tau_knowledge.plan_cache build' first"; exit 1; } ;;
    R1) AG=raw_replay_agent
        grep -q '"embedding"' "$PLAN_CACHE/replay.json" 2>/dev/null || { echo "no embedded records at $PLAN_CACHE: run 'python -m experiments.tau_knowledge.plan_cache build' and 'embed' first"; exit 1; } ;;
  esac
}
for arm in "$@"; do arm_config "${arm%%:*}"; done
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
  arm_config "${arm%%:*}"
  name="bk_plan_${MODE}_${arm/:/}_${AGENT}-${EFFORT}_${USERSIM}-${USER_EFFORT}"
  echo "[$(date +%H:%M:%S)] start $name agent=$AG retrieval=$RC kwargs=${KW:-none}"
  TAU2_PLAN_CACHE="$PLAN_CACHE" uv run tau2 run --domain banking_knowledge --log-level WARNING --save-to "$name" --auto-resume \
    --agent "$AG" --agent-llm "$AGENT_LLM" --agent-llm-args "$AGENT_ARGS" \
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
