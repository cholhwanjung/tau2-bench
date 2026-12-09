#!/usr/bin/env bash
# Live arms of the procedure-engine experiment on banking_knowledge (PLAN-conversation-path-cache.md 24.15, stage 2).
# Usage: [TRIALS=4] [CONC=6] [TASKS="task_021 task_036"] bash src/experiments/tau_knowledge/run_procedure_engine.sh <train|test> <ARM...>
#   train: the 22 train tasks of split.json (the pilot); test: the 66 test tasks.
#   ARM:  B0  arm A2 run again (plan_agents.plan_cache_agent): the resolver and the cached fragments as text
#         BT  B0 + one tool per promoted entry, answered with the entry written out (procedure_text_agent)
#         BX  B0 + the same tools, answered by the engine running the entry (procedure_engine_agent)
#         ARM:TAG  the arm once more, saved under ARMTAG
#   Every arm runs as A2 was run: Haiku 5.5 at effort low for the agent and the customer, openai_embeddings
#   retrieval with the ontology, the plan cache in $PLAN_CACHE (default experiment-notes/plan-cache/corrected,
#   the cache of the A2 test run), seed 300. The entries are read from $GRAPHS, which
#   `python -m experiments.tau_knowledge.procedure_agents graphs` writes.
# Results: data/simulations/bk_engine_<mode>_<arm>_haiku55-low_haiku55-low/results.json, log next to it.
#   Re-running resumes. The arms of one call run at the same time, each with $CONC simulations.
set -u
cd "$(dirname "$0")/../../.."
MODE=${1:?mode train|test}; shift
case "$MODE" in train|test) ;; *) echo "mode must be train|test"; exit 1 ;; esac
[ $# -gt 0 ] || { echo "give at least one arm (B0 BT BX, or ARM:TAG)"; exit 1; }
CONC=${CONC:-6}; TRIALS=${TRIALS:-4}
ONTOLOGY=${ONTOLOGY:-data/tau2/domains/banking_knowledge/ontology}
PLAN_CACHE=${PLAN_CACHE:-experiment-notes/plan-cache/corrected}
GRAPHS=${GRAPHS:-experiment-notes/procedure-engine/live/graphs.json}
[ -f "$PLAN_CACHE/plans.json" ] || { echo "no plan cache at $PLAN_CACHE"; exit 1; }
[ -f "$GRAPHS" ] || { echo "no entries at $GRAPHS: run 'python -m experiments.tau_knowledge.procedure_agents graphs' first"; exit 1; }
for arm in "$@"; do case "${arm%%:*}" in B0|BT|BX) ;; *) echo "unknown arm $arm"; exit 1 ;; esac; done
spec() { uv run python -m experiments.tau_knowledge.models "$1" "$2"; }
AGENT_SPEC=$(spec haiku55 low) || exit 1
AGENT_LLM=$(sed -n 1p <<<"$AGENT_SPEC"); AGENT_ARGS=$(sed -n 2p <<<"$AGENT_SPEC")
TASKS=${TASKS:-$(uv run python -c "import json; print(' '.join(json.load(open('src/experiments/tau_knowledge/split.json'))['$MODE']))")} || exit 1
KW="{\"ontology_dir\": \"$ONTOLOGY\"}"
mkdir -p data/simulations
echo "agent and customer $AGENT_LLM $AGENT_ARGS; $MODE: $(wc -w <<<"$TASKS" | tr -d ' ') tasks x $TRIALS trials, $CONC at a time in each arm"
pids=(); names=()
for arm in "$@"; do
  case "${arm%%:*}" in B0) AG=plan_cache_agent ;; BT) AG=procedure_text_agent ;; BX) AG=procedure_engine_agent ;; esac
  name="bk_engine_${MODE}_${arm/:/}_haiku55-low_haiku55-low"
  echo "[$(date +%H:%M:%S)] start $name agent=$AG"
  TAU2_PLAN_CACHE="$PLAN_CACHE" TAU2_PROCEDURE_GRAPHS="$GRAPHS" PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_run run \
    --domain banking_knowledge --log-level WARNING --save-to "$name" --auto-resume \
    --agent "$AG" --agent-llm "$AGENT_LLM" --agent-llm-args "$AGENT_ARGS" \
    --user-llm "$AGENT_LLM" --user-llm-args "$AGENT_ARGS" --seed 300 \
    --retrieval-config openai_embeddings --retrieval-config-kwargs "$KW" \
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
