#!/usr/bin/env bash
# Rounds of the trajectory-tree arm BRT on banking_knowledge (PLAN-conversation-path-cache.md 24.15, the trajectory tree).
# Usage: [ROUNDS=4] [CONC=6] [TAG=""] [TREE=path/to/tree.json] [ADVICE=1] [TASKS="task_021 task_036"] bash src/experiments/tau_knowledge/run_tree_rounds.sh <train|test>
#   A round runs every task once with tree_agent (tree_agents.py) and the tree of the rounds before it. The first
#   round's tree is empty, or the one in $TREE: a tree made from conversations that were already run
#   (trajectory_tree.py add --offline) lets one round measure what four rounds from an empty tree would.
#   After a round every conversation is stored in the tree with its corrected grade, passed or not
#   (trajectory_tree.py add). The grading of a round's task is used only for the rounds after it.
#   Every round runs as A2 and BR were run: Haiku 5.5 at effort low for the agent and the customer,
#   openai_embeddings retrieval with the ontology, the plan cache in $PLAN_CACHE, seed 300 + the round's number.
# Results: data/simulations/bk_engine_<mode>_BRT<TAG>_r<n>_haiku55-low_haiku55-low/results.json, log next to it;
#   trees: experiment-notes/procedure-engine/tree/<mode><TAG>/tree_r<n>.json (the tree after round n).
#   Re-running resumes: a finished round is not run again, its tree is written again from its results.
set -u
cd "$(dirname "$0")/../../.."
MODE=${1:?mode train|test}
case "$MODE" in train|test) ;; *) echo "mode must be train|test"; exit 1 ;; esac
CONC=${CONC:-6}; ROUNDS=${ROUNDS:-4}; TAG=${TAG:-}; TREE=${TREE:-}; ADVICE=${ADVICE:-1}
ONTOLOGY=${ONTOLOGY:-data/tau2/domains/banking_knowledge/ontology}
PLAN_CACHE=${PLAN_CACHE:-experiment-notes/plan-cache/corrected}
OUT=experiment-notes/procedure-engine/tree/$MODE$TAG
[ -f "$PLAN_CACHE/plans.json" ] || { echo "no plan cache at $PLAN_CACHE"; exit 1; }
[ -z "$TREE" ] || [ -f "$TREE" ] || { echo "no tree at $TREE"; exit 1; }
spec() { uv run python -m experiments.tau_knowledge.models "$1" "$2"; }
AGENT_SPEC=$(spec haiku55 low) || exit 1
AGENT_LLM=$(sed -n 1p <<<"$AGENT_SPEC"); AGENT_ARGS=$(sed -n 2p <<<"$AGENT_SPEC")
TASKS=${TASKS:-$(uv run python -c "import json; print(' '.join(json.load(open('src/experiments/tau_knowledge/split.json'))['$MODE']))")} || exit 1
KW="{\"ontology_dir\": \"$ONTOLOGY\"}"
mkdir -p data/simulations "$OUT"
echo "agent and customer $AGENT_LLM $AGENT_ARGS; $MODE: $(wc -w <<<"$TASKS" | tr -d ' ') tasks x $ROUNDS rounds, $CONC at a time, advice $ADVICE"
for round in $(seq 1 "$ROUNDS"); do
  name="bk_engine_${MODE}_BRT${TAG}_r${round}_haiku55-low_haiku55-low"
  echo "[$(date +%H:%M:%S)] round $round start $name tree=${TREE:-(empty)}"
  TAU2_PLAN_CACHE="$PLAN_CACHE" TAU2_TRAJECTORY_TREE="$TREE" TAU2_TREE_ADVICE="$ADVICE" PYTHONPATH=src uv run python -m experiments.tau_knowledge.tree_run run \
    --domain banking_knowledge --log-level WARNING --save-to "$name" --auto-resume \
    --agent tree_agent --agent-llm "$AGENT_LLM" --agent-llm-args "$AGENT_ARGS" \
    --user-llm "$AGENT_LLM" --user-llm-args "$AGENT_ARGS" --seed $((300 + round)) \
    --retrieval-config openai_embeddings --retrieval-config-kwargs "$KW" \
    --max-concurrency "$CONC" --task-ids $TASKS --num-trials 1 > "data/simulations/$name.log" 2>&1
  rc=$?
  echo "[$(date +%H:%M:%S)] round $round done exit=$rc"
  [ $rc -eq 0 ] || exit 1
  NEXT="$OUT/tree_r$round.json"
  PYTHONPATH=src uv run python -m experiments.tau_knowledge.trajectory_tree add ${TREE:+--tree "$TREE"} --label "t$round:" \
    "data/simulations/$name/results.json" "$NEXT" 2>/dev/null | tail -1 || exit 1
  TREE="$NEXT"
done
