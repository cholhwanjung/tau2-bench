"""tau2's command line with the tree agent registered (PLAN 24.15, the trajectory tree).

usage: PYTHONPATH=src uv run python -m experiments.tau_knowledge.tree_run run [tau2 run arguments]

tree_agents.tree_agent (arm BRT) is registered here, in this process, so that tau2's registry needs no change.
"""
import sys


def main() -> None:
    from experiments.tau_knowledge.tree_agents import create_tree_agent
    from tau2.cli import main as tau2_main
    from tau2.registry import registry

    registry.register_agent_factory(create_tree_agent, "tree_agent")
    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
