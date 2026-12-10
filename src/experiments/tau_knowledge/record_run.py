"""tau2's command line with the record agent registered (PLAN 24.15, the wider graph).

usage: PYTHONPATH=src uv run python -m experiments.tau_knowledge.record_run run [tau2 run arguments]

record_agents.record_agent (arm BR) is registered here, in this process, so that tau2's registry needs no change
while this thread is kept apart from the shared files. tau2 runs simulations in threads of this one process.
"""
import sys


def main() -> None:
    from experiments.tau_knowledge.record_agents import create_record_agent
    from tau2.cli import main as tau2_main
    from tau2.registry import registry

    registry.register_agent_factory(create_record_agent, "record_agent")
    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
