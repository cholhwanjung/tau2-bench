"""tau2's command line with the procedure-engine agents registered (PLAN 24.15, stage 2).

usage: PYTHONPATH=src uv run python -m experiments.tau_knowledge.procedure_run run [tau2 run arguments]

The agents of procedure_agents.py are registered here, in this process, so that tau2's registry needs no change
while this thread is kept apart from the shared files: procedure_engine_agent (arm BX) and procedure_text_agent
(arm BT). tau2 runs simulations in threads of this one process, so the registration holds for all of them.
"""
import sys


def main() -> None:
    from experiments.tau_knowledge.procedure_agents import create_procedure_engine_agent, create_procedure_text_agent
    from tau2.cli import main as tau2_main
    from tau2.registry import registry

    registry.register_agent_factory(create_procedure_engine_agent, "procedure_engine_agent")
    registry.register_agent_factory(create_procedure_text_agent, "procedure_text_agent")
    sys.argv = ["tau2", *sys.argv[1:]]
    tau2_main()


if __name__ == "__main__":
    main()
