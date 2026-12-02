"""Agent factories of the plan-cache arms, in the form tau2's registry imports them.

This module imports nothing at the top, on purpose. tau2.registry is imported by modules that plan_agents.py
needs, so a registry that imported plan_agents directly would fail to initialise whenever one of those modules
is the first import of the process (the analysis scripts, the builders, the tests). The agents are imported
when the first one is built.
"""


def create_plan_cache_agent(tools, domain_policy, **kwargs):
    from experiments.tau_knowledge.plan_agents import create_plan_cache_agent as create

    return create(tools, domain_policy, **kwargs)


def create_raw_replay_agent(tools, domain_policy, **kwargs):
    from experiments.tau_knowledge.plan_agents import create_raw_replay_agent as create

    return create(tools, domain_policy, **kwargs)
