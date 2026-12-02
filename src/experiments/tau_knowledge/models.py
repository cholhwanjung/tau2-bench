"""Model presets for the tau_knowledge experiments: (preset, effort) -> litellm
model id and arguments.

Vendors spell "how much to reason" differently, and the wrong spelling is either
rejected or silently ignored. Checked against the pinned litellm (1.81.11) with a
mocked transport, see tests/test_models.py:
  - Claude 5.5 models reject a temperature other than 1 and a thinking budget,
    which is what litellm turns ``reasoning_effort`` into for them. They take
    ``thinking`` and ``output_config.effort``, and thinking counts toward
    ``max_tokens`` (litellm would otherwise send the model maximum, 128000).
  - For GPT-5 models litellm drops ``temperature``, so "none" sends no sampling
    or reasoning argument (the models' default is no reasoning) and
    ``reasoning_effort`` goes through unchanged.
  - Claude caches a prompt prefix only where the request marks it. The Claude
    presets ask litellm to mark the system prompt (the tools come before it, so
    they are covered) and the last message, which moves forward every turn.
    OpenAI caches without being asked.
A run or a builder changes vendor by changing the preset name. To add a model,
add a line to PRESETS. Efforts above "high" are left out because the pinned
litellm rejects them for Claude.

usage:
  uv run python -m experiments.tau_knowledge.models haiku55 low
  (prints the model id on line 1 and the arguments as JSON on line 2)
"""

from __future__ import annotations

import json
import sys


CACHE_POINTS = [{"location": "message", "role": "system"}, {"location": "message", "index": -1}]


def _claude(effort: str) -> dict:
    if effort == "none":
        reasoning = {"thinking": {"type": "disabled"}, "max_tokens": 8192}
    else:
        reasoning = {
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
            "max_tokens": 16000,
        }
    return {**reasoning, "cache_control_injection_points": CACHE_POINTS}


def _gpt5(effort: str) -> dict:
    return {} if effort == "none" else {"reasoning_effort": effort}


# name -> (litellm model id, argument builder, supported efforts from the lowest)
PRESETS = {
    "haiku55": ("anthropic/claude-haiku-5-5", _claude, ("none", "low", "medium", "high")),
    "sonnet55": ("anthropic/claude-sonnet-5-5", _claude, ("low", "medium", "high")),
    "mini": ("gpt-5.4-mini", _gpt5, ("none", "low", "medium", "high")),
    "gpt54": ("gpt-5.4", _gpt5, ("none", "low", "medium", "high")),
    "gpt52": ("gpt-5.2", _gpt5, ("none", "low", "medium", "high")),
}


def resolve(name: str, effort: str | None = None) -> tuple[str, dict]:
    """Model id and llm args for a preset name or its model id.

    effort=None means the lowest effort the preset supports.
    """
    preset = PRESETS.get(name) or next(
        (p for p in PRESETS.values() if p[0] == name), None
    )
    if preset is None:
        raise ValueError(
            f"unknown model preset {name!r}; known: {', '.join(PRESETS)} "
            "(add one to PRESETS in models.py)"
        )
    model, build, efforts = preset
    effort = effort or efforts[0]
    if effort not in efforts:
        raise ValueError(
            f"{name} does not support effort {effort!r}; supported: {', '.join(efforts)}"
        )
    return model, build(effort)


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    try:
        model, args = resolve(*sys.argv[1:])
    except ValueError as e:
        sys.exit(str(e))
    print(model)
    print(json.dumps(args))


if __name__ == "__main__":
    main()
