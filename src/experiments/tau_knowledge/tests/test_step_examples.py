"""Tests for step_examples: what the train tasks of a step used and needed."""
from pathlib import Path

from experiments.tau_knowledge import step_examples
from experiments.tau_knowledge.step_examples import examples

ENTRIES = {
    "file_dispute_3": {"home": {"dispute_003": None}, "always": ["credit_004", "old_009"], "when": {"atm_005": "an ATM withdrawal", "fee_006": "a fee"}},
    "get_cards_4": {"home": {"cards_007": None}, "always": [], "when": {}},
    "get_accounts_5": {"home": {}, "always": [], "when": {}},
    "open_account_1": {"home": {"open_001": None}, "always": ["rule_008"], "when": {}},
}
TOOLS_OF = {"task_1": {"file_dispute_3", "get_cards_4", "get_accounts_5"}, "task_2": {"file_dispute_3", "get_cards_4"}, "task_3": {"open_account_1"}}
NEED = {"task_1": {"dispute_003", "credit_004", "atm_005", "fee_006"}, "task_2": {"dispute_003", "credit_004", "atm_005", "cards_007"}, "task_3": set()}


def test_a_step_gets_what_its_train_tasks_used_and_needed():
    found = examples(ENTRIES, TOOLS_OF, NEED, ["task_1", "task_2"])
    assert found["file_dispute_3"] == {"always": ["credit_004", "atm_005"],  # old_009: none of them needs it; atm_005: all of them do; fee_006: one of them
                                       "lookups": ["get_cards_4"], "documents": ["atm_005", "cards_007", "credit_004", "dispute_003", "fee_006"]}
    assert found["get_cards_4"]["lookups"] == [] and "open_account_1" not in found  # a tool no given task uses has no entry


def test_the_tasks_to_use_are_the_callers_choice():
    assert examples(ENTRIES, TOOLS_OF, NEED, ["task_1"])["file_dispute_3"]["lookups"] == ["get_accounts_5", "get_cards_4"]  # task_2 left out
    assert examples(ENTRIES, TOOLS_OF, NEED, ["task_3"]) == {"open_account_1": {"always": [], "lookups": [], "documents": []}}


def test_only_the_train_split_is_opened():
    source = Path(step_examples.__file__).read_text()
    assert 'SPLIT_PATH.read_text())["train"]' in source and '"test"' not in source and "glob(" not in source
