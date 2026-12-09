"""Tests for item_delivery: product names found by code and the product selector."""
import json

from experiments.tau_knowledge.item_delivery import Catalog, Finder, replay, take

BLUE, LIGHT, GREEN, SAVER, NAVY = ("doc_checking_accounts_blue_account", "doc_checking_accounts_light_blue_account", "doc_checking_accounts_green_account_(checking)",
                                    "doc_savings_accounts_green_account_(savings)", "doc_business_checking_accounts_navy_blue")
PRODUCTS = {
    BLUE: {"class": "checking_accounts", "names": ["Blue Account"], "attributes": {"monthly_fee": "$5", "age_requirement": "unknown"}},
    LIGHT: {"class": "checking_accounts", "names": ["Light Blue Account"], "attributes": {"monthly_fee": "$0"}},
    GREEN: {"class": "checking_accounts", "names": ["Green Account (checking)"], "attributes": {}},
    SAVER: {"class": "savings_accounts", "names": ["Green Account (savings)"], "attributes": {}},
    NAVY: {"class": "business_checking_accounts", "names": ["Navy Blue Account"], "attributes": {}},
}
CLASSES = {name: {"aspects": [{"name": "overview", "covers": "what it is"}, {"name": "fees", "covers": "what it costs"}], "attributes": []}
           for name in ("checking_accounts", "savings_accounts", "business_checking_accounts")}


def test_a_name_inside_a_longer_name_is_not_found():
    find = Finder(PRODUCTS)
    assert find("the fee on my Light Blue Account") == {LIGHT}
    assert find('{"level": "Blue Account"}, {"level": "light_blue_account"}') == {BLUE, LIGHT}
    assert find("my Green Account") == {GREEN, SAVER}  # said without the class: both products of that name
    assert find('"level": "Navy Blue", "class": "business_checking"') == {NAVY}
    assert find("I feel blue about my account") == set()


def test_the_catalog_numbers_the_products_by_class_and_leaves_unknown_values_out():
    catalog = Catalog(CLASSES, PRODUCTS)
    assert catalog.family == {"P01": NAVY, "P02": BLUE, "P03": GREEN, "P04": LIGHT, "P05": SAVER}
    assert "P02 | Blue Account | monthly_fee: $5\n" in catalog.system and "age_requirement" not in catalog.system
    assert '<class name="savings_accounts">\naspects: overview (what it is); fees (what it costs)\nP05 | Green Account (savings) | \n</class>' in catalog.system


def test_a_selection_needs_a_known_id_a_kind_and_a_quote_from_the_conversation():
    catalog, state = Catalog(CLASSES, PRODUCTS), {}
    answer = {"select": [{"ids": ["P04", "P99"], "kind": "own", "aspects": ["fees", "rewards", "fees"], "quote": "Monthly fee  on that one"},
                         {"ids": ["P02"], "kind": "own", "aspects": [], "quote": "words nobody said"}, {"ids": ["P03"], "kind": "theirs", "quote": "monthly fee"}]}
    assert take(answer, catalog, state, " yes, the monthly fee on that one.", 2) == ({LIGHT: ["fees"]}, ["unknown id", "quote not found", "malformed item"])
    assert state == {LIGHT: {"kind": "own", "aspects": ["fees"], "turn": 2}}
    again = {"select": [{"ids": ["P04", "P02"], "kind": "option", "aspects": ["fees", "overview"], "quote": "monthly fee"}]}
    assert take(again, catalog, state, " yes, the monthly fee on that one.", 3) == ({LIGHT: ["overview"], BLUE: ["fees", "overview"]}, [])
    assert state[LIGHT] == {"kind": "own", "aspects": ["fees", "overview"], "turn": 2} and state[BLUE]["kind"] == "option"


def test_replay_shows_what_was_found_and_selected_and_keeps_the_additions():
    sim = {"task_id": "task_x", "trial": 1, "messages": [
        {"role": "user", "content": "Hi, there is a fee I do not understand."},
        {"role": "assistant", "content": "Let me look at your accounts.", "tool_calls": [{"id": "c1", "name": "get_all_user_accounts_by_user_id_3847", "arguments": {}}]},
        {"role": "tool", "id": "c1", "requestor": "assistant", "content": '[{"level": "Light Blue Account", "class": "checking"}]'},
        {"role": "assistant", "content": "I see a Blue Account promotion you may like."},
        {"role": "user", "content": "Yes, the monthly fee on that one."}]}
    prompts, answers = [], iter([{"select": []}, {"select": [{"ids": ["P04"], "kind": "own", "aspects": ["fees"], "quote": "light blue account"}]}])

    def ask(system, user):
        prompts.append(user)
        return {"content": json.dumps(next(answers)), "cost": 0.001, "billed": 0.001}

    out = replay(sim, Catalog(CLASSES, PRODUCTS), Finder(PRODUCTS), ask)
    assert "<found>\nnone\n</found>" in prompts[0] and "<selected>\nnone\n</selected>" in prompts[0]
    assert "<found>\nP04 Light Blue Account\n</found>" in prompts[1]  # the agent's own words do not count as found
    assert [turn["added"] for turn in out["turns"]] == [{}, {LIGHT: ["fees"]}] and out["turns"][1]["kinds"] == {LIGHT: "own"}
    assert (out["task"], out["trial"], sum(turn["billed"] for turn in out["turns"])) == ("task_x", 1, 0.002)
