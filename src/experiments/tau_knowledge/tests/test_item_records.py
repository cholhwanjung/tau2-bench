"""Tests for item_records: the aspects of product documents and the attributes of products."""
from experiments.tau_knowledge.item_records import class_problems, groups, product_problems

ONTO = {"products": {"cards_gold/Gold": {"name": "Gold", "family": "cards_gold"}, "cards_gold/Gold Plus": {"name": "Gold Plus", "family": "cards_gold"}, "savings_sun/Sun": {"name": "Sun", "family": "savings_sun"}},
        "families": {"cards_gold": {"category": "cards", "documents": ["gold_002", "gold_001"]}, "savings_sun": {"category": "savings", "documents": ["sun_001"]},
                     "disputes": {"category": "procedures", "documents": ["dispute_001"]}}}
named = lambda key, names: [{"name": name, key: "x"} for name in names]
GOOD = {"aspects": named("covers", ("overview", "fees", "rewards_earning", "eligibility", "limits", "other")), "attributes": named("meaning", ("annual_fee", "apr", "rewards_rate", "who_for", "minimum"))}


def test_product_families_are_grouped_by_class():
    assert groups(ONTO) == {"cards": {"cards_gold": {"names": ["Gold", "Gold Plus"], "documents": ["gold_001", "gold_002"]}}, "savings": {"savings_sun": {"names": ["Sun"], "documents": ["sun_001"]}}}


def test_the_lists_of_a_class_start_with_the_overview_and_use_plain_names():
    assert class_problems(GOOD) == []
    bad = {"aspects": named("covers", ("fees", "Rewards Earning", "eligibility", "limits", "fees", "other")), "attributes": GOOD["attributes"][:2]}
    assert class_problems(bad) == ["aspects: 'Rewards Earning' is not one to four lowercase words joined by _", "aspects: two share a name",
                                   'the first aspect must be "overview" and the last "other"', '"attributes" must be 5 to 12 objects with "name" and "meaning"']


def test_every_document_of_a_product_gets_an_aspect_of_its_class():
    assert product_problems({"documents": {"D1": "overview", "D2": "fees"}, "attributes": {"annual_fee": "none"}}, ["D1", "D2"], ["overview", "fees"], ["annual_fee"]) == []
    assert product_problems({"documents": {"D1": "pricing"}, "attributes": {}}, ["D1", "D2"], ["overview", "fees"], ["annual_fee"]) == [
        "D2 has no aspect", "D1: 'pricing' is not an aspect of <aspects>", "the attribute annual_fee is missing or not a string"]
