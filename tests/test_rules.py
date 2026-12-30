from src.rules import apply_rules, rule_label, rule_scores

INVOICE = "Invoice number 12\nBill to Acme\nSubtotal 10\nTotal due 12"


def test_keywords_match_whole_words_only():
    assert rule_scores("They were invited to resumed talks")["invoice"] == 0
    assert rule_scores("They were invited to resumed talks")["resume"] == 0


def test_clear_invoice():
    assert rule_label(INVOICE) == "invoice"


def test_no_rule_for_plain_text():
    assert rule_label("The weather was pleasant today") is None


def test_threshold_zero_turns_rules_off():
    assert apply_rules(INVOICE, "form", 0.30, threshold=0.0) == ("form", False)


def test_rules_only_override_unsure_predictions():
    assert apply_rules(INVOICE, "form", 0.30, threshold=0.5) == ("invoice", True)
    assert apply_rules(INVOICE, "form", 0.95, threshold=0.5) == ("form", False)
