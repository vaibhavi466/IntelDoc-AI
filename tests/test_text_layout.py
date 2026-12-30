from src.text_layout import key_sentences, paragraphs, sentences, text_metrics


def test_lines_and_split_words_are_joined():
    assert paragraphs("Marine heat-\nwaves are\nincreasing.\n\nNext one.") == ["Marine heatwaves are increasing.", "Next one."]


def test_paragraph_split_across_columns_is_joined():
    assert paragraphs("as per the study\n\nled by a scientist.") == ["as per the study led by a scientist."]


def test_prices_emails_and_titles_are_not_sentence_ends():
    text = "Dr. Rao paid $4.50 to a@example.com for the report. The library sent it on Monday."
    assert len(sentences(text)) == 2


def test_headings_and_addresses_are_not_sentences():
    assert sentences("Sector 17\nVashi\n\nTotal 45.20\n\nThis is a complete sentence.") == ["This is a complete sentence."]


def test_key_sentences_keep_the_opening_and_the_order():
    text = "The library opened today. Rain fell in the hills. The library has a new library room. The library is free to all."
    assert key_sentences(text, 2).startswith("The library opened today.")


def test_metrics_depend_on_the_document_type():
    text = "Invoice No. 12\nPaper $4.50\nTotal $4.50"
    assert text_metrics(text, "invoice") == {"Words": 7, "Lines": 3, "Avg word length": 3.9}
    assert text_metrics("This is a complete sentence. Here is another short sentence.", "letter")["Sentences"] == 2
    assert text_metrics("--", "letter") == {}
