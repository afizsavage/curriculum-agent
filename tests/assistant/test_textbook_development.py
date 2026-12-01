import json

from app.assistant.textbook_development import find_candidates


def test_disabled_and_production_never_open_source(tmp_path):
    missing = tmp_path / "missing.jsonl"
    assert find_candidates(missing, "place value") == []
    assert find_candidates(missing, "place value", enabled=True, environment="production") == []


def test_candidates_are_ranked_and_unsafe_pages_are_excluded(tmp_path):
    pages = tmp_path / "pages.jsonl"
    records = [
        {"pdf_page_index": 6, "printed_page_number": 1, "text": "Place value counting", "flags": []},
        {"pdf_page_index": 7, "printed_page_number": None, "text": "Place counting", "flags": ["printed_page_unreadable"]},
        {"pdf_page_index": 8, "text": "Place value", "flags": ["high_symbol_noise"]},
        {"pdf_page_index": 9, "text": "Place value", "flags": ["low_confidence"]},
        {"pdf_page_index": 200, "text": "Place value", "flags": []},
    ]
    pages.write_text("\n".join(json.dumps(p) for p in records), encoding="utf-8")
    found = find_candidates(pages, "place value", enabled=True, environment="development")
    assert [p.pdf_page_index for p in found] == [6]
    assert found[0].printed_page_number == 1
    assert find_candidates(pages, "counting", enabled=True, environment="test")[1].printed_page_number is None
    assert not hasattr(found[0], "text")
    assert find_candidates(pages, "the and", enabled=True, environment="test") == []
