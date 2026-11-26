"""Saved annotation filters, visual-age rules, and agreement statistics."""

import pytest
from fastapi.testclient import TestClient

from app.core.annotation import cohen_kappa, mcnemar_p, oldest, visual_age
from app.main import create_app


def test_visual_age_rule_and_statistics(settings):
    rule = settings.annotation.visual_age
    assert visual_age({"violence": "mild", "gore": "present"}, rule) == "dewasa"
    mild = {"violence": "mild", "weapons": "realistic", "horror": "mild"}
    assert visual_age(mild, rule) == "anak"
    assert visual_age({"violence": "moderate", "blood": "realistic"}, rule) == "remaja"
    assert visual_age({"gambling": "theme"}, rule) == "remaja"
    assert visual_age({"gambling": "simulated"}, rule) == "remaja"
    assert visual_age({"violence": "gross"}, rule) == "dewasa"
    assert visual_age({"sexual": "explicit"}, rule) == "dewasa"
    assert visual_age({"discrimination": "present"}, rule) == "dewasa"
    assert visual_age({"blood": "realistic"}, rule) == "remaja"
    assert visual_age({"horror": "strong"}, rule) == "remaja"
    assert visual_age({"blood": "realistic", "horror": "strong"}, rule) == "dewasa"
    assert visual_age({"blood": "unrealistic", "horror": "strong"}, rule) == "remaja"
    for remaja in ("sexual: suggestive", "tobacco: present", "drugs: present", "gambling: theme"):
        aspect, level = remaja.split(": ")
        assert visual_age({aspect: level}, rule) == "remaja"
    assert visual_age({"not_gameplay": "menu", "blood": "realistic", "horror": "strong"}, rule) == (
        "dewasa"
    )
    assert visual_age({"not_gameplay": "logo"}, rule) is None
    assert visual_age({"not_gameplay": "logo", "alcohol": "present"}, rule) == "remaja"
    assert visual_age({"human_realism": "realistic"}, rule) == "anak"
    assert oldest(["anak", None, "remaja"]) == "remaja" and oldest([None]) is None

    assert cohen_kappa([("a", "a"), ("a", "b"), ("b", "b"), ("b", "b")]) == pytest.approx(0.5)
    assert cohen_kappa([("a", "a"), ("a", "a")]) is None
    assert mcnemar_p(6, 0) == pytest.approx(0.03125)
    assert mcnemar_p(3, 3) == 1.0 and mcnemar_p(0, 0) is None


def test_official_labels_and_agreement_are_available_immediately(seeded_settings):
    with TestClient(create_app(seeded_settings)) as client:
        html = client.get("/annotations?lang=en").text
        assert 'name="official"' in html and 'name="agreement"' in html
        assert 'title="Call matches official">=' in html
        assert 'title="Call differs from official">≠' in html
        assert "Show results" not in html and "/annotate?" not in html

        matches = client.get("/annotations/list?agreement=agree&official=anak")
        assert matches.headers["HX-Push-Url"] == "/annotations?official=anak&agreement=agree"
        assert "Kart Party" in matches.text and "Blade Saga" not in matches.text
        disagreements = client.get("/annotations/list?agreement=disagree&official=remaja")
        assert "Blade Saga" in disagreements.text and "Kart Party" not in disagreements.text
        for removed in ('name="round"', 'name="uncertain"', 'name="recognized"', 'name="notes"'):
            assert removed not in html
        stale = client.get("/annotations/list?round=2&uncertain=1&agreement=agree")
        assert stale.headers["HX-Push-Url"] == "/annotations?agreement=agree"
        assert "Kart Party" in stale.text
