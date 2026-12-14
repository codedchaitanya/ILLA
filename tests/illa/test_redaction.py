from illa.redaction.victim import PLACEHOLDER, is_sensitive, redact


def test_non_sensitive_text_untouched():
    text = "The appellant was convicted under Section 420 IPC for cheating Ramesh Kumar."
    r = redact(text)
    assert not r.applies and r.text == text


def test_redacts_named_victim_everywhere():
    text = (
        "The accused is charged under Section 376 IPC. The prosecutrix, namely Sunita Devi, deposed as PW-2. "
        "Sunita stated that the accused threatened her. Devi's mother supported her."
    )
    assert is_sensitive(text)
    r = redact(text)
    assert r.applies and "Sunita Devi" in r.names
    assert "Sunita" not in r.text and "Devi" not in r.text
    assert PLACEHOLDER in r.text


def test_pocso_with_bracketed_name_and_extra_names():
    text = "Case under the POCSO Act. The victim (Kumari Asha) was 14. Her friend Meena was a witness."
    r = redact(text, extra_names=["Meena"])
    assert "Asha" not in r.text and "Meena" not in r.text
