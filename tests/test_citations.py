from src.verification.citations import verify_citations

def test_supported_citation_is_detected():
    verdict = verify_citations("Hold the button for ten seconds. [SOURCE 1]", ["To reset, hold the button for ten seconds."])[0]
    assert verdict.supported is True
    assert verdict.citation_numbers == [1]

def test_unsupported_and_missing_citations_are_reported():
    verdicts = verify_citations("The device supports satellites. [SOURCE 1] No evidence here.", ["The weather is sunny."])
    assert verdicts[0].supported is False
    assert verdicts[1].reason == "No source citation found."

def test_invalid_source_number_is_reported():
    verdict = verify_citations("Claim. [SOURCE 3]", ["Other context."])[0]
    assert verdict.supported is False
    assert "unavailable" in verdict.reason

