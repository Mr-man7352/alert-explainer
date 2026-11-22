"""Day 9: Flesch Reading Ease."""

from alert_explainer.explain.readability import flesch_reading_ease, sentence_count, syllables


def test_syllables() -> None:
    assert [syllables(w) for w in ["cat", "table", "password", "monitoring", "HOST_03", "100%"]] == [
        1, 2, 2, 4, 1, 1,
    ]  # fmt: skip


def test_flesch() -> None:
    assert flesch_reading_ease("") is None
    assert flesch_reading_ease("The cat sat on the mat.") == 116.1  # 6 words, 6 syllables
    easy = flesch_reading_ease("Someone tried to guess a password. We blocked them.")
    hard = flesch_reading_ease(
        "Adversaries may perform endpoint denial of service attacks to degrade or block the "
        "availability of services to users through exhaustion of system resources."
    )
    assert easy is not None and hard is not None and easy > 60 > hard


def test_decimals_do_not_split_sentences() -> None:
    assert sentence_count("Confidence was 0.95 today. Then it fell.") == 2
