import pytest

from src.evaluator import CountingEvaluator


def test_perfect_accuracy():

    result = CountingEvaluator.evaluate(
        10, 5, 10, 5
    )

    assert result.overall_accuracy == 100.0


def test_undercounting():

    result = CountingEvaluator.evaluate(
        10, 10, 8, 9
    )

    assert result.in_accuracy == 80.0
    assert result.out_accuracy == 90.0
    assert result.overall_accuracy == 85.0


def test_overcounting():

    result = CountingEvaluator.evaluate(
        10, 10, 12, 11
    )

    assert result.overall_accuracy == 85.0


def test_directional_errors():

    result = CountingEvaluator.evaluate(
        10, 5, 8, 7
    )

    assert result.total_absolute_error == 4
    assert result.overall_accuracy == 73.33


def test_zero_expected_and_actual():

    result = CountingEvaluator.evaluate(
        0, 0, 0, 0
    )

    assert result.overall_accuracy == 100.0


def test_zero_expected_with_false_counts():

    result = CountingEvaluator.evaluate(
        0, 0, 2, 1
    )

    assert result.overall_accuracy is None
    assert result.total_absolute_error == 3


def test_negative_values():

    with pytest.raises(ValueError):

        CountingEvaluator.evaluate(
            -1, 5, 4, 5
        )


def test_large_counting_error():

    result = CountingEvaluator.evaluate(
        1, 1, 10, 10
    )

    assert result.overall_accuracy == 0.0