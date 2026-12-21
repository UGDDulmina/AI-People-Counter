from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class EvaluationResult:

    expected_in: int
    expected_out: int
    actual_in: int
    actual_out: int
    in_error: int
    out_error: int
    total_absolute_error: int
    in_accuracy: float | None
    out_accuracy: float | None
    overall_accuracy: float | None

    def to_dict(self):

        return asdict(self)


class CountingEvaluator:

    @staticmethod
    def calculate_accuracy(expected, actual):

        if expected == 0:

            return 100.0 if actual == 0 else None

        error = abs(expected - actual)

        accuracy = max(
            0.0,
            100 * (1 - error / expected)
        )

        return round(accuracy, 2)

    @classmethod
    def evaluate(
        cls,
        expected_in,
        expected_out,
        actual_in,
        actual_out
    ):

        values = (
            expected_in,
            expected_out,
            actual_in,
            actual_out
        )

        if any(value < 0 for value in values):

            raise ValueError(
                "Counting values cannot be negative"
            )

        in_error = abs(
            expected_in - actual_in
        )

        out_error = abs(
            expected_out - actual_out
        )

        total_error = in_error + out_error

        expected_total = expected_in + expected_out

        if expected_total == 0:

            overall_accuracy = (
                100.0 if total_error == 0 else None
            )

        else:

            overall_accuracy = round(
                max(
                    0.0,
                    100 * (
                        1 - total_error / expected_total
                    )
                ),
                2
            )

        return EvaluationResult(
            expected_in=expected_in,
            expected_out=expected_out,
            actual_in=actual_in,
            actual_out=actual_out,
            in_error=in_error,
            out_error=out_error,
            total_absolute_error=total_error,
            in_accuracy=cls.calculate_accuracy(
                expected_in,
                actual_in
            ),
            out_accuracy=cls.calculate_accuracy(
                expected_out,
                actual_out
            ),
            overall_accuracy=overall_accuracy
        )