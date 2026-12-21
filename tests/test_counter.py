import pytest

from src.counter import BidirectionalCounter


@pytest.fixture
def counter():
    return BidirectionalCounter(
        line_start=(0, 100),
        line_end=(640, 100),
        margin=15
    )


def test_in_crossing(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 95), 2)
    counter.update(1, (200, 105), 3)

    event = counter.update(1, (200, 130), 4)

    assert event == "IN"
    assert counter.in_count == 1
    assert counter.out_count == 0


def test_out_crossing(counter):

    counter.update(1, (200, 150), 1)
    counter.update(1, (200, 105), 2)
    counter.update(1, (200, 95), 3)

    event = counter.update(1, (200, 50), 4)

    assert event == "OUT"
    assert counter.out_count == 1
    assert counter.in_count == 0


def test_turnback(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 105), 2)
    counter.update(1, (200, 50), 3)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_duplicate_prevention(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 130), 2)
    counter.update(1, (200, 140), 3)
    counter.update(1, (200, 150), 4)

    assert counter.in_count == 1


def test_same_person_returns(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 150), 2)
    counter.update(1, (200, 50), 3)

    assert counter.in_count == 1
    assert counter.out_count == 1


def test_multiple_people(counter):

    counter.update(1, (200, 50), 1)
    counter.update(2, (300, 150), 1)

    counter.update(1, (200, 150), 2)
    counter.update(2, (300, 50), 2)

    assert counter.in_count == 1
    assert counter.out_count == 1


def test_fast_crossing(counter):

    counter.update(1, (200, 20), 1)
    counter.update(1, (200, 180), 2)

    assert counter.in_count == 1


def test_outside_line_segment(counter):

    counter.update(1, (700, 50), 1)
    counter.update(1, (700, 150), 2)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_neutral_zone_start(counter):

    counter.update(1, (200, 100), 1)
    counter.update(1, (200, 150), 2)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_reverse_entry_direction():

    counter = BidirectionalCounter(
        line_start=(0, 100),
        line_end=(640, 100),
        entry_direction="positive_to_negative"
    )

    counter.update(1, (200, 150), 1)
    counter.update(1, (200, 50), 2)

    assert counter.in_count == 1
    assert counter.out_count == 0


def test_temporary_disappearance(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 150), 10)

    assert counter.in_count == 1


def test_expired_track(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 150), 200)

    assert counter.in_count == 0


def test_cleanup(counter):

    counter.update(1, (200, 50), 1)
    counter.cleanup(200)

    assert 1 not in counter.tracks


def test_reset(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 150), 2)

    counter.reset()

    assert counter.in_count == 0
    assert counter.out_count == 0
    assert len(counter.tracks) == 0

def test_boundary_jitter(counter):

    positions = [
        (200, 50),
        (200, 95),
        (200, 105),
        (200, 98),
        (200, 102),
        (200, 97),
        (200, 50)
    ]

    for frame, position in enumerate(positions, 1):
        counter.update(1, position, frame)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_stationary_person(counter):

    for frame in range(1, 100):
        counter.update(1, (200, 50), frame)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_vertical_line():

    counter = BidirectionalCounter(
        line_start=(300, 0),
        line_end=(300, 480)
    )

    counter.update(1, (350, 200), 1)
    counter.update(1, (250, 200), 2)

    assert counter.in_count == 1


def test_diagonal_line():

    counter = BidirectionalCounter(
        line_start=(0, 0),
        line_end=(400, 400)
    )

    counter.update(1, (200, 100), 1)
    counter.update(1, (200, 300), 2)

    assert counter.in_count == 1


def test_repeated_crossings(counter):

    positions = [
        (200, 50),
        (200, 150),
        (200, 50),
        (200, 150),
        (200, 50)
    ]

    for frame, position in enumerate(positions, 1):
        counter.update(1, position, frame)

    assert counter.in_count == 2
    assert counter.out_count == 2


def test_crossing_after_turnback(counter):

    positions = [
        (200, 50),
        (200, 105),
        (200, 50),
        (200, 150)
    ]

    for frame, position in enumerate(positions, 1):
        counter.update(1, position, frame)

    assert counter.in_count == 1
    assert counter.out_count == 0


def test_invalid_line():

    with pytest.raises(ValueError):

        BidirectionalCounter(
            line_start=(100, 100),
            line_end=(100, 100)
        )


def test_invalid_margin():

    with pytest.raises(ValueError):

        BidirectionalCounter(
            line_start=(0, 100),
            line_end=(640, 100),
            margin=-10
        )


def test_turnback_then_walk_around_endpoint(counter):

    positions = [
        (600, 50),
        (600, 105),
        (600, 95),
        (700, 95),
        (700, 150)
    ]

    for frame, position in enumerate(positions, 1):
        counter.update(1, position, frame)

    assert counter.in_count == 0
    assert counter.out_count == 0


def test_exact_line_position(counter):

    counter.update(1, (200, 50), 1)
    counter.update(1, (200, 100), 2)
    counter.update(1, (200, 150), 3)

    assert counter.in_count == 1