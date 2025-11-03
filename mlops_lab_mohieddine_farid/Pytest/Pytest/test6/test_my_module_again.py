from my_module import square
import pytest


@pytest.mark.parametrize("inputs", [4, 5, 6])
def test_square_return_int(inputs):
    subject = square(inputs)
    assert isinstance(subject, int)
