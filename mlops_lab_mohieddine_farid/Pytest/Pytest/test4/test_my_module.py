from my_module import square 
import pytest 

@pytest.fixture 
def input_value(): 
    return 4 

def test_square_correct(input_value): 
    subject= square(input_value) 
    assert subject == 16 