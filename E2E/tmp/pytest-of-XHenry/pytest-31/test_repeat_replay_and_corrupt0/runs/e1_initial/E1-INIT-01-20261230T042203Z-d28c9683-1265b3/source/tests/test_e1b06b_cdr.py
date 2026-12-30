from e2e.e1b06b.tests import basic
from e2e.e1b06b.cdr import ideal
import numpy as np
def test_closed_loop():
    assert all(r['passed'] for r in basic())
def test_ties():
    assert np.all(ideal(np.tile([-1.,1.],100))[::8]==0)

