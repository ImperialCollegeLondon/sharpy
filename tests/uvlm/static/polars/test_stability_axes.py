import unittest
import numpy as np

from sharpy.aero.utils.utils import local_stability_axes


class TestStabilityAxes(unittest.TestCase):

    def test_axes_are_orthonormal(self):
        chord = np.array([np.cos(0.1), 0., -np.sin(0.1)])
        for sideslip in np.deg2rad([0., 10., 40.]):
            with self.subTest(sideslip=sideslip):
                flow = np.array([np.cos(sideslip), np.sin(sideslip), 0.])
                c_bs = local_stability_axes(flow, chord)
                np.testing.assert_allclose(c_bs.T.dot(c_bs), np.eye(3), atol=1e-12)
                self.assertAlmostEqual(np.linalg.det(c_bs), 1.)
                self.assertGreater(c_bs[2, 2], 0.)
                np.testing.assert_allclose(c_bs[:, 0], flow, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
