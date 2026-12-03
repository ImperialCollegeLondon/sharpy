import os
import tempfile
import unittest
import numpy as np

import sharpy.utils.cout_utils as cout
from sharpy.solvers.statictrim import StaticTrim


class _FakeTrimSolver:
    def __init__(self, residual_fn):
        self.residual_fn = residual_fn
        self.alpha = 0.0
        self.gamma = 0.0
        self.thrust = 0.0

    def change_trim(self, alpha, thrust, thrust_nodes, deflection, tail_cs_index):
        self.alpha = alpha
        self.gamma = alpha + deflection
        self.thrust = thrust

    def run(self):
        pass

    def extract_resultants(self):
        fz, my, fx = self.residual_fn(self.alpha, self.gamma, self.thrust)
        return np.array([fx, 0.0, fz]), np.array([0.0, my, 0.0])


class TestStaticTrimRelaxation(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        cout.start_writer()

    def tearDown(self):
        cout.finish_writer()
        self._tmpdir.cleanup()

    def _make_trim(self, residual_fn, relaxation_factor, max_iter=50, tol=1e-4):
        trim = StaticTrim()
        trim.settings = {
            'max_iter': max_iter,
            'fz_tolerance': tol,
            'fx_tolerance': tol,
            'm_tolerance': tol,
            'tail_cs_index': 0,
            'thrust_nodes': [0],
            'initial_alpha': 0.0,
            'initial_deflection': 0.0,
            'initial_thrust': 0.0,
            'initial_angle_eps': 1e-4,
            'initial_thrust_eps': 1e-4,
            'relaxation_factor': relaxation_factor,
            'save_info': False,
        }
        trim.solver = _FakeTrimSolver(residual_fn)
        trim.table = cout.TablePrinter(
            10,
            8,
            ['g', 'f', 'f', 'f', 'f', 'f', 'f', 'f', 'f', 'f'],
            filename=os.path.join(self._tmpdir.name, 'trim_iterations.txt'),
        )
        trim.table.print_header(
            ['iter', 'alpha[deg]', 'elev[deg]', 'thrust', 'Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz']
        )
        return trim

    def test_relaxation_factor_blends_with_previous_iteration(self):
        def linear_residual(alpha, gamma, thrust):
            return 10.0 * (alpha - 1.0), 10.0 * (gamma - 2.0), 10.0 * (thrust - 3.0)

        trim = self._make_trim(linear_residual, relaxation_factor=0.5, max_iter=30)
        trim.trim_algorithm()

        # Unrelaxed Newton step from [0, 0, 0] is [1, 2, 3].
        # With relaxation_factor=0.5, iteration 1 must be 0.5*[1,2,3] + 0.5*[0,0,0].
        np.testing.assert_allclose(trim.input_history[1], [0.5, 1.0, 1.5], atol=1e-6)
        np.testing.assert_allclose(trim.trimmed_values, [1.0, 2.0, 3.0], atol=1e-4)

    def test_zero_relaxation_takes_full_step(self):
        def linear_residual(alpha, gamma, thrust):
            return 10.0 * (alpha - 1.0), 10.0 * (gamma - 2.0), 10.0 * (thrust - 3.0)

        trim = self._make_trim(linear_residual, relaxation_factor=0.0, max_iter=10)
        trim.trim_algorithm()

        np.testing.assert_allclose(trim.input_history[1], [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(trim.trimmed_values, [1.0, 2.0, 3.0], atol=1e-4)

    def test_relaxation_stabilises_overshooting_nonlinear_trim(self):
        # For tanh(x - 2) starting at 0, the unrelaxed step jumps to ~13.6, where
        # tanh saturates and the trim loop fails to converge; relaxation damps it into
        # the basin of attraction.
        def tanh_residual(alpha, gamma, thrust):
            return np.tanh(alpha - 2.0), np.tanh(gamma - 2.0), np.tanh(thrust - 2.0)

        trim = self._make_trim(tanh_residual, relaxation_factor=0.8, max_iter=60, tol=1e-4)
        trim.trim_algorithm()

        np.testing.assert_allclose(trim.trimmed_values, [2.0, 2.0, 2.0], atol=1e-3)


if __name__ == '__main__':
    unittest.main()
