import types
import unittest
from unittest import mock
import numpy as np

import sharpy.utils.algebra as algebra
from sharpy.aero.models.aerogrid import Aerogrid, generate_strip
from sharpy.controllers.controlsurfacepidcontroller import ControlSurfacePidController


class TestControlSurfaceVelocity(unittest.TestCase):
    """
    The grid velocity due to a control surface deflection rate must be the time derivative of the grid coordinates.

    The coordinates are measured from the leading edge of the strip, because ``generate_strip`` also shifts the whole
    strip by a quarter of a panel.
    """

    M = 8
    cs_chord = 2
    deflection = 0.2

    def strip(self, deflection, deflection_dot, first_twist=True, **kwargs):
        node_info = {'M': self.M,
                     'M_distribution': 'uniform',
                     'airfoil': 0,
                     'eaxis': 0.3,
                     'chord': 1.,
                     'twist': 0.,
                     'sweep': 0.,
                     'beam_psi': np.zeros(3),
                     'psi_dot': np.zeros(3),
                     'pos_dot': np.zeros(3),
                     'beam_coord': np.zeros(3),
                     'cga': np.eye(3),
                     'control_surface': {'chord': self.cs_chord,
                                         'deflection': deflection,
                                         'deflection_dot': deflection_dot,
                                         'hinge_coords': None}}
        node_info.update(kwargs)
        return generate_strip(node_info,
                              airfoil_db={0: lambda x: 0. * x},
                              aligned_grid=False,
                              initial_strip_z_rot=0.1,
                              calculate_zeta_dot=True,
                              first_twist=first_twist)

    def test_velocity_is_rate_of_coordinates(self):
        delta = 1e-6
        deflection_dot = 0.7
        cases = {'unit chord': {},
                 'small chord': {'chord': 0.3},
                 'large chord': {'chord': 3.},
                 'twist': {'chord': 0.3, 'twist': 0.2},
                 'sweep': {'chord': 0.3, 'sweep': 0.5},
                 'all': {'chord': 0.3, 'twist': 0.2, 'sweep': 0.5, 'beam_psi': np.array([0.1, -0.2, 0.3]),
                         'cga': algebra.euler2rot(np.array([0.1, 0.2, 0.3]))}}

        for name, kwargs in cases.items():
            for first_twist in (True, False):
                with self.subTest(case=name, first_twist=first_twist):
                    zeta_p, _ = self.strip(self.deflection + delta, 0., first_twist, **kwargs)
                    zeta_m, _ = self.strip(self.deflection - delta, 0., first_twist, **kwargs)
                    _, zeta_dot = self.strip(self.deflection, deflection_dot, first_twist, **kwargs)

                    reference = ((zeta_p - zeta_p[:, [0]]) - (zeta_m - zeta_m[:, [0]])) * deflection_dot / (2. * delta)
                    np.testing.assert_allclose(zeta_dot - zeta_dot[:, [0]], reference, atol=1e-7)


class TestControlledSurfaceRate(unittest.TestCase):
    """
    The deflection rate of a controlled surface is the change since the last stored time step, divided by the time step.
    """

    n_node = 3
    dt = 0.1
    initial_deflection = 0.05

    def rate(self, previous, current, dt=dt):
        n_node = self.n_node

        def aero_tstep(deflection):
            return types.SimpleNamespace(control_surface_deflection=np.array(deflection),
                                         zeta=[np.zeros((3, 5, n_node))],
                                         zeta_dot=[np.zeros((3, 5, n_node))])

        grid = Aerogrid()
        grid.data_dict = {'aero_node': [True] * n_node,
                          'surface_distribution': [0],
                          'surface_m': np.array([4]),
                          'control_surface': np.zeros((1, n_node), dtype=int),
                          'control_surface_type': [2],
                          'control_surface_deflection': [self.initial_deflection],
                          'control_surface_chord': [1],
                          'chord': np.ones((1, n_node)),
                          'elastic_axis': np.full((1, n_node), 0.3),
                          'twist': np.zeros((1, n_node)),
                          'sweep': np.zeros((1, n_node)),
                          'm_distribution': b'uniform',
                          'airfoil_distribution': np.zeros((1, n_node), dtype=int)}
        grid.aero_settings = {'aligned_grid': False, 'freestream_dir': np.array([1., 0., 0.])}
        grid.airfoil_db = {0: lambda x: 0. * x}
        grid.initial_strip_z_rot = np.zeros((1, n_node))
        grid.surface_distribution = np.array([0])
        grid.n_elem = 1
        grid.n_surf = 1
        grid.dimensions = np.array([[4, n_node - 1]])
        grid.struct2aero_mapping = [[{'i_surf': 0, 'i_n': i}] for i in range(n_node)]
        grid.timestep_info = [aero_tstep(previous)]

        beam = types.SimpleNamespace(num_node_elem=n_node,
                                     num_elem=1,
                                     elements=[types.SimpleNamespace(global_connectivities=list(range(n_node)))],
                                     frame_of_reference_delta=np.zeros((1, n_node, 3)))
        grid.beam = beam
        structure_tstep = types.SimpleNamespace(pos=np.zeros((n_node, 3)),
                                                pos_dot=np.zeros((n_node, 3)),
                                                psi=np.zeros((1, n_node, 3)),
                                                psi_dot=np.zeros((1, n_node, 3)),
                                                for_pos=np.zeros(6),
                                                cga=lambda: np.eye(3),
                                                mb_dict=None,
                                                mb_prescribed_dict=None)

        with mock.patch('sharpy.aero.models.aerogrid.generate_strip', wraps=generate_strip) as strip:
            grid.generate_zeta_timestep_info(structure_tstep, aero_tstep(current), beam, grid.aero_settings,
                                             it=1, dt=dt)
        return strip.call_args_list[0][0][0]['control_surface']['deflection_dot']

    def test_rate_from_last_time_step(self):
        self.assertAlmostEqual(self.rate([0.1], [0.2]), 1.)
        self.assertAlmostEqual(self.rate([0.2], [0.2]), 0.)

    def test_rate_from_initial_deflection(self):
        # no deflection stored before the first command
        self.assertAlmostEqual(self.rate([], [0.2]), 1.5)

    def test_no_rate_without_time_step(self):
        self.assertAlmostEqual(self.rate([0.1], [0.2], dt=None), 0.)


class TestControlSurfacePidController(unittest.TestCase):

    def test_interface_with_solver(self):
        """``DynamicCoupled`` expects the controlled state and the control command"""
        controller = ControlSurfacePidController()
        controller.settings = {'P': 1., 'I': 0., 'D': 0., 'dt': 0.1, 'controlled_surfaces_coeff': [1., -1.]}
        controller.prescribed_input_time_history = np.zeros(1)
        controller.real_state_input_history = []
        controller.extract_time_history = lambda state: 0.
        controller.controller_wrapper = lambda **kwargs: (0.2, np.zeros(3))
        controller.log = mock.Mock()

        aero_tstep = types.SimpleNamespace(control_surface_deflection=np.array([]))
        state, command = controller.control(None, {'structural': None, 'aero': aero_tstep})
        self.assertIs(state['aero'], aero_tstep)
        self.assertEqual(command, 0.2)
        np.testing.assert_allclose(aero_tstep.control_surface_deflection, [0.2, -0.2])


if __name__ == '__main__':
    unittest.main()
