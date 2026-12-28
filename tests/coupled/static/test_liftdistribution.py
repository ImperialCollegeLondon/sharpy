import os
import tempfile
import types
import unittest
import numpy as np

from sharpy.postproc.liftdistribution import LiftDistribution


class TestLiftDistribution(unittest.TestCase):
    """
    The exported lift must include the steady and the unsteady aerodynamic forces.
    """

    def lift(self, steady, unsteady, folder):
        n_node = 3
        zeta = np.zeros((3, 2, n_node))
        zeta[0, 1, :] = 1.
        zeta[1, :, :] = np.arange(n_node)

        def vertex_forces(value):
            forces = np.zeros((6, 2, n_node))
            forces[2, 0, :] = value
            return [forces]

        u_ext = np.zeros_like(zeta)
        u_ext[0] = 10.

        struct_tstep = types.SimpleNamespace(pos=zeta[:, 0, :].T,
                                             pos_dot=np.zeros((n_node, 3)),
                                             psi=np.zeros((1, 3, 3)),
                                             quat=np.array([1., 0., 0., 0.]),
                                             for_vel=np.zeros(6),
                                             cag=lambda: np.eye(3))
        aero_tstep = types.SimpleNamespace(forces=vertex_forces(steady),
                                           dynamic_forces=vertex_forces(unsteady),
                                           zeta=[zeta],
                                           u_ext=[u_ext])
        structure = types.SimpleNamespace(num_node=n_node,
                                          node_master_elem=np.array([[0, 0], [0, 1], [0, 2]]),
                                          connectivities=np.array([[0, 1, 2]]))
        aero = types.SimpleNamespace(data_dict={'aero_node': [True] * n_node},
                                     surface_distribution=[0],
                                     struct2aero_mapping=[[{'i_surf': 0, 'i_n': i}] for i in range(n_node)])

        postprocessor = LiftDistribution()
        postprocessor.data = types.SimpleNamespace(structure=structure, aero=aero, ts=0)
        postprocessor.settings = {'coefficients': False, 'text_file_name': 'lift', 'rho': 1.225}
        postprocessor.folder = folder
        postprocessor.lift_distribution(struct_tstep, aero_tstep)
        return np.loadtxt(os.path.join(folder, 'lift_ts0.txt'), delimiter=',')[:, 5]

    def test_unsteady_forces_are_included(self):
        with tempfile.TemporaryDirectory() as folder:
            np.testing.assert_allclose(self.lift(3., 0., folder), 3.)
            np.testing.assert_allclose(self.lift(3., 2., folder), 5.)


if __name__ == '__main__':
    unittest.main()
