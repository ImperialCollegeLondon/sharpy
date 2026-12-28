import types
import unittest
import numpy as np

from sharpy.solvers.dynamiccoupled import DynamicCoupled


class TestMapForces(unittest.TestCase):
    """
    The coefficient that switches and ramps the unsteady aerodynamic (added mass) force must not act on the prescribed
    dynamic forces or on the forces from runtime generators.
    """

    aero_unsteady = 4.
    prescribed = 10.
    runtime = 100.

    def total_force(self, coefficient):
        n_node = 3

        def nodal(value):
            force = np.zeros((n_node, 6))
            force[:, 2] = value
            return force

        # one node per spanwise station, all the aerodynamic force in the leading edge vertex
        zeta = [np.zeros((3, 2, n_node))]
        steady = [np.zeros((6, 2, n_node))]
        dynamic = [np.zeros((6, 2, n_node))]
        dynamic[0][2, 0, :] = self.aero_unsteady

        structure = types.SimpleNamespace(node_master_elem=None,
                                          connectivities=np.array([[0, 1, 2]]),
                                          ini_info=types.SimpleNamespace(steady_applied_forces=nodal(0.)),
                                          dynamic_input=[{'dynamic_forces': nodal(self.prescribed)}])
        aero = types.SimpleNamespace(struct2aero_mapping=[[{'i_surf': 0, 'i_n': i}] for i in range(n_node)],
                                     data_dict=None)
        structural_kstep = types.SimpleNamespace(pos=np.zeros((n_node, 3)),
                                                 psi=np.zeros((1, 3, 3)),
                                                 cag=lambda: np.eye(3),
                                                 steady_applied_forces=nodal(0.),
                                                 unsteady_applied_forces=nodal(0.),
                                                 runtime_steady_forces=nodal(0.),
                                                 runtime_unsteady_forces=nodal(self.runtime),
                                                 postproc_node={})
        aero_kstep = types.SimpleNamespace(forces=steady, dynamic_forces=dynamic, zeta=zeta)

        solver = DynamicCoupled()
        solver.data = types.SimpleNamespace(structure=structure, aero=aero, ts=1)
        solver.correct_forces = False
        solver.map_forces(aero_kstep, structural_kstep, unsteady_forces_coeff=coefficient)

        return structural_kstep

    def test_coefficient_only_scales_aerodynamic_force(self):
        for coefficient in (0., 0.5, 1.):
            with self.subTest(coefficient=coefficient):
                structural_kstep = self.total_force(coefficient)
                aero = coefficient * self.aero_unsteady
                np.testing.assert_allclose(structural_kstep.unsteady_applied_forces[:, 2],
                                           aero + self.prescribed + self.runtime)
                np.testing.assert_allclose(structural_kstep.postproc_node['aero_unsteady_forces'][:, 2], aero)


if __name__ == '__main__':
    unittest.main()
