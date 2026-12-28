import types
import unittest
import numpy as np

import sharpy.utils.algebra as algebra
from sharpy.aero.utils.airfoilpolars import Polar
from sharpy.generators.polaraeroforces import PolarCorrection


def linear_polar():
    """Thin airfoil lift, constant drag and constant pitching moment"""
    aoa = np.deg2rad(np.arange(-10., 11.))
    polar = Polar()
    polar.initialise(np.column_stack((aoa, 2. * np.pi * aoa, 0.02 + 0. * aoa, -0.05 + 0. * aoa)))
    return polar


class TestPolar(unittest.TestCase):

    def test_scalar_and_array_queries(self):
        polar = linear_polar()
        for aoa in (0.05, np.float64(0.05)):
            np.testing.assert_allclose(polar.get_coefs(aoa), (2. * np.pi * 0.05, 0.02, -0.05))

        cl, cd, cm = polar.get_coefs(np.array([-0.05, 0.05]))
        np.testing.assert_allclose(cl, 2. * np.pi * np.array([-0.05, 0.05]))
        np.testing.assert_allclose(cd, [0.02, 0.02])
        np.testing.assert_allclose(cm, [-0.05, -0.05])

    def test_drag_and_moment_at_zero_lift(self):
        np.testing.assert_allclose(linear_polar().get_cdcm_from_cl(0.), (0.02, -0.05))


class TestPolarCorrection(unittest.TestCase):
    """
    Correction of the forces at one node of a rectangular wing, with the UVLM forces given
    """

    rho = 1.225
    u_inf = 10.
    chord = 0.4
    span = 1.
    n_chord = 4
    n_span = 2
    alpha = np.deg2rad(4.)
    lift_coef = 0.3

    @property
    def force_coef(self):
        # area of the panels that contribute to the node
        return 0.5 * self.rho * self.u_inf ** 2 * self.chord * self.span / self.n_span

    def correct(self, lift_coef=lift_coef, elastic_axis=0.25, moment=0., yaw=0., polar=None, **settings):
        """
        Returns the forces and moments of the node in the B frame, for a wing at an angle of attack ``alpha``. The
        UVLM gives a lift and a pitching moment ``moment``. The wing and the flow are rotated together by ``yaw``.
        """
        rot_yaw = algebra.rotation3d_z(yaw)
        cga = rot_yaw.dot(algebra.rotation3d_y(self.alpha))
        cab = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])

        # the grid is shifted by a quarter of a panel
        x = self.chord * (np.linspace(0., 1., self.n_chord + 1) - elastic_axis + 0.25 / self.n_chord)
        zeta_a = np.zeros((3, self.n_chord + 1, self.n_span + 1))
        zeta_a[0] = x[:, None]
        zeta_a[1] = np.linspace(-0.5 * self.span, 0.5 * self.span, self.n_span + 1)
        zeta = np.einsum('ij,jkl->ikl', cga, zeta_a)
        u_ext = np.zeros_like(zeta)
        u_ext += rot_yaw.dot(np.array([self.u_inf, 0., 0.]))[:, None, None]

        lift_g = rot_yaw.dot(np.array([0., 0., lift_coef * self.force_coef]))
        struct_forces = np.zeros((1, 6))
        struct_forces[0, :3] = cab.T.dot(cga.T.dot(lift_g))
        struct_forces[0, 3] = moment

        flat_airfoil = np.column_stack((np.linspace(0., 1., 11), np.zeros(11)))
        aero = types.SimpleNamespace(data_dict={'aero_node': [True],
                                                'airfoil_distribution': np.zeros((1, 3), dtype=int),
                                                'airfoils': {'0': flat_airfoil}},
                                     struct2aero_mapping=[[{'i_surf': 0, 'i_n': 1}]],
                                     polars=[linear_polar() if polar is None else polar],
                                     dimensions=np.array([[self.n_chord, self.n_span]]))
        structure = types.SimpleNamespace(num_node=1, node_master_elem=np.array([[0, 0]]))
        structural_kstep = types.SimpleNamespace(quat=algebra.rotation2quat(cga),
                                                 pos=np.zeros((1, 3)),
                                                 pos_dot=np.zeros((1, 3)),
                                                 for_vel=np.zeros(6),
                                                 psi=np.tile(algebra.rotation2crv(cab), (1, 3, 1)))

        generator = PolarCorrection()
        generator.initialise(settings, aero=aero, structure=structure, rho=self.rho, output_folder='.')
        generator.write_induced_aoa_of_each_node = lambda *args: None
        return generator.generate(aero_kstep=types.SimpleNamespace(zeta=[zeta], u_ext=[u_ext]),
                                  structural_kstep=structural_kstep,
                                  struct_forces=struct_forces,
                                  ts=0)[0]

    def test_pitching_moment(self):
        """
        The moment of the polar and the moment of the viscous drag are added once to the UVLM moment. If the lift is
        corrected too, the moment comes from the polar only. The result does not depend on the heading.
        """
        elastic_axis = 0.4
        uvlm_moment = 0.7
        # quarter chord behind and above the node, in stability axes
        arm_x = (0.25 - elastic_axis) * self.chord * np.cos(self.alpha)
        arm_z = -(0.25 - elastic_axis) * self.chord * np.sin(self.alpha)
        polar_moment = (-0.05 * self.chord + 0.02 * arm_z) * self.force_coef
        lift_moment = -arm_x * self.lift_coef * self.force_coef

        for yaw in np.deg2rad([0., 30., 90., 180.]):
            for moment_from_polar in (False, True):
                for correct_lift in (False, True):
                    with self.subTest(yaw=yaw, moment_from_polar=moment_from_polar, correct_lift=correct_lift):
                        if moment_from_polar and correct_lift:
                            reference = polar_moment + lift_moment
                        else:
                            reference = polar_moment + uvlm_moment
                        forces = self.correct(elastic_axis=elastic_axis,
                                              moment=uvlm_moment,
                                              yaw=yaw,
                                              cd_from_cl=True,
                                              correct_lift=correct_lift,
                                              moment_from_polar=moment_from_polar)
                        # x_b points along the span, it is the pitching axis
                        np.testing.assert_allclose(forces[3:], [reference, 0., 0.], atol=1e-10)

    def test_zero_lift_angle_setting_in_degrees(self):
        # zero-lift angle of -2 degrees: the polar has to be evaluated there when the UVLM gives no lift
        polar = linear_polar()
        queries = []
        get_coefs = polar.get_coefs

        def record(aoa):
            queries.append(aoa)
            return get_coefs(aoa)

        polar.get_coefs = record
        self.correct(lift_coef=0., polar=polar, cd_from_cl=False, aoa_cl0=[-2.])
        np.testing.assert_allclose(queries, [np.deg2rad(-2.)])


if __name__ == '__main__':
    unittest.main()
