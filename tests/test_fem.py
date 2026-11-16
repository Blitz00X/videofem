import unittest
import numpy as np
from fem import solve, mesh, element


def inputs(**kw):
    p = dict(width=0.1, height=1., thickness=0.1, young=200e9, poisson=0.,
             density=7800., force=[0., 1000., 0.], gravity=False, nx=2, ny=8, nz=2)
    p.update(kw)
    return p


class FemTests(unittest.TestCase):
    def test_mesh_covers_volume_and_has_no_internal_boundary_faces(self):
        xyz, tet, faces = mesh(.3, .6, .1, 2, 3, 2)
        volumes = [element(xyz[t], 2e11, .3)[2] for t in tet]
        self.assertAlmostEqual(sum(volumes), .018, places=12)
        self.assertTrue(min(volumes) > 0)
        for f in faces:
            p = xyz[f]
            self.assertTrue(any(np.allclose(p[:, a], b) for a, b in
                                [(0, 0), (0, .3), (1, 0), (1, .6), (2, 0), (2, .1)]))

    def test_element_symmetric_and_rigid_body_motion_zero_energy(self):
        x = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=float)
        k, b, v = element(x, 200e9, .3)
        np.testing.assert_allclose(k, k.T, atol=1e-5)
        rotation = np.cross(np.array([.1, .2, .3]), x)
        np.testing.assert_allclose(b @ (rotation + [1,2,3]).ravel(), 0, atol=1e-14)

    def test_axial_patch_matches_exact_solution_and_force_balance(self):
        r = solve(inputs())
        y = np.array(r['nodes'])[:, 1]
        u = np.array(r['displacement'])
        np.testing.assert_allclose(u[:,1], y * 5e-7, atol=1e-17)
        np.testing.assert_allclose(u[:,[0,2]], 0., atol=1e-17)
        np.testing.assert_allclose(r['reaction_force'], [0,-1000,0], atol=1e-7)
        self.assertLess(r['force_balance_relative'], 1e-9)
        self.assertLess(r['moment_balance_absolute_Nm'], 1e-6)
        self.assertAlmostEqual(r['max_von_mises_Pa'], 100000, places=4)

    def test_force_and_young_scaling(self):
        a = solve(inputs(poisson=.25, force=[100.,0.,0.]))
        b = solve(inputs(poisson=.25, force=[200.,0.,0.]))
        c = solve(inputs(poisson=.25, force=[100.,0.,0.], young=400e9))
        self.assertAlmostEqual(b['max_displacement_m']/a['max_displacement_m'],2.,places=8)
        self.assertAlmostEqual(c['max_displacement_m']/a['max_displacement_m'],.5,places=8)

    def test_gravity_reaction_is_mass_times_g(self):
        r = solve(inputs(force=[0.,0.,0.], gravity=True))
        self.assertAlmostEqual(r['reaction_force'][1], .01 * 7800 * 9.81, places=6)

    def test_zero_load_gives_zero_fields(self):
        r = solve(inputs(force=[0,0,0]))
        self.assertEqual(r['max_displacement_m'],0.)
        self.assertEqual(r['max_von_mises_Pa'],0.)

    def test_invalid_inputs_rejected(self):
        for kw in [dict(young=0), dict(width=-1),dict(poisson=.5),dict(poisson=.495),
                   dict(nx=1000),dict(ny=1.2),dict(force=[1,2]),dict(height=float('nan')),
                   dict(force=[float('inf'),0,0]),dict(gravity='yes'),dict(nz=True),
                   dict(density=0,gravity=True),dict(thickness=1e-10)]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                solve(inputs(**kw))

    def test_extreme_numbers_are_validation_errors_not_nonfinite_results(self):
        for kw in [dict(young=1e-180), dict(young=10**1000),
                   dict(force=[10**1000,0,0]),dict(density=10**1000)]:
            with self.subTest(keys=list(kw)), self.assertRaises(ValueError):
                solve(inputs(**kw))


if __name__ == '__main__':
    unittest.main()
