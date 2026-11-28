import math
import unittest

import numpy as np

from beam import BeamCase, PointLoad, Quantity, Section, Shape, Support, UniformLoad, solve
from case_file import dump_case, load_case


class BeamTests(unittest.TestCase):
    length = 1200
    modulus = 205_000
    sections = (Section(Shape.CIRCLE, 48), Section(Shape.RECTANGLE, 37, 52))

    def case(self, support, section=None, points=(), uniforms=()):
        return BeamCase(self.length, support, section or self.sections[0],
                        "テスト鋼", self.modulus, points, uniforms)

    def test_cantilever_tip_force(self):
        length, force = self.length, 1700
        for section in self.sections:
            with self.subTest(section=section):
                result = solve(self.case(Support.CANTILEVER, section, (PointLoad(length, force),)))
                self.assertAlmostEqual(result.reactions[0].force, force)
                self.assertAlmostEqual(result.reactions[0].moment, force * length)
                left, right, moment, v = result.values_at(length)
                np.testing.assert_allclose([left, right, moment], [force, 0, 0], atol=1e-8)
                self.assertAlmostEqual(v, force * length**3 / (3 * self.modulus * section.inertia))

    def test_simple_center_force(self):
        length, force = self.length, 1800
        for section in self.sections:
            with self.subTest(section=section):
                result = solve(self.case(Support.SIMPLE, section, (PointLoad(length / 2, force),)))
                self.assertEqual([r.force for r in result.reactions], [force / 2, force / 2])
                left, right, moment, v = result.values_at(length / 2)
                np.testing.assert_allclose([left, right, moment], [force / 2, -force / 2, force * length / 4])
                self.assertAlmostEqual(v, force * length**3 / (48 * self.modulus * section.inertia))
                self.assertAlmostEqual(result.peak(Quantity.DEFLECTION)[1], length / 2)

    def test_fixed_full_uniform(self):
        length, intensity = self.length, 2.5
        for section in self.sections:
            with self.subTest(section=section):
                result = solve(self.case(Support.FIXED, section, uniforms=(UniformLoad(0, length, intensity),)))
                left, right = result.reactions
                np.testing.assert_allclose([left.force, right.force], [intensity * length / 2] * 2)
                self.assertAlmostEqual(left.moment, intensity * length**2 / 12)
                self.assertAlmostEqual(right.moment, -intensity * length**2 / 12)
                v = result.segments[0].curves[Quantity.DEFLECTION.value]
                np.testing.assert_allclose([v(0), v(1), v.deriv()(0), v.deriv()(1)], 0, atol=1e-10)
                peak, x = result.peak(Quantity.DEFLECTION)
                self.assertAlmostEqual(peak, intensity * length**4 / (384 * self.modulus * section.inertia))
                self.assertAlmostEqual(x, length / 2)

    def test_combined_loads_and_equilibrium(self):
        length = self.length
        points = (PointLoad(0, 100), PointLoad(317, 900), PointLoad(317, -60), PointLoad(length, -75))
        uniforms = (UniformLoad(140, 890, 1.5), UniformLoad(430, 1050, -0.7))
        loads = [(p.x, p.force) for p in points]
        loads += [((q.end + q.start) / 2, q.intensity * (q.end - q.start)) for q in uniforms]
        for support in Support:
            with self.subTest(support=support):
                result = solve(self.case(support, points=points, uniforms=uniforms))
                self.assertAlmostEqual(sum(r.force for r in result.reactions), sum(p for _, p in loads))
                self.assertAlmostEqual(sum(r.force * r.x + (r.moment or 0) for r in result.reactions),
                                       sum(x * p for x, p in loads), places=7)
                left, right, _, _ = result.values_at(317)
                self.assertAlmostEqual(right - left, -840)
                for x in (321, 500, 891):
                    combined = np.array(result.values_at(x))
                    first = np.array(solve(self.case(support, points=points)).values_at(x))
                    second = np.array(solve(self.case(support, uniforms=uniforms)).values_at(x))
                    np.testing.assert_allclose(combined, first + second, atol=1e-8)
                self.assertEqual(result.values_at(0)[0], 0)
                self.assertEqual(result.values_at(length)[1], 0)

    def test_off_center_deflection_peak_is_inside_interval(self):
        length, a = self.length, 209
        result = solve(self.case(Support.SIMPLE, points=(PointLoad(a, 1000),)))
        peak, x = result.peak(Quantity.DEFLECTION)
        self.assertGreater(peak, 0)
        self.assertAlmostEqual(x, length - math.sqrt((length**2 - a**2) / 3))

    def test_endpoint_support_loads_and_zero_case(self):
        length = self.length
        for support in Support:
            points = (PointLoad(0, 100),)
            if support is not Support.CANTILEVER:
                points += (PointLoad(length, 120),)
            result = solve(self.case(support, points=points))
            self.assertEqual([r.force for r in result.reactions], [p.force for p in points])
            for quantity in Quantity:
                self.assertEqual(result.peak(quantity)[0], 0)

    def test_invalid_inputs_and_saved_condition(self):
        with self.assertRaises(ValueError):
            self.case(Support.SIMPLE, points=(PointLoad(-1, 10),))
        with self.assertRaises(ValueError):
            self.case(Support.SIMPLE, uniforms=(UniformLoad(1, 1, 2),))
        with self.assertRaises(ValueError):
            Section(Shape.RECTANGLE, 10, 0)
        case = self.case(Support.FIXED, self.sections[1], (PointLoad(7, -2),), (UniformLoad(4, 50, 2),))
        self.assertEqual(load_case(dump_case(case).encode()), case)
