"""CPU checks of matrix selection and timing reduction. No RTL is simulated."""
import unittest

import matrix
import report


class MatrixTest(unittest.TestCase):
    def test_profiles(self):
        cases = matrix.plan('index', None, matrix.LENGTHS, False)
        self.assertEqual(len(cases), 15)
        for name, length, scope, profile, _, modes in cases:
            with self.subTest(name=name):
                h, k, bound = report.PROFILES[profile]
                first, last = bound(length-15), bound(length)
                self.assertEqual(scope, 'index')
                self.assertEqual(modes, ['native', 'serial'])
                self.assertEqual(h, 64 if profile in ('CSA', 'ERNIE') else 32)
                if profile in ('GLM', 'CSA'):
                    self.assertEqual((k, first, last), (512, length//4-4, length//4))
                elif profile == 'ERNIE':
                    self.assertEqual((k, first, last), (2048, length-143, length-128))
                else:
                    self.assertEqual((k, first, last), (2048, length-15, length))
                self.assertEqual(last % 64, 0)

    def test_consumer(self):
        with self.assertRaises(ValueError):
            matrix.plan('csa64', ['ERNIE'], [8192], False)
        for suite, batches in (('csa8', 1), ('csa64', 8)):
            cases = matrix.plan(suite, None, matrix.LENGTHS, False)
            self.assertEqual(len(cases), 3)
            for _, _, scope, profile, count, modes in cases:
                self.assertEqual((scope, profile, count), ('full', 'CSA', batches))
                self.assertEqual(modes, ['native', 'idle', 'serial', 'mixed'])

    def test_reload_occurs_once_per_row(self):
        events = []
        for _ in range(8):
            events.append('reload')
            for _ in range(8):
                events.append('attention')
                events.extend(['gather', 'qk', 'softmax', 'pv'] * 10)
                events.append('output')
            events.append('row_done')
        pc = [(label, tick) for tick, label in enumerate(events)]
        reduced = report.spans(pc, True, False, 8, 8)
        self.assertEqual(reduced['reload'], 8)
        self.assertEqual(reduced['phase_gather'], 640)
        self.assertEqual(reduced['phase_pv'], 640)
        with self.assertRaises(ValueError):
            report.spans(pc[1:], True, False, 8, 8)
        with self.assertRaises(ValueError):
            report.spans(pc[:3]+pc[4:], True, False, 8, 8)


if __name__ == '__main__':
    unittest.main()
