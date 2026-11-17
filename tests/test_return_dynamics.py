"""Real-model manual returns, without lung contact, rendering, or hardware."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.benchmark_return import run


class ReturnDynamicsTests(unittest.TestCase):
    def run_return(self, vectors, final):
        # Use the production controller: no gain, armature or damping override.
        with TemporaryDirectory(prefix='bronchtwin_return_') as directory:
            args = SimpleNamespace(
                output=str(Path(directory)/'return.json'),
                vectors=json.dumps(vectors), final=json.dumps(final),
                contact=False, feed_mm=0., hold=.5, duration=.25,
                gain=None, limit=.3, damping=None, braking=None, armature=None,
                profile=False, legacy_return=False)
            with redirect_stdout(io.StringIO()):
                result = run(args)
        self.assertEqual(result['warnings'], 0)
        self.assertIsNone(result['failure'])
        for section in result['sections']:
            self.assertLess(section['reverse_deg'], .15, section)
        # A rapid response is only meaningful after both segments really bend.
        self.assertGreater(result['sections'][0]['initial_deg'], 30.)
        self.assertGreater(result['sections'][1]['initial_deg'], 90.)
        return result

    def assert_returned(self, result, section, seconds):
        values = result['sections'][section]
        self.assertIsNotNone(values['settle_1deg_s'], values)
        self.assertLess(values['settle_1deg_s'], seconds, values)
        self.assertLess(values['final_deg'], 1., values)

    def assert_held(self, result, section, peak_tolerance_deg):
        values = result['sections'][section]
        self.assertIsNotNone(values['held_vector_change_deg'], values)
        self.assertLess(values['held_vector_change_deg'], peak_tolerance_deg, values)
        before = min(result['samples'], key=lambda s: abs(s['t']-result['release_s']))
        initial = np.asarray(before['bend_deg'][section])
        final = np.asarray(result['samples'][-1]['bend_deg'][section])
        # Check direction as well as total angle once the other segment returns.
        self.assertLess(float(np.linalg.norm(final-initial)), 1., values)

    def test_both_sections_return_from_large_free_bends(self):
        result = self.run_return([[.75, 0.], [0., .8]], [[0., 0.], [0., 0.]])
        self.assert_returned(result, 0, .04)
        self.assert_returned(result, 1, .08)

    def test_distal_returns_while_proximal_holds(self):
        result = self.run_return([[.75, 0.], [0., .8]], [[.75, 0.], [0., 0.]])
        self.assert_returned(result, 1, .065)
        # Existing manual decoupling has a roughly 0.48-degree transient here.
        self.assert_held(result, 0, .75)

    def test_proximal_returns_while_distal_holds(self):
        result = self.run_return([[.75, 0.], [0., .8]], [[0., 0.], [0., .8]])
        self.assert_returned(result, 0, .045)
        # The unchanged distal route has a roughly 1.10-degree transient here.
        self.assert_held(result, 1, 1.5)

    def test_opposite_diagonal_bends_return_without_reverse_swing(self):
        result = self.run_return([[-.6, .6], [-.65, -.65]], [[0., 0.], [0., 0.]])
        self.assert_returned(result, 0, .05)
        self.assert_returned(result, 1, .08)


if __name__ == '__main__':
    unittest.main()
