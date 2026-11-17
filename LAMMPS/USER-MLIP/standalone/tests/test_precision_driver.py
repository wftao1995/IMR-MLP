#!/usr/bin/env python3
"""Check runner concurrency and evidence invalidation without a GPU or LAMMPS."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'benchmarks'))
from precision_benchmark import sample_lengths, source, validate_dynamics


STUB = '''import argparse,os,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--work',type=Path);p.add_argument('--precision');p.add_argument('--lmp',type=Path)
a,extra=p.parse_known_args();a.work.mkdir()
if '--backend-reference' in extra:
    assert Path(extra[extra.index('--backend-reference')+1]).is_dir()
(a.work/'arguments.json').write_text(__import__('json').dumps(extra))
if os.environ.get('PRECISION_DRIVER_MUTATE'):
    a.lmp.write_text('changed input')
elif a.precision!='fp64' and '--global-only' not in extra:
    (a.work/'started').touch()
    prefix=a.work.name.split('-')[0]+'-'
    other=a.work.parent/(prefix+('fp32' if a.precision=='mixed-compute' else 'mixed-compute'))/'started'
    deadline=time.monotonic()+10
    while not other.exists():
        if time.monotonic()>deadline:raise RuntimeError('Concurrent peer did not start')
        time.sleep(.02)
raise SystemExit(1 if a.precision=='fp32' else 0)
'''


class PrecisionDriverTest(unittest.TestCase):
    def run_driver(self, root, mutate=False, radial=False):
        tests = root / 'tests'
        tests.mkdir()
        driver = tests / 'precision_acceptance.py'
        shutil.copyfile(Path(__file__).with_name(driver.name), driver)
        (tests / 'family_regression.py').write_text(STUB)
        models = root / 'models'
        models.mkdir()
        executable = root / 'frozen-executable'
        executable.write_text('unused mock executable')
        work = root / 'results'
        command = [
            sys.executable,
            str(driver),
            '--backend',
            'cuda',
            '--lmp',
            str(executable),
            '--models',
            str(models),
            '--suites',
            'radial' if radial else 'static',
            '--precision',
            'mixed-compute',
            'fp32',
            '--ranks',
            '1',
            '--jobs',
            '2',
            '--work',
            str(work),
        ]
        if radial:
            command += ['--radial-models', str(models)]
        env = os.environ.copy()
        if mutate:
            env['PRECISION_DRIVER_MUTATE'] = '1'
        else:
            env.pop('PRECISION_DRIVER_MUTATE', None)
        result = subprocess.run(
            command,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        )
        return result, work, executable

    def test_parallel_failures_remain_failures(self):
        with tempfile.TemporaryDirectory() as folder:
            result, work, _ = self.run_driver(Path(folder))
            self.assertEqual(result.returncode, 1, result.stdout)
            status = json.loads((work / 'status.json').read_text())
            self.assertEqual(
                {row['label'] for row in status},
                {
                    'static-fp64',
                    'static-mixed-compute',
                    'static-fp32',
                    'global-mixed-compute',
                    'global-fp32',
                },
            )
            completion = json.loads((work / 'completion.json').read_text())
            self.assertTrue(completion['completed'])
            self.assertEqual(set(completion['failed']), {'static-fp32', 'global-fp32'})
            self.assertEqual(completion['suites'], 5)

    def test_changed_binary_invalidates_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            result, work, executable = self.run_driver(Path(folder), True)
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertFalse((work / 'completion.json').exists())
            self.assertEqual(
                json.loads((work / 'invalidated.json').read_text())['changed_files'],
                [str(executable)],
            )

    def test_radial_candidates_use_completed_backend_fp64(self):
        with tempfile.TemporaryDirectory() as folder:
            result, work, _ = self.run_driver(Path(folder), radial=True)
            self.assertEqual(result.returncode, 1, result.stdout)
            status = json.loads((work / 'status.json').read_text())
            self.assertEqual(status[0]['label'], 'radial-fp64')
            self.assertEqual(
                {row['label'] for row in status},
                {'radial-fp64', 'radial-mixed-compute', 'radial-fp32'},
            )
            for mode in ['mixed-compute', 'fp32']:
                args = json.loads((work / ('radial-' + mode) / 'arguments.json').read_text())
                self.assertEqual(
                    args[args.index('--backend-reference') + 1], str(work / 'radial-fp64')
                )

    def test_moving_pairs_cover_identical_physical_time(self):
        counts, warms = sample_lengths({'fp64': 0.001, 'fp32': 0.004}, 1.5, True)
        self.assertEqual(counts, {'fp64': 1500, 'fp32': 1500})
        self.assertEqual(warms, {'fp64': 300, 'fp32': 300})
        self.assertTrue(
            all(counts[r] * rate >= 1.5 for r, rate in {'fp64': 0.001, 'fp32': 0.004}.items())
        )

    def test_dynamics_uses_requested_masses_and_preserves_static_checks(self):
        settings = dict(
            masses=[26.9815385, 58.6934], temperature=300.0, timestep=0.001, seed=20261026
        )
        config = dict(file='input.data', replicate=[4, 4, 4], dynamics=settings)
        args = (
            dict(model='AlNi.mtp', mapping='0 1'),
            config,
            Path('/frozen'),
            'cuda',
            'fp32',
            'EFW',
            300,
            1500,
        )
        moving = source(*args)
        self.assertIn('mass 2 58.693', moving)
        self.assertIn('fix integrate all nve\n', moving)
        self.assertIn('run 300\nrun 1500\n', moving)
        self.assertIn('write_dump all custom final.dump', moving)
        check = source(*args, check=True)
        self.assertNotIn('fix integrate', check)
        self.assertIn('run 0\n', check)
        with self.assertRaises(ValueError):
            validate_dynamics(dict(settings, timestep=0.0))


if __name__ == '__main__':
    unittest.main()
