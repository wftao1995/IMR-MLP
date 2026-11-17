"""Verify the exported MPI diagnostic can compile and record Allreduce calls."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class PrecisionMpiAuditTest(unittest.TestCase):
    def test_interposer_records_calls(self):
        compiler = shutil.which('mpicxx')
        launcher = shutil.which('mpiexec') or shutil.which('mpirun')
        if not compiler or not launcher:
            self.skipTest('MPI compiler and launcher are required')
        source = Path(__file__).resolve().parents[1] / 'benchmarks/mpi_audit.cpp'
        if not source.is_file():
            source = (
                Path(__file__).resolve().parents[4]
                / 'scripts/benchmark/standalone-family/mpi_audit.cpp'
            )
        self.assertTrue(source.is_file(), f'MPI audit source missing: {source}')
        with tempfile.TemporaryDirectory(prefix='mtp-mpi-audit-') as directory:
            root = Path(directory)
            library = root / 'mpi-audit.so'
            subprocess.run(
                [
                    compiler,
                    '-std=c++17',
                    '-shared',
                    '-fPIC',
                    str(source),
                    '-ldl',
                    '-o',
                    str(library),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            native = root / 'native.cpp'
            native.write_text('''#include <mpi.h>
extern "C" void CALL() {
  int x = 1, result = 0;
  MPI_Allreduce(&x, &result, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
}
''')
            for name, function in [('gpml', 'call_gpml'), ('imrmlp', 'call_imrmlp')]:
                subprocess.run(
                    [
                        compiler,
                        '-shared',
                        '-fPIC',
                        '-DCALL=' + function,
                        str(native),
                        '-o',
                        str(root / ('lib' + name + '_probe.so')),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            probe = root / 'probe.cpp'
            probe.write_text('''#include <mpi.h>
extern "C" void call_gpml();
extern "C" void call_imrmlp();
int main(int argc, char **argv) {
  MPI_Init(&argc, &argv);
  int x = 1, result = 0;
  MPI_Allreduce(&x, &result, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  call_gpml();
  call_imrmlp();
  MPI_Finalize();
  return result == 2 ? 0 : 1;
}
''')
            executable = root / 'probe'
            subprocess.run(
                [
                    compiler,
                    str(probe),
                    '-L' + str(root),
                    '-lgpml_probe',
                    '-limrmlp_probe',
                    '-Wl,-rpath,' + str(root),
                    '-o',
                    str(executable),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            env = dict(
                os.environ,
                STANDALONE_MPI_AUDIT=str(root),
                OMPI_ALLOW_RUN_AS_ROOT='1',
                OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1',
            )
            env['LD_PRELOAD'] = str(library) + (
                ':' + env['LD_PRELOAD'] if env.get('LD_PRELOAD') else ''
            )
            subprocess.run(
                [launcher, '-n', '2', str(executable)],
                check=True,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            for rank in range(2):
                report = json.loads((root / f'rank-{rank}-mpi.json').read_text())
                self.assertEqual(report['rank'], rank)
                self.assertTrue(
                    any(
                        row['origin'] == 'lammps_or_other' and row['calls'] >= 1
                        for row in report['records']
                    )
                )
                self.assertTrue(
                    any(
                        row['origin'] == 'native' and row['calls'] >= 2 for row in report['records']
                    )
                )

            # Exercise the diagnostic's default source path in the checkout or export.
            work = root / 'frozen'
            opts = {'backend': 'cuda', 'lmp': str(executable), 'precision': ['mixed']}
            file_hash = hashlib.sha256(executable.read_bytes()).hexdigest()
            work.mkdir()
            (work / 'freeze.json').write_text(
                json.dumps(
                    {
                        'options': opts,
                        'files': {str(executable): file_hash},
                    }
                )
            )
            for mode in ('fp64', 'mixed'):
                pilot = work / 'example' / 'mixed' / ('pilot-' + mode)
                pilot.mkdir(parents=True)
                input_file = pilot / 'input.lmp'
                input_file.write_text('run 2\nrun 5\n')
                record = {
                    'command': [launcher, '-n', '2', str(executable), '-in', str(input_file)],
                    'input_sha256': hashlib.sha256(input_file.read_bytes()).hexdigest(),
                }
                (pilot / 'record.json').write_text(json.dumps(record))
            output = root / 'diagnostic'
            driver = Path(__file__).resolve().parents[1] / 'benchmarks/precision_mpi.py'
            driver_env = dict(
                os.environ, OMPI_ALLOW_RUN_AS_ROOT='1', OMPI_ALLOW_RUN_AS_ROOT_CONFIRM='1'
            )
            driver_env.pop('CUDA_VISIBLE_DEVICES', None)
            driver_env.pop('HIP_VISIBLE_DEVICES', None)
            subprocess.run(
                [
                    sys.executable,
                    str(driver),
                    '--work',
                    str(work),
                    '--output',
                    str(output),
                    '--point',
                    'example',
                    '--ranks',
                    '2',
                    '--steps',
                    '1',
                ],
                check=True,
                env=driver_env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            result = json.loads((output / 'results.json').read_text())
            self.assertEqual(len(result['runs']), 2)
            self.assertEqual(
                result['source_sha256'], hashlib.sha256(source.read_bytes()).hexdigest()
            )


if __name__ == '__main__':
    unittest.main()
