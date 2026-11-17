#!/usr/bin/env python3
"""Source-only installer lifecycle and independent runtime compilation."""

import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


INSTALLER = Path(__file__).resolve().parents[1] / 'install.sh'


class InstallTest(unittest.TestCase):
    def test_lifecycle_and_runtime(self):
        with tempfile.TemporaryDirectory(prefix='mlip transport ') as directory:
            root = Path(directory)
            target = root / 'src'
            target.mkdir()
            for name in ('atom.h', 'pair.h', 'thr_omp.h'):
                (target / name).write_text('// mock LAMMPS header\n')

            def run(*options, error=None):
                result = subprocess.run(
                    [str(INSTALLER), *options, str(target)],
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                if error is None:
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(error, result.stdout + result.stderr)

            run('--with-omp')
            manifest = target / '.mlip_transport_manifest'
            entries = manifest.read_text()
            self.assertIn('gpm_container.h', entries)
            self.assertIn('mlip_transport_runtime/mlip-core/cpu/mtp_cpu.cpp', entries)
            self.assertIn('standalone/vendor/eigen3/Eigen/Eigenvalues', entries)
            for line in entries.splitlines():
                digest, name = line.split(maxsplit=1)
                self.assertEqual(hashlib.sha256((target / name).read_bytes()).hexdigest(), digest)

            # Only the installed root is on the include path. This catches
            # accidentally depending on the checkout or system Eigen headers.
            for name in ('model', 'cpu', 'radial'):
                command = shlex.split(os.environ.get('CXX', 'c++'))
                command += [
                    '-std=c++17',
                    '-O0',
                    '-I' + str(target),
                    '-c',
                    str(target / f'mlip_transport_{name}.cpp'),
                    '-o',
                    str(root / (name + '.o')),
                ]
                result = subprocess.run(command, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)

            run('--with-omp', error='already installed')
            installed = target / 'pair_mlip_transport.cpp'
            original = installed.read_bytes()
            installed.write_bytes(original + b'\n// locally edited\n')
            run('--uninstall', error='was modified')
            self.assertTrue(manifest.exists())
            installed.write_bytes(original)
            installed.unlink()
            run('--uninstall', error='is missing')
            installed.write_bytes(original)
            saved = target / 'saved.cpp'
            installed.rename(saved)
            installed.symlink_to(saved)
            run('--uninstall', error='symlink')
            installed.unlink()
            saved.rename(installed)
            manifest.write_text(entries + '0 mlip_transport_runtime/../../outside\n')
            run('--uninstall', error='unsafe manifest')
            manifest.write_text(entries)
            run('--uninstall')
            self.assertFalse((target / 'mlip_transport_runtime').exists())
            self.assertEqual({p.name for p in target.iterdir()}, {'atom.h', 'pair.h', 'thr_omp.h'})
            run()
            self.assertFalse((target / 'pair_mlip_transport_omp.cpp').exists())
            extra = target / 'mlip_transport_runtime/local-note'
            extra.write_text('keep')
            run('--uninstall')
            self.assertEqual(extra.read_text(), 'keep')


if __name__ == '__main__':
    unittest.main()
