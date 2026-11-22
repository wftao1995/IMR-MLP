#!/usr/bin/env python3
"""Radial packing/polynomial checks independent of the generated model header."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from prepare_forward_radial import prepare
from test_batch_lammps import write_model

DRIVER = r'''
#include "mtp_neighbor_cpu.h"
#include <cmath>
#include <random>
#include <algorithm>
struct Basis {double min_dist,max_dist,inverse_range,scaling;};
template<int W,int M,int N> int check() {
    constexpr int D=5,S=(M+7)/8*8,F=MLIPOptNeighborCPU::Layout<M,D>::fields;
    std::mt19937 random(72219);std::uniform_real_distribution<double> u(-1,1);
    double original[W][N*M+1],packed[W][N*S+1],poly[W][N*S+1];
    double expected[F*W+1],actual[F*W+1],horner[F*W+1],r[3*W],radius[W];
    Basis b[W];const Basis *bases[W];const double *co[W],*cp[W],*ch[W];
    for(int trial=0;trial<300;++trial) {
        for(int lane=0;lane<W;++lane) {
            b[lane]={.7+.1*lane,5.+.2*lane,0.,.01*(1+lane)};
            if(trial%2)b[lane].inverse_range=1/(b[lane].max_dist-b[lane].min_dist);
            radius[lane]=.05+(b[lane].max_dist-.05)*(trial+.5)/300;
            if(trial==299)radius[lane]=std::nextafter(b[lane].max_dist,0.);
            r[lane]=radius[lane];r[W+lane]=0;r[2*W+lane]=0;bases[lane]=b+lane;
            for(int k=0;k<N*M;++k)original[lane][1+k]=(trial%13==0 ? 0. : u(random));
            // Deliberately use unaligned bases and overwrite an existing cache.
            MLIPOptNeighborCPU::pack_radial<1,N>(original[lane]+1,M,packed[lane]+1);
            if constexpr (N<=12)
                MLIPOptNeighborCPU::pack_radial<2,N>(original[lane]+1,M,poly[lane]+1);
            co[lane]=original[lane]+1;cp[lane]=packed[lane]+1;ch[lane]=poly[lane]+1;
            for(int k=0;k<N;++k)for(int mu=M;mu<S;++mu)
                if(cp[lane][k*S+mu]!=0 || (N<=12 && ch[lane][k*S+mu]!=0))return 1;
        }
        MLIPOptNeighborCPU::evaluate<W,M,D,0,N>(bases,co,r,radius,expected+1);
        MLIPOptNeighborCPU::evaluate<W,M,D,1,N>(bases,cp,r,radius,actual+1);
        if constexpr (N<=12)
            MLIPOptNeighborCPU::evaluate<W,M,D,2,N>(bases,ch,r,radius,horner+1);
        for(int i=1;i<=F*W;++i) {
            auto close=[&](double got){return std::isfinite(got) &&
                std::abs(got-expected[i])<=2e-11*(1+std::abs(expected[i]));};
            if(!close(actual[i]) || (N<=12 && !close(horner[i])))return 2;
        }
    }
    return 0;
}
int main(){return check<1,1,1>()||check<2,3,6>()||check<4,6,7>()||check<8,8,8>()||
                  check<8,9,12>()||check<4,3,64>();}
'''


class ForwardRadialTests(unittest.TestCase):
    def test_packing_padding_rebuild_and_polynomial_rounding(self):
        include = Path(__file__).resolve().parents[2] / "opt"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "check.cpp").write_text(DRIVER)
            flags = shlex.split(
                os.environ.get("MTP_FORWARD_TEST_FLAGS", "-O3 -march=native -ffp-contract=fast")
            )
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-fopenmp-simd",
                    *flags,
                    "-I",
                    str(include),
                    str(path / "check.cpp"),
                    "-o",
                    str(path / "check"),
                ],
                check=True,
            )
            subprocess.run([str(path / "check")], check=True)

    def test_probe_export_validation_and_reproduction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            model = path / "fixture.mtp"
            write_model(model, False, 7)
            output = path / "probe"
            prepare(model, output)
            record = json.loads((output / "source-record.json").read_text())
            self.assertEqual(record["channels"], 2)
            self.assertEqual(record["radial_size"], 7)
            subprocess.run(record["compile"], cwd=output, check=True)
            run = subprocess.run(
                record["run"], cwd=output, check=True, capture_output=True, text=True
            )
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            self.assertEqual(len(rows), 60)
            self.assertTrue(
                all(r["seconds"] > 0 and r["moment_scaled_error"] < 1e-11 for r in rows)
            )
            with self.assertRaises(ValueError):
                prepare(model, output)
            model.write_text(model.read_text().replace("RBChebyshev", "RBChebyCos"))
            with self.assertRaises(ValueError):
                prepare(model, path / "unsupported")


if __name__ == "__main__":
    unittest.main()
