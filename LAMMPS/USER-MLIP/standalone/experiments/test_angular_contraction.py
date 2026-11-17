#!/usr/bin/env python3
"""Compare angular-first and pair-precontracted forces with analytic Jacobians."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from generate_mtp_basic import generate

DRIVER = r"""
#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>
#include "kernel.h"
#include "mtp_neighbor_cpu.h"
struct Coord { double x,y,z; };
template<int W> int check() {
    constexpr int M=MLIPOptLab::neighbor_radial_count, D=MLIPOptLab::neighbor_degree_count;
    constexpr int B=MLIPOptLab::basic_count, A=MLIPOptLab::angular_count;
    using L=MLIPOptNeighborCPU::Layout<M,D>;
    std::vector<double> block(L::fields*W+1),aos(2*M*W+1);
    double xyz[W][3],*positions[W];int ids[W];const double center[]={.7,-.4,.2};
    // Unaligned cache/outputs, sparse/duplicate moments, changing ordered pairs,
    // negative/axis directions, small/large radii, and nonuniform radial values.
    std::vector<double> values(M*W+1), derivatives(M*W+1), direction(3*W+1), inverse(W+1);
    std::vector<double> basis(8*W+1), basis_d(8*W+1), coeff(3*M*8), g(B), h(3*8*A);
    double out[3*W+1], reference[3*W], norm[W]; const double *adjoints[W];
    for(int trial=0;trial<80;++trial) {
        for(int i=0;i<B;++i)g[i]=std::sin(i*.71+trial*.23);
        for(int i=0;i<3*M*8;++i)coeff[i]=std::cos(i*.17+trial*.31);
        for(int s=0;s<3;++s)MLIPOptLab::prepare_radial_adjoint(coeff.data()+s*M*8,g.data(),h.data()+s*8*A);
        for(int lane=0;lane<W;++lane) {
            int species=(lane+trial)%3;adjoints[lane]=h.data()+species*8*A;
            positions[lane]=xyz[lane];ids[lane]=W-1-lane;
            double r[]={.2+lane*.05,-.7+trial*.01,trial%4 ? 1.1 : 0.0};
            if(trial%7==0)r[0]=0;
            for(double &value:r)value*=trial%3==0 ? 0.125 : 3.2;
            norm[lane]=std::sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
            inverse[1+lane]=1/norm[lane];
            for(int a=0;a<3;++a){direction[1+a*W+lane]=r[a]*inverse[1+lane];xyz[ids[lane]][a]=center[a]+r[a];}
            block[1+L::inverse*W+lane]=inverse[1+lane];
            for(int k=0;k<8;++k){basis[1+k*W+lane]=std::sin(.31*k+.04*trial+.02*lane);basis_d[1+k*W+lane]=std::cos(.13*k+.07*trial-.03*lane);}
            double v[M]={},d[M]={},dp[D];Coord cp[D+1];dp[0]=1;cp[0]={0,0,0};cp[1]={1,1,1};
            for(int mu=0;mu<M;++mu)for(int k=0;k<8;++k){v[mu]+=coeff[(species*M+mu)*8+k]*basis[1+k*W+lane];d[mu]+=coeff[(species*M+mu)*8+k]*basis_d[1+k*W+lane];}
            for(int mu=0;mu<M;++mu){values[1+mu*W+lane]=v[mu];derivatives[1+mu*W+lane]=d[mu];
                block[1+mu*W+lane]=v[mu];block[1+(M+mu)*W+lane]=d[mu];aos[1+lane*2*M+mu]=v[mu];aos[1+lane*2*M+M+mu]=d[mu];}
            for(int k=1;k<D;++k){dp[k]=dp[k-1]*inverse[1+lane];cp[k+1]={cp[k].x*r[0],cp[k].y*r[1],cp[k].z*r[2]};}
            double moments[B]={},jac[3*B]={};MLIPOptLab::evaluate(v,d,dp,cp,r,inverse[1+lane],moments,jac);
            for(int a=0;a<3;++a){double sum=0;for(int i=0;i<B;++i)sum+=g[i]*jac[a*B+i];reference[a*W+lane]=sum;}
        }
        for(int mode=0;mode<8;++mode) {
            if(mode==0)MLIPOptLab::contract_angular<W,false>(values.data()+1,derivatives.data()+1,direction.data()+1,inverse.data()+1,g.data(),out+1);
            if(mode==1)MLIPOptLab::contract_angular<W,true>(values.data()+1,derivatives.data()+1,direction.data()+1,inverse.data()+1,g.data(),out+1);
            if(mode==2)MLIPOptLab::contract_precontracted<W,false>(basis.data()+1,basis_d.data()+1,direction.data()+1,inverse.data()+1,adjoints,out+1);
            if(mode==3)MLIPOptLab::contract_precontracted<W,true>(basis.data()+1,basis_d.data()+1,direction.data()+1,inverse.data()+1,adjoints,out+1);
            if(mode==4)MLIPOptLab::contract_angular_shared<W,false>(block.data()+1,positions,ids,center,g.data(),out+1);
            if(mode==5)MLIPOptLab::contract_angular_shared<W,true>(block.data()+1,positions,ids,center,g.data(),out+1);
            if(mode==6)MLIPOptLab::contract_angular_neighbors<W,false>(aos.data()+1,M,inverse.data()+1,positions,ids,center,g.data(),out+1);
            if(mode==7)MLIPOptLab::contract_angular_neighbors<W,true>(aos.data()+1,M,inverse.data()+1,positions,ids,center,g.data(),out+1);
            for(int i=0;i<3*W;++i)if(!std::isfinite(out[1+i])||std::fabs(out[1+i]-reference[i])>3e-12*(1+std::fabs(reference[i]))) {
                std::cerr<<W<<" "<<trial<<" "<<mode<<" "<<i<<" "<<out[1+i]<<" "<<reference[i]<<"\n";return 1;
            }
        }
    }
    return 0;
}
int main(){return check<1>()||check<2>()||check<4>()||check<8>();}
"""


class AngularContractionTests(unittest.TestCase):
    def compile_check(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "kernel.h").write_text(generate(rows, "fixture", True, False, True, True))
            (path / "main.cpp").write_text(DRIVER)
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-fopenmp-simd",
                    "-I",
                    str(Path(__file__).resolve().parents[2] / "opt"),
                    *shlex.split(os.environ.get("MTP_ANGULAR_TEST_FLAGS", "")),
                    str(path / "main.cpp"),
                    "-o",
                    str(path / "test"),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run([str(path / "test")], check=True)

    def test_sparse_high_degree_and_duplicates(self):
        self.compile_check([(0, 0, 0, 0), (1, 1, 0, 0), (1, 0, 1, 2), (2, 2, 2, 1), (0, 0, 0, 0)])

    def test_dense_cubic_channels(self):
        self.compile_check(
            [
                (mu, x, y, z)
                for mu in range(6)
                for x in range(4)
                for y in range(4 - x)
                for z in range(4 - x - y)
            ]
        )


if __name__ == "__main__":
    unittest.main()
