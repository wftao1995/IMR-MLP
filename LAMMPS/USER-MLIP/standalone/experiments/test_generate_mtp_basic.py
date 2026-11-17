#!/usr/bin/env python3
"""Numerical and model-mismatch checks for the optional generated CPU kernel."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from generate_mtp_basic import basic_indices, generate

MODEL = """MTP
radial_funcs_count = 3
alpha_index_basic_count = 5
alpha_index_basic = {{0, 0, 0, 0}, {1, 1, 0, 0},
                     {1, 0, 1, 2}, {2, 2, 2, 1}, {0, 0, 0, 0}}
"""

DRIVER = r"""
#include <algorithm>
#include <cmath>
#include <iostream>
#include "kernel.h"
struct Basic { int mu, b1, b2, b3; };
struct Coord { double x, y, z; };
int main()
{
    Basic b[] = {{0,0,0,0},{1,1,0,0},{1,0,1,2},{2,2,2,1},{0,0,0,0}};
    if (!MLIPOptLab::matches(b, 5) || MLIPOptLab::matches(b, 4)) return 1;
    b[2].b2++;
    if (MLIPOptLab::matches(b, 5)) return 2;
    b[2].b2--;
    for (int trial = 0; trial < 200; ++trial)
    {
        double r[] = {0.4 + trial * 0.001, -0.7 + trial * 0.002, 1.1};
        double inverse = 1.0 / std::sqrt(r[0]*r[0] + r[1]*r[1] + r[2]*r[2]);
        double dp[7] = {1.0};
        Coord cp[8] = {};
        cp[1] = {1.0, 1.0, 1.0};
        for (int k = 1; k < 7; ++k)
        {
            dp[k] = dp[k-1] * inverse;
            cp[k+1] = {cp[k].x*r[0], cp[k].y*r[1], cp[k].z*r[2]};
        }
        double v[] = {0.7 + trial * 0.001, -0.2, 1.3};
        double d[] = {-0.4, 0.8, 0.25};
        double ref[5] = {0.2, -0.1, 0.3, -0.4, 0.1};
        double actual[5]; std::copy(ref, ref + 5, actual);
        double rj[15] = {}, aj[15] = {};
        for (int i = 0; i < 5; ++i)
        {
            int k = b[i].b1 + b[i].b2 + b[i].b3;
            double val = v[b[i].mu], der = d[b[i].mu];
            val *= dp[k]; der = der * dp[k] - k * val * inverse;
            double x = cp[b[i].b1+1].x, y = cp[b[i].b2+1].y, z = cp[b[i].b3+1].z;
            double mult = x * y * z;
            ref[i] += val * mult;
            mult *= der * inverse;
            rj[i] = mult*r[0] + b[i].b1*val*cp[b[i].b1].x*y*z;
            rj[5+i] = mult*r[1] + b[i].b2*val*cp[b[i].b2].y*x*z;
            rj[10+i] = mult*r[2] + b[i].b3*val*cp[b[i].b3].z*x*y;
        }
        double direct[5]; std::copy(actual, actual + 5, direct);
        MLIPOptLab::forward(v, dp, cp, direct);
        double grad[5] = {0.4, -1.2, 0.01, 2.1, -0.3};
        double got[3], expected[3] = {};
        for (int axis = 0; axis < 3; ++axis)
            for (int i = 0; i < 5; ++i) expected[axis] += grad[i] * rj[axis * 5 + i];
        MLIPOptLab::contract(v, d, dp, cp, r, inverse, grad, got);
#ifdef MTP_LAB_SEPARABLE_KERNEL
        double separated[3];
        MLIPOptLab::contract_separable(v, d, dp, cp, r, inverse, grad, separated);
        for (int axis = 0; axis < 3; ++axis)
            if (std::fabs(expected[axis] - separated[axis]) > 1e-12 * (1.0 + std::fabs(expected[axis]))) return 7;
#endif
        for (int i = 0; i < 5; ++i)
            if (std::fabs(ref[i] - direct[i]) > 1e-12 * (1.0 + std::fabs(ref[i]))) return 5;
        for (int axis = 0; axis < 3; ++axis)
            if (std::fabs(expected[axis] - got[axis]) > 1e-12 * (1.0 + std::fabs(expected[axis]))) return 6;
        MLIPOptLab::evaluate(v, d, dp, cp, r, inverse, actual, aj);
        for (int i = 0; i < 5; ++i)
            if (std::fabs(ref[i] - actual[i]) > 1e-12 * (1.0 + std::fabs(ref[i]))) return 3;
        for (int i = 0; i < 15; ++i)
            if (std::fabs(rj[i] - aj[i]) > 1e-12 * (1.0 + std::fabs(rj[i]))) return 4;
    }
}
"""

NEIGHBOR_DRIVER = r"""
#include <cmath>
#include "kernel.h"
struct Coord { double x,y,z; };
template<int W, class Real> int check() {
    // Offset all cache inputs, and permute neighbor IDs independently of cache order.
    double radial[6*W+1], dp[6*W+1], inv[W+1], out[3*W+1], pos[W][3];
    Coord cp[7*W+1]; double *positions[W]; int neighbors[W];
    const double center[]={0.7,-0.1,0.3}, grad[]={0.4,-1.2,0.01,2.1,-0.3};
    for(int trial=0;trial<30;++trial) {
        for(int j=0;j<W;++j) positions[j]=pos[j];
        for(int lane=0;lane<W;++lane) {
            neighbors[lane]=W-1-lane;
            double r[]={0.4+0.03*lane+0.001*trial,-0.7+0.02*lane,1.1+0.01*trial};
            for(int a=0;a<3;++a) pos[neighbors[lane]][a]=center[a]+r[a];
            inv[1+lane]=1/std::sqrt(r[0]*r[0]+r[1]*r[1]+r[2]*r[2]);
            auto *d=dp+1+6*lane; auto *c=cp+1+7*lane;
            d[0]=1;c[0]={0,0,0};c[1]={1,1,1};
            for(int k=1;k<6;++k) {
                d[k]=d[k-1]*inv[1+lane];
                c[k+1]={c[k].x*r[0],c[k].y*r[1],c[k].z*r[2]};
            }
            for(int k=0;k<6;++k) radial[1+6*lane+k]=0.07*(k+1)-0.02*lane+0.001*trial;
        }
        MLIPOptLab::contract_neighbors<W,Real>(radial+1,3,dp+1,6,cp+1,inv+1,positions,neighbors,center,grad,out+1);
        for(int lane=0;lane<W;++lane) {
            double r[3], moments[5]={},jac[15]={};
            for(int a=0;a<3;++a) r[a]=pos[neighbors[lane]][a]-center[a];
            auto *v=radial+1+6*lane;
            MLIPOptLab::evaluate(v,v+3,dp+1+6*lane,cp+1+7*lane,r,inv[1+lane],moments,jac);
            for(int a=0;a<3;++a) {
                double expected=0;
                for(int i=0;i<5;++i) expected+=grad[i]*jac[a*5+i];
                const double tolerance=sizeof(Real)==4 ? 2e-6 : 1e-12;
                if(!std::isfinite(out[1+a*W+lane]) ||
                   std::fabs(out[1+a*W+lane]-expected)>tolerance*(1+std::fabs(expected))) return 1;
            }
        }
    }
    return 0;
}
int main() {
    return check<2,double>() || check<4,double>() || check<8,double>() ||
           check<2,float>() || check<4,float>() || check<8,float>();
}
"""


FORWARD_DRIVER = r"""
#include <cmath>
#include <algorithm>
#include <iostream>
#include "mtp_neighbor_cpu.h"
#include "kernel.h"
struct Coord { double x,y,z; };
struct Basis { double min_dist,max_dist,inverse_range,scaling; };
template<int W, int Kernel=0> int check() {
    constexpr int M=MLIPOptLab::neighbor_radial_count,D=MLIPOptLab::neighbor_degree_count;
    using L=MLIPOptNeighborCPU::Layout<M,D>;
    const double grad[]={0.4,-1.2,0.01,2.1,-0.3};
    for(int trial=0;trial<40;++trial) {
        double storage[L::fields*W+1], out[3*W+1], r[3*W], radii[W], coeff[W][M*8];
        double packed[W][8*((M+7)/8*8)];
        double *block=storage+1, moment[5]={}, expected_moment[5]={};
        Basis basis[W]; const Basis *bases[W]; const double *coeffs[W];
        double xyz[W][3],*positions[W], center[]={.1,-.3,.7}; int neighbors[W];
        for(int lane=0;lane<W;++lane) {
            double rv[]={.3+.07*lane,-.6+.001*trial,1.3+.02*lane};
            radii[lane]=std::sqrt(rv[0]*rv[0]+rv[1]*rv[1]+rv[2]*rv[2]);
            basis[lane]={.5+.01*lane,4.2+.03*lane,0,.01};
            if(trial==39) basis[lane].max_dist=std::nextafter(radii[lane],10.0);
            if(trial%2) basis[lane].inverse_range=1/(basis[lane].max_dist-basis[lane].min_dist);
            bases[lane]=&basis[lane];coeffs[lane]=coeff[lane];neighbors[lane]=W-1-lane;
            for(int a=0;a<3;++a){r[a*W+lane]=rv[a];xyz[neighbors[lane]][a]=center[a]+rv[a];}
            for(int k=0;k<M*8;++k)coeff[lane][k]=.03*(k+1)-.02*lane;
            if constexpr(Kernel>0){MLIPOptNeighborCPU::pack_radial<Kernel>(coeff[lane],M,packed[lane]);coeffs[lane]=packed[lane];}
        }
        for(int lane=0;lane<W;++lane)positions[lane]=xyz[lane];
        MLIPOptNeighborCPU::evaluate<W,M,D,Kernel>(bases,coeffs,r,radii,block);
        MLIPOptLab::forward_block<W>(block,moment);
        double partial[5*W], accumulated[5]={};
        MLIPOptLab::forward_accumulate<W,true>(block,partial);
        for(int repeat=1;repeat<7;++repeat)MLIPOptLab::forward_accumulate<W,false>(block,partial);
        MLIPOptLab::forward_finish<W>(partial,accumulated);
        for(int i=0;i<5;++i)if(!std::isfinite(accumulated[i]) || std::fabs(accumulated[i]-7*moment[i])>1e-11*(1+std::fabs(7*moment[i])))return 6;
        MLIPOptLab::contract_shared<W>(block,positions,neighbors,center,grad,out+1);
        for(int lane=0;lane<W;++lane) {
            const auto& b=basis[lane];const double q=1/(b.max_dist-b.min_dist);
            const double x=(2*radii[lane]-b.min_dist-b.max_dist)*q, dx=2*q;
            const double delta=radii[lane]-b.max_dist,fc=delta*delta,dfc=2*delta;
            double p[8]={1,x},pd[8]={0,dx}, v[M]={},d[M]={};
            for(int k=2;k<8;++k){p[k]=2*x*p[k-1]-p[k-2];pd[k]=2*dx*p[k-1]+2*x*pd[k-1]-pd[k-2];}
            for(int mu=0;mu<M;++mu)for(int k=0;k<8;++k){
                v[mu]+=coeff[lane][mu*8+k]*(b.scaling*fc*p[k]);
                d[mu]+=coeff[lane][mu*8+k]*(b.scaling*(dfc*p[k]+fc*pd[k]));
            }
            for(int mu=0;mu<M;++mu) {
                if(std::fabs(v[mu]-block[mu*W+lane])>1e-12*(1+std::fabs(v[mu])))return 1;
                if(std::fabs(d[mu]-block[(M+mu)*W+lane])>1e-12*(1+std::fabs(d[mu])))return 2;
            }
            const double rv[]={r[lane],r[W+lane],r[2*W+lane]};
            double dp[D], inv=1/radii[lane];Coord cp[D+1]; dp[0]=1;cp[0]={0,0,0};cp[1]={1,1,1};
            for(int k=1;k<D;++k){dp[k]=dp[k-1]*inv;cp[k+1]={cp[k].x*rv[0],cp[k].y*rv[1],cp[k].z*rv[2]};}
            double m[5]={},jac[15]={};
            MLIPOptLab::evaluate(v,d,dp,cp,rv,inv,m,jac);
            for(int i=0;i<5;++i) expected_moment[i]+=m[i];
            for(int a=0;a<3;++a){double expected=0;for(int i=0;i<5;++i)expected+=grad[i]*jac[a*5+i];
                if(!std::isfinite(out[1+a*W+lane]) || std::fabs(expected-out[1+a*W+lane])>1e-11*(1+std::fabs(expected)))return 3;}
        }
        for(int i=0;i<5;++i)if(std::fabs(moment[i]-expected_moment[i])>1e-11*(1+std::fabs(expected_moment[i])))return 4;
        // Layout crossing checks independent of forward/reverse widths and unaligned base.
        double cache[L::fields*16+1];
        for(int n=0;n<13;++n)for(int f=0;f<L::fields;++f)cache[1+L::template offset<4>(n,f)]=1000*n+f;
        for(int n=0;n<13;++n)for(int f=0;f<L::fields;++f)if(cache[1+L::template offset<4>(n,f)]!=1000*n+f)return 5;
    }
    return 0;
}
int main(){int a=check<1>()||check<1,1>()||check<1,2>(),
    b=check<2>()||check<2,1>()||check<2,2>(),
    c=check<4>()||check<4,1>()||check<4,2>(),
    d=check<8>()||check<8,1>()||check<8,2>();
    if(a||b||c||d)std::cerr<<a<<' '<<b<<' '<<c<<' '<<d<<'\n';return a||b||c||d;}
"""


class GeneratedBasicTest(unittest.TestCase):
    def test_forward_and_shared_tiles(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "kernel.h").write_text(generate(basic_indices(MODEL), "test", direct_separable=True))
            (path / "main.cpp").write_text(FORWARD_DRIVER)
            include = Path(__file__).resolve().parents[2] / "opt"
            subprocess.run(["c++", "-std=c++17", "-O3", "-fopenmp-simd", "-ffp-contract=off",
                            "-I", str(include), "main.cpp", "-o", "check"], cwd=path, check=True)
            subprocess.run([str(path / "check")], check=True)

    def test_separable_and_neighbor_kernels(self):
        rows = basic_indices(MODEL)
        for driver in (DRIVER, NEIGHBOR_DRIVER):
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / "kernel.h").write_text(generate(rows, "test", direct_separable=True))
                (path / "main.cpp").write_text(driver)
                subprocess.run(
                    [
                        "c++",
                        "-std=c++17",
                        "-O3",
                        "-fopenmp-simd",
                        "-ffp-contract=off",
                        "main.cpp",
                        "-o",
                        "check",
                    ],
                    cwd=path,
                    check=True,
                )
                subprocess.run([str(path / "check")], check=True)

    def test_input_validation(self):
        rows = basic_indices(MODEL)
        self.assertEqual(len(rows), 5)
        with self.assertRaises(ValueError):
            basic_indices(
                MODEL.replace("alpha_index_basic_count = 5", "alpha_index_basic_count = 6")
            )
        with self.assertRaises(ValueError):
            basic_indices(MODEL.replace("{2, 2, 2, 1}", "{9, 2, 2, 1}"))
        with self.assertRaises(ValueError):
            basic_indices(MODEL.replace("{1, 1, 0, 0}", "{1, -1, 0, 0}"))

    def test_compiled_kernel_and_mismatch(self):
        rows = basic_indices(MODEL)
        configurations = (
            (False, False, False), (True, False, False), (False, True, False),
            (True, True, False), (False, False, True), (True, True, True),
        )
        for share, hoist, grouped in configurations:
            with self.subTest(
                share_radial=share, direct_hoist=hoist, direct_grouped=grouped
            ), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                (path / "kernel.h").write_text(generate(rows, "test", share, hoist, grouped))
                (path / "main.cpp").write_text(DRIVER)
                subprocess.run(
                    ["c++", "-std=c++17", "-O3", "-ffp-contract=off", "main.cpp", "-o", "check"],
                    cwd=path,
                    check=True,
                )
                subprocess.run([str(path / "check")], check=True)


if __name__ == "__main__":
    unittest.main()
