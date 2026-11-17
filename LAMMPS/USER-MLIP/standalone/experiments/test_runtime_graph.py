#!/usr/bin/env python3
"""Check runtime packing, contiguous vector execution, and alias semantics."""

import subprocess
import tempfile
import unittest
from pathlib import Path

DRIVER = r"""
#include "mtp_graph_cpu.h"
#include <algorithm>
#include <cmath>
#include <iostream>
struct Input { int l1, l2, c, id; };
struct Group { int begin, end, id; bool assign; };
using namespace MLIPOptGraphCPU;
template <class Real, int W> int check() {
    // Forward references and output aliasing left, right, and both operands.
    Input in[] = {{0,0,1,2},{0,1,2,2},{2,0,-3,3},{4,1,1,5},
                  {0,1,1,4},{4,2,1,4},{2,4,1,4},{4,4,1,4}};
    Group groups[] = {{0,2,2,true},{2,3,3,true},{3,4,5,true},{4,8,4,false}};
    std::vector<Rule> rules;
    if (!pack(in,8,8,rules)) return 1;
    for (int trial=0; trial<50; ++trial) {
        // Deliberately offset storage: no vector-alignment assumption is permitted.
        std::vector<Real> a(8*W+1), b(8*W+1), ga(8*W+1), gb(8*W+1);
        Real *ref=a.data()+1, *got=b.data()+1, *adj=ga.data()+1, *expected=gb.data()+1;
        for (int lane=0; lane<W; ++lane) {
            ref[lane]=got[lane]=Real(0.4 + 0.001*trial + 0.01*lane);
            ref[W+lane]=got[W+lane]=Real(-0.3 + 0.001*trial + 0.02*lane);
        }
        for (int i=0; i<8*W; ++i) adj[i]=expected[i]=Real(0.01*(i+1));
        for (auto r:in) for (int lane=0; lane<W; ++lane)
            ref[r.id*W+lane] += r.c * ref[r.l1*W+lane] * ref[r.l2*W+lane];
        forward<Real,W>(rules.data(), groups, 4, got);
        for (int i=0; i<8*W; ++i) if (ref[i]!=got[i]) return 2;
        for (int i=7; i>=0; --i) {
            auto r=in[i];
            for (int lane=0; lane<W; ++lane)
                expected[r.l2*W+lane] += expected[r.id*W+lane]*r.c*ref[r.l1*W+lane];
            for (int lane=0; lane<W; ++lane)
                expected[r.l1*W+lane] += expected[r.id*W+lane]*r.c*ref[r.l2*W+lane];
        }
        reverse<Real,W>(rules.data(), 8, got, adj);
        for (int i=0; i<8*W; ++i) if (adj[i]!=expected[i]) return 3;
    }
    return 0;
}
int main() {
    Input r{0,1,-32768,65535}; std::vector<Rule> rules;
    if (!pack(&r,1,65536,rules) || rules[0].coefficient!=-32768) return 4;
    r.c=32768; if (pack(&r,1,65536,rules) || !rules.empty()) return 5;
    r.c=1; r.l1=-1; if (pack(&r,1,65536,rules)) return 6;
    r.l1=0; if (pack(&r,1,65535,rules) || pack(&r,1,65537,rules)) return 7;
    if (pack<Input>(nullptr,1,8,rules) || !pack<Input>(nullptr,0,8,rules)) return 8;
    forward<double,4,Group>(nullptr,nullptr,0,nullptr);
    reverse<double,4>(nullptr,0,nullptr,nullptr);
    return check<double,2>() || check<double,4>() || check<double,8>() || check<double,16>() ||
           check<float,2>() || check<float,4>() || check<float,8>() || check<float,16>();
}
"""


FORCE_DRIVER = r"""
#include "mtp_graph_cpu.h"
#include <algorithm>
struct Input { int l1, l2, c, id; };
struct Group { int begin, end, id; bool assign; };
using namespace MLIPOptGraphCPU;
template <class Real, int W> int check() {
    Input in[]={{0,0,2,3},{0,1,1,2},{2,1,-3,3},{5,0,2,4},
                {0,1,1,5},{5,5,1,5},{2,5,1,6},{1,0,1,8},{0,0,1,7}};
    Group groups[]={{0,1,3,true},{1,2,2,true},{2,3,3,false},{3,4,4,true},
                    {4,6,5,false},{6,7,6,true},{7,8,8,true},{8,9,7,true}};
    int zeros[]={0,1,5,9};
    int mapping[]={0,2,3,4,6,7,3,9};
    double coeff[]={0.1,-0.2,0.3,0.4,-0.1,0.2,-0.5,0.1};
    std::vector<Rule> rules;
    if (!pack(in,9,10,rules)) return 1;
    auto terminal=terminals(in,9,2,10);
    if (terminal[0] || terminal[1] || terminal[2] || terminal[5]) return 2;
    ForcePlan plan;
    plan.build(rules,groups,8,terminal,zeros,4,mapping,coeff,8);
    if (plan.active_count!=4 || plan.groups.size()!=2 || plan.rules.size()!=9) return 3;
    for (int trial=0; trial<50; ++trial) {
        std::vector<Real> full(10*W+1), skipped(10*W+1), compact(4*W+1);
        std::vector<Real> g(10*W+1), gs(10*W+1), gc(4*W+1);
        Real *a=full.data()+1, *b=skipped.data()+1, *c=compact.data()+1;
        Real *ga=g.data()+1, *gb=gs.data()+1, *gg=gc.data()+1;
        for (int i=0; i<2*W; ++i) a[i]=b[i]=c[i]=Real(0.1+0.001*(i+trial));
        forward<Real,W>(rules.data(),groups,8,a);
        forward<Real,W>(rules.data(),groups,8,b,terminal.data());
        forward<Real,W>(plan.rules.data(),plan.groups.data(),plan.groups.size(),c);
        for (int i=0,j=0; i<10; ++i) if (!terminal[i]) {
            for (int lane=0; lane<W; ++lane)
                if (a[i*W+lane]!=b[i*W+lane] || a[i*W+lane]!=c[j*W+lane]) return 4;
            ++j;
        }
        for (int i=0; i<8; ++i) for (int lane=0; lane<W; ++lane)
            ga[mapping[i]*W+lane]=gb[mapping[i]*W+lane]=Real(coeff[i]);
        for (auto seed:plan.seeds) for (int lane=0; lane<W; ++lane)
            gg[seed.id*W+lane]=Real(seed.coefficient);
        reverse<Real,W>(rules.data(),9,a,ga);
        reverse<Real,W>(rules.data(),9,b,gb);
        reverse_force<Real,W>(plan,c,gg);
        for (int i=0,j=0; i<10; ++i) if (!terminal[i]) {
            for (int lane=0; lane<W; ++lane)
                if (ga[i*W+lane]!=gb[i*W+lane] || ga[i*W+lane]!=gg[j*W+lane]) return 5;
            ++j;
        }
    }
    // Rebuilding a plan must discard the previous model's rule and seed storage.
    std::vector<Rule> empty;
    std::vector<unsigned char> no_terminals(2,0);
    plan.build(empty,static_cast<Group*>(nullptr),0,no_terminals,nullptr,0,nullptr,nullptr,0);
    if (plan.active_count!=2 || !plan.rules.empty() || !plan.seeds.empty() ||
        !plan.groups.empty() || !plan.terminal_seeds.empty()) return 6;
    return 0;
}
int main() {
    return check<double,2>() || check<double,4>() || check<double,8>() || check<double,16>() ||
           check<float,2>() || check<float,4>() || check<float,8>() || check<float,16>();
}
"""


PROJECTION_DRIVER = r"""
#include "mtp_graph_reverse_plan.h"
#include <algorithm>
#include <cmath>
using namespace MLIPOptGraphCPU;
struct Group { int begin,end,id; bool assign; };
template<class Real,int W> int check_projection() {
    std::vector<Rule> rules={{0,1,2,2},{1,1,-1,2},{2,0,1,3},{1,2,3,4},
                            {0,1,1,5},{1,0,1,5},{0,0,1,0}};
    Group groups[]={{0,2,2,true},{2,3,3,true},{3,4,4,true},
                    {4,5,5,true},{5,6,5,false},{6,7,0,false}};
    ProjectionPlan plan;plan.build(rules,groups,6,2,7);
    if(plan.skip[0] || plan.skip[1] || plan.skip[2] || plan.skip[3] ||
       !plan.skip[4] || plan.skip[5] || plan.skip[6]) return 1;
    // Exclude the final input mutation: lazy terminal evaluation is only safe
    // when its inputs are not modified after it. The plan must detect this below.
    if(plan.group_for_moment[3]>=0) return 2;
    return 0;
}
template<int W> int check_mixed() {
    std::vector<Rule> rules={{0,1,2,2},{2,0,-1,3},{3,1,2,1},{1,1,-2,1}};
    ReversePlan plan;plan.build(rules,1,16);
    std::vector<float> values(4*W+1);std::vector<double> exact(4*W+1),a(4*W+1),b(4*W+1);
    for(int i=0;i<4*W;++i) {values[i+1]=.1f+.003f*i;exact[i+1]=values[i+1];a[i+1]=b[i+1]=.01*i;}
    reverse_planned<double,W,0,float>(plan,rules.data(),values.data()+1,a.data()+1);
    reverse_planned<double,W>(plan,rules.data(),exact.data()+1,b.data()+1);
    for(int i=0;i<4*W;++i) if(a[i+1]!=b[i+1]) return 3;
    return 0;
}
template<class Real,int W> int check_fused() {
    std::vector<Rule> rules={{0,1,2,2},{1,1,-1,2},{2,0,1,3},{1,2,3,3},{1,2,3,4}};
    Group groups[]={{0,2,2,true},{2,4,3,true},{4,5,4,true}};
    ProjectionPlan plan;plan.build(rules,groups,3,2,5);
    std::vector<Real> original(5*W+1),fused(5*W+1),leaf(W+1);
    for(int i=0;i<2*W;++i) original[i+1]=fused[i+1]=Real(.3+.001*i);
    forward<Real,W>(rules.data(),groups,3,original.data()+1);
    forward<Real,W>(rules.data(),groups,3,fused.data()+1,plan.skip.data());
    for(int id=2;id<5;++id) {
        const Real *value=fused.data()+1+id*W;
        if(plan.group_for_moment[id]>=0) {
            project_terminal<Real,W>(rules.data(),groups[plan.group_for_moment[id]],fused.data()+1,leaf.data()+1);
            value=leaf.data()+1;
        }
        for(int k=0;k<W;++k) if(value[k]!=original[1+id*W+k]) return 4;
    }
    return 0;
}
int main() {
    ProjectionPlan empty;empty.build<Group>({},nullptr,0,0,0);
    return check_projection<double,4>() || check_mixed<2>() || check_mixed<4>() || check_mixed<8>() || check_mixed<16>() ||
      check_fused<float,2>() || check_fused<float,4>() || check_fused<float,8>() || check_fused<float,16>() ||
      check_fused<double,2>() || check_fused<double,4>() || check_fused<double,8>() || check_fused<double,16>();
}
"""


class RuntimeGraphTest(unittest.TestCase):
    def test_projection_and_mixed_adjoint(self):
        self.compile_check(["-DMTP_OPT_LAB_TERMINAL_PROJECTION"], PROJECTION_DRIVER)

    def test_compiled_kernels(self):
        self.compile_check([])

    def test_paired_reverse(self):
        self.compile_check(["-DMTP_OPT_LAB_GRAPH_REVERSE_PAIR"])

    def test_force_only_plan(self):
        self.compile_check(["-DMTP_OPT_LAB_GRAPH_LEAF_SKIP"], FORCE_DRIVER)

    def compile_check(self, flags, driver=DRIVER):
        include = Path(__file__).resolve().parents[2] / "opt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "main.cpp").write_text(driver)
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-ffp-contract=off",
                    "-DMTP_OPT_LAB_GRAPH_VECTOR",
                    *flags,
                    "-I",
                    str(include),
                    "main.cpp",
                    "-o",
                    "check",
                ],
                cwd=path,
                check=True,
                capture_output=True,
            )
            subprocess.run([str(path / "check")], check=True)


if __name__ == "__main__":
    unittest.main()
