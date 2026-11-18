#!/usr/bin/env python3
"""Check scheduled reverse execution against ordered full and compact graphs."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_runtime_graph import DRIVER, FORCE_DRIVER

RANDOM_DRIVER = r"""
#include "mtp_graph_reverse_plan.h"
#include <cstdlib>
#include <random>
using namespace MLIPOptGraphCPU;
template<class Real,int W> int check() {
    std::mt19937 rng(37621);
    for (int trial=0; trial<20; ++trial) {
        std::vector<Rule> rules;
        for (int g=0; g<40; ++g) {
            int out=rng()%32, left=rng()%32, right=rng()%32;
            for (int j=0; j<1+g%13; ++j) {
                if (g%3==0) {left=rng()%32;right=rng()%32;}
                if (g%3==1) {out=rng()%32;right=rng()%32;}
                if (g%3==2) {out=rng()%32;left=rng()%32;}
                rules.push_back({(uint16_t)left,(uint16_t)right,
                                 (int16_t)(int(rng()%5)-2),(uint16_t)out});
            }
        }
        std::vector<Real> values(32*W+1), initial(32*W+1);
        for (int j=0;j<32*W+1;++j) {
            values[j]=Real(int(rng()%100)-50)/Real(100);
            initial[j]=Real(int(rng()%100)-50)/Real(100);
        }
        auto expected=initial;
        reverse<Real,W>(rules.data(),rules.size(),values.data()+1,expected.data()+1);
        for (int mode:{1,2}) for (int limit:{2,4,8,16}) {
            ReversePlan plan;plan.build(rules,mode,limit);
            int end=rules.size();
            for (auto b:plan.blocks) {
                if(b.end!=end || b.begin>=b.end || b.end-b.begin>limit) return 1;
                end=b.begin;
            }
            if(end!=0) return 2;
            auto got=initial;
            reverse_planned<Real,W>(plan,rules.data(),values.data()+1,got.data()+1);
            if(got!=expected) return 3;
            plan.build({},mode,limit);
            if(!plan.blocks.empty() || plan.output_reuses || plan.input_reuses || plan.fallback_rules) return 4;
            reverse_planned<Real,W>(plan,nullptr,nullptr,nullptr);
        }
    }
    return 0;
}
int main() {
    return check<double,2>() || check<double,4>() || check<double,8>() || check<double,16>() ||
           check<float,2>() || check<float,4>() || check<float,8>() || check<float,16>();
}
"""


def scheduled(driver, force):
    driver = driver.replace('"mtp_graph_cpu.h"', '"mtp_graph_reverse_plan.h"')
    driver = "int mode=1,limit=2;\n" + driver.replace("int main()", "int check_all()")
    if force:
        driver = driver.replace(
            "reverse_force<Real,W>(plan,c,gg);",
            "ReversePlan schedule;schedule.build(plan.rules,mode,limit,plan.active_count);"
            "reverse_planned<Real,W>(schedule,plan.rules.data(),c,gg,&plan);",
        )
    else:
        driver = driver.replace(
            "reverse<Real,W>(rules.data(), 8, got, adj);",
            "ReversePlan schedule;schedule.build(rules,mode,limit);"
            "reverse_planned<Real,W>(schedule,rules.data(),got,adj);",
        )
    return (
        driver
        + "\nint main(){for(mode=1;mode<=2;++mode) for(limit=2;limit<=16;limit*=2) if(int r=check_all()) return r;return 0;}\n"
    )


FIXED_DRIVER = r"""
#include "mtp_graph_reverse_plan.h"
using namespace MLIPOptGraphCPU;
template<int W> int check() {
    std::vector<Rule> rules = {{0,2,1,16},{1,3,1,16},{2,4,1,16},
                               {0,0,1,17},{2,2,1,17},{9,5,1,17}};
    for (int i=0; i<9; ++i) rules.push_back({uint16_t(i),uint16_t(9-i),1,18});
    // Ordinary coefficients, an output alias, and a dependent read.
    rules.insert(rules.end(),{{16,17,1,19},{17,17,2,19},{18,18,1,19},{19,4,2,19}});
    ReversePlan plan;
    plan.build(rules,3,16);
    if (plan.fixed_rules!=15) return 1;
    int kinds[3]={};
    for (const auto &b:plan.blocks) {
        if (b.kind==ReversePlan::contiguous_unit3) ++kinds[0];
        if (b.kind==ReversePlan::unit3) ++kinds[1];
        if (b.kind==ReversePlan::unit9) ++kinds[2];
    }
    if(kinds[0]!=1 || kinds[1]!=1 || kinds[2]!=1) return 2;
    std::vector<double> values(20*W+1), grad(20*W+1);
    for (int i=1;i<=20*W;++i) { values[i]=(i%19-9)*0.13; grad[i]=(i%17-8)*0.07; }
    auto expected=grad;
    reverse<double,W>(rules.data(),rules.size(),values.data()+1,expected.data()+1);
    reverse_planned<double,W>(plan,rules.data(),values.data()+1,grad.data()+1);
    if(grad!=expected) return 3;
    plan.build(rules,3,16,16);
    if(plan.fixed_rules!=0) return 4;
    return 0;
}
int main(){return check<2>() || check<4>() || check<8>() || check<16>();}
"""


COLUMN_DRIVER = r"""
#include "mtp_graph_reverse_plan.h"
using namespace MLIPOptGraphCPU;

template<int W, int Mode> int check(int groups, bool terminal) {
    ForcePlan force;
    force.active_count = terminal ? 24 : 32;
    force.terminal_seeds = { .15, -.82, .02, 1.3 };
    std::vector<Rule> rules;
    for (int g=0; g<groups; ++g)
        for (int j=0; j<3; ++j)
            rules.push_back({uint16_t(j == 1 ? 5 : 8 + 3*g+j), uint16_t(j),
                             int16_t((g*3+j)%5-2), uint16_t(24+g)});
    ReversePlan old, plan;
    old.build(rules,1,16,force.active_count);
    plan.build(rules,3+Mode,16,force.active_count);
    if (plan.column_rules != groups*3 || plan.column_reuses != (groups-1)*3 ||
        plan.blocks.size() != 1 || plan.blocks[0].id != groups) return 1;

    std::vector<double> values(force.active_count*W+1), got(values.size());
    for (size_t i=0;i<values.size();++i) {
        values[i]=(int(i%19)-9)*.31;
        got[i]=(int(i%7)-4)*.27;
    }
    auto ref=got;
    reverse_planned<double,W>(old,rules.data(),values.data()+1,ref.data()+1,&force);
    reverse_planned<double,W,0,double,Mode>(plan,rules.data(),values.data()+1,got.data()+1,&force);
    if (got!=ref) return 2;

    // The full graph must keep the ordinary plan, including linear energy steps.
    plan.build(rules,3+Mode,16);
    if (plan.column_rules || plan.column_reuses || plan.blocks.size()!=size_t(groups)) return 3;
    return 0;
}

template<int W> int widths() {
    for (int g=2;g<=4;++g) for (bool t: {false,true})
        if (check<W,1>(g,t) || check<W,2>(g,t) || check<W,3>(g,t)) return 4;
    return 0;
}

int main() {
    // Unequal shapes, mismatched right IDs, hazards within the first output
    // and hazards first introduced by the second must all stay unfused.
    std::vector<Rule> good = {{4,0,1,10},{5,1,-1,10},{6,0,2,11},{7,1,0,11}};
    for(int mutation=0;mutation<9;++mutation) {
        auto r=good;
        if(mutation==0) r.pop_back();
        if(mutation==1) r[1].right=3;
        if(mutation==2) r[2].left=r[3].left;
        if(mutation==3) r[0].left=r[3].left;
        if(mutation==4) r[0].left=r[3].right;
        if(mutation==5) r[0].left=r[2].out;
        if(mutation==6) r[2].left=r[0].out;
        if(mutation==7) r[3].right=r[2].right;
        ReversePlan plan;
        plan.build(r,6,16,mutation==8 ? 11 : 16);
        if(plan.column_rules || plan.column_reuses) return 5;
    }
    return widths<2>() || widths<4>() || widths<8>() || widths<16>();
}
"""


class ReversePlanTests(unittest.TestCase):
    def compile_check(self, driver, flags=()):
        include = Path(__file__).resolve().parents[2] / "opt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "main.cpp").write_text(driver)
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-ffp-contract=off",
                    "-DMTP_OPT_LAB_GRAPH_VECTOR",
                    "-I",
                    str(include),
                    *flags,
                    *shlex.split(os.environ.get("MTP_PLAN_TEST_FLAGS", "")),
                    str(path / "main.cpp"),
                    "-o",
                    str(path / "check"),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run([str(path / "check")], check=True)

    def test_shared_columns_and_alias_barriers(self):
        self.compile_check(COLUMN_DRIVER)

    def test_fixed_units_coefficients_order_and_overlap(self):
        self.compile_check(FIXED_DRIVER, ["-DMTP_OPT_LAB_GRAPH_REVERSE_PLAN=3"])

    def test_aliases_and_forward_references(self):
        self.compile_check(scheduled(DRIVER, False))

    def test_compact_terminals_and_repeated_seeds(self):
        self.compile_check(scheduled(FORCE_DRIVER, True))

    def test_random_block_dependencies_and_rebuild(self):
        self.compile_check(RANDOM_DRIVER)


if __name__ == "__main__":
    unittest.main()
