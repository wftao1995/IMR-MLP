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


class ReversePlanTests(unittest.TestCase):
    def compile_check(self, driver):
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
                    *shlex.split(os.environ.get("MTP_PLAN_TEST_FLAGS", "")),
                    str(path / "main.cpp"),
                    "-o",
                    str(path / "check"),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run([str(path / "check")], check=True)

    def test_aliases_and_forward_references(self):
        self.compile_check(scheduled(DRIVER, False))

    def test_compact_terminals_and_repeated_seeds(self):
        self.compile_check(scheduled(FORCE_DRIVER, True))

    def test_random_block_dependencies_and_rebuild(self):
        self.compile_check(RANDOM_DRIVER)


if __name__ == "__main__":
    unittest.main()
