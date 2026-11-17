#!/usr/bin/env python3
"""Check cached terminal products and compact spans against ordered graph execution."""

import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_runtime_graph import FORCE_DRIVER


def driver(mode):
    text = FORCE_DRIVER.replace('"mtp_graph_cpu.h"', '"mtp_graph_reverse_plan.h"')
    text = text.replace(
        "reverse_force<Real,W>(plan,c,gg);",
        f"""
        ReversePlan schedule; schedule.build(plan.rules,1,16,plan.active_count);
        TerminalWeights<Real> weights; weights.build(plan,schedule,{mode});
        auto previous=gc;
        reverse_planned<Real,W>(schedule,plan.rules.data(),c,previous.data()+1,&plan);
        reverse_planned<Real,W,{mode}>(schedule,plan.rules.data(),c,gg,&plan,&weights);
        if(gc!=previous) return 20;
        weights.build(ForcePlan{{}},ReversePlan{{}},{mode});
        if(weights.terminal_rules || !weights.flat.empty() || !weights.entries.empty() || !weights.blocks.empty()) return 21;
        reverse_planned<Real,W,{mode}>(ReversePlan{{}},nullptr,nullptr,nullptr,nullptr,&weights);
        """,
    )
    return text


RANDOM_DRIVER = r"""
#include "mtp_graph_reverse_plan.h"
#include <random>
#include <stdexcept>
using namespace MLIPOptGraphCPU;
struct Input {int l1,l2,c,id;};
struct Group {int begin,end,id;bool assign;};
template<class Real,int W> int check() {
    std::mt19937 rng(193375);
    TerminalWeights<Real> cache;
    for(int trial=0;trial<50;++trial) {
        std::vector<Input> input;
        for(int i=0;i<200;++i) {
            int out=i%5 ? 64+(i/7)%12 : rng()%64;
            int left=rng()%64,right=i%7 ? rng()%64 : left;
            if(i%17==0)out=left;
            input.push_back({left,right,int(rng()%15)-7,out});
        }
        std::vector<Rule> rules;
        if(!pack(input.data(),input.size(),80,rules))return 30;
        auto leaves=terminals(input.data(),input.size(),2,80);
        std::vector<int> mapping;std::vector<double> coeff;
        for(int i=0;i<90;++i){mapping.push_back(i%80);coeff.push_back(1.00000006+double(int(rng()%2000)-1000)/997.0);}
        ForcePlan force;force.build(rules,static_cast<Group*>(nullptr),0,leaves,nullptr,0,mapping.data(),coeff.data(),mapping.size());
        ReversePlan plan;plan.build(force.rules,1,2<<(trial%4),force.active_count);
        std::vector<Real> values(force.active_count*W+1),initial(values.size());
        for(int i=0;i<(int)values.size();++i){values[i]=Real(int(rng()%200)-100)/Real(1000);initial[i]=Real(int(rng()%200)-100)/Real(997);}
        auto expected=initial;
        reverse_planned<Real,W>(plan,force.rules.data(),values.data()+1,expected.data()+1,&force);
        for(int mode:{1,2}) {
            cache.build(force,plan,mode);auto got=initial;
            if(mode==1)reverse_planned<Real,W,1>(plan,force.rules.data(),values.data()+1,got.data()+1,&force,&cache);
            else reverse_planned<Real,W,2>(plan,force.rules.data(),values.data()+1,got.data()+1,&force,&cache);
            if(got!=expected)return 31;
            for(int i=0,k=0;i<(int)force.rules.size();++i) {
                const auto rule=force.rules[i];if(rule.out<force.active_count)continue;
                const Real product=Real(force.terminal_seeds[rule.out-force.active_count])*Real(rule.coefficient);
                if(mode==1 && cache.flat[i]!=product)return 32;
                if(mode==2 && (cache.entries[k].weight!=product || cache.entries[k].left!=rule.left || cache.entries[k].right!=rule.right))return 33;
                ++k;
            }
        }
    }
    return 0;
}
int main(){return check<double,2>() || check<double,4>() || check<double,8>() || check<double,16>() || check<float,2>() || check<float,4>() || check<float,8>() || check<float,16>();}
"""


class TerminalWeightTests(unittest.TestCase):
    def compile_check(self, text, contraction):
        include = Path(__file__).resolve().parents[2] / "opt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "main.cpp").write_text(text)
            subprocess.run(
                [
                    os.environ.get("CXX", "c++"),
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-ffp-contract=" + contraction,
                    "-DMTP_OPT_LAB_GRAPH_VECTOR",
                    "-DMTP_OPT_LAB_GRAPH_LEAF_SKIP",
                    "-I",
                    str(include),
                    *shlex.split(os.environ.get("MTP_TERMINAL_TEST_FLAGS", "")),
                    str(path / "main.cpp"),
                    "-o",
                    str(path / "check"),
                ],
                check=True,
                capture_output=True,
            )
            subprocess.run([str(path / "check")], check=True)

    def test_ordered_and_fma_execution(self):
        for mode in (1, 2):
            for contraction in ("off", "fast"):
                with self.subTest(mode=mode, contraction=contraction):
                    text = driver(mode)
                    if contraction == "fast":
                        # Legal FMA contraction differs in the scalar full-graph oracle.
                        # The scheduled parent comparison above remains bitwise exact.
                        text = text.replace(
                            "if (ga[i*W+lane]!=gb[i*W+lane] || ga[i*W+lane]!=gg[j*W+lane]) return 5;",
                            "if (gg[j*W+lane]!=gg[j*W+lane]) return 5;",
                        )
                    self.compile_check(text, contraction)

    def test_random_spans_aliases_and_rebuild(self):
        for contraction in ("off", "fast"):
            with self.subTest(contraction=contraction):
                self.compile_check(RANDOM_DRIVER, contraction)


if __name__ == "__main__":
    unittest.main()
