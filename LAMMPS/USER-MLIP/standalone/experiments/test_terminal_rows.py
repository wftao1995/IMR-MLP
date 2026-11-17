#!/usr/bin/env python3
"""Check ordered terminal rows with exact or bounded FMA rounding differences."""

import hashlib
import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

from generate_terminal_rows_probe import generate
from prepare_terminal_rows import prepare
from test_reorder_mtp_graph import MODEL

DRIVER = r"""
#include "terminal_rows_probe.h"
#include <random>
#include <cstring>
#include <limits>
using namespace MLIPOptGraphCPU;
struct Input {int l1,l2,c,id;};
struct Group {int begin,end,id;bool assign;};
template<class Real> bool equivalent(const std::vector<Real>&a,const std::vector<Real>&b) {
#ifdef MTP_ROWS_ALLOW_ROUNDING
    for(std::size_t i=0;i<a.size();++i)
        if(!std::isfinite(a[i]) || !std::isfinite(b[i]) ||
           std::abs(double(a[i])-double(b[i])) > 32.0*std::numeric_limits<Real>::epsilon()*(1.0+std::abs(double(b[i]))))return false;
    return true;
#else
    return std::memcmp(a.data(),b.data(),a.size()*sizeof(Real))==0;
#endif
}
template<class Real,int W,bool SoA> int check() {
    std::mt19937 rng(193376);
    TerminalRows<Real> cache;
    for(int trial=0;trial<30;++trial) {
        std::vector<Input> input;
        for(int i=0;i<200;++i) {
            int out=i%5 ? 64+(i/7)%12 : rng()%64;
            int left=rng()%64,right=i%7 ? rng()%64 : left;
            if(i%17==0)out=left;
            input.push_back({left,right,int(rng()%15)-7,out});
        }
        // Long rows, many identical inputs, and terminal barriers. The first
        // 64 nodes are active even in the all-nonterminal and empty cases.
        if(trial%3==0)
            for(int i=0;i<512;++i)
                input.push_back({i%2 ? 0 : int(rng()%64),i%5,int(rng()%15)-7,64+i%12});
        if(trial%7==0)
            for(auto &r:input)r.id%=64;
        if(trial==29)input.clear();
        std::vector<Rule> rules;
        if(!pack(input.data(),input.size(),80,rules))return 30;
        auto leaves=terminals(input.data(),input.size(),64,80);
        std::vector<int> mapping;std::vector<double> coeff;
        for(int i=0;i<90;++i){mapping.push_back(i%80);coeff.push_back(i%9 ? 1.00000006+double(int(rng()%2000)-1000)/997.0 : -0.0);}
        ForcePlan force;force.build(rules,static_cast<Group*>(nullptr),0,leaves,nullptr,0,mapping.data(),coeff.data(),mapping.size());
        ReversePlan plan;plan.build(force.rules,1,2<<(trial%4),force.active_count);
        std::vector<Real> values(force.active_count*W+1),initial(values.size());
        for(int i=0;i<(int)values.size();++i){values[i]=Real(int(rng()%200)-100)/Real(1000);initial[i]=Real(int(rng()%200)-100)/Real(997);}
        auto expected=initial;
        reverse_planned<Real,W>(plan,force.rules.data(),values.data()+1,expected.data()+1,&force);
        for(int threshold:{1,4,32,128,1024}) for(bool split:{false,true}) {
            if(split)cache.template build<SoA,true>(force,plan,threshold);
            else cache.template build<SoA>(force,plan,threshold);
            auto got=initial;
            reverse_terminal_rows<Real,W,SoA>(plan,force.rules.data(),values.data()+1,got.data()+1,&force,&cache);
            if(!equivalent(got,expected))return 31;
            got=initial;
            reverse_terminal_rows<Real,W,SoA,true>(plan,force.rules.data(),values.data()+1,got.data()+1,&force,&cache);
            if(!equivalent(got,expected))return 37;
            if(cache.grouped_updates!=2*cache.grouped_rules)return 32;
            if(SoA ? !cache.updates.empty() : (!cache.weights.empty() || !cache.sources.empty()))return 33;
            for(auto row:cache.rows)if(row.begin>=row.end || row.destination>=force.active_count)return 34;
        }
    }
    cache.template build<SoA>(ForcePlan{},ReversePlan{},1);
    if(!cache.blocks.empty() || !cache.rows.empty() || !cache.entries.empty() ||
       !cache.updates.empty() || !cache.weights.empty() || !cache.sources.empty() ||
       cache.grouped_rules || cache.grouped_updates || cache.singleton_updates)return 35;
    reverse_terminal_rows<Real,W,SoA>(ReversePlan{},nullptr,nullptr,nullptr,nullptr,&cache);
    try {cache.template build<SoA>(ForcePlan{},ReversePlan{},0);return 36;}
    catch(const std::invalid_argument&) {}
    return 0;
}
int main(){
    return check<double,2,false>() || check<double,4,false>() || check<double,8,false>() || check<double,16,false>() ||
           check<float,2,false>() || check<float,4,false>() || check<float,8,false>() || check<float,16,false>() ||
           check<double,2,true>() || check<double,4,true>() || check<double,8,true>() || check<double,16,true>() ||
           check<float,2,true>() || check<float,4,true>() || check<float,8,true>() || check<float,16,true>();
}
"""


class TerminalRowTests(unittest.TestCase):
    def test_bitwise_order_aliases_barriers_and_rebuild(self):
        directory = Path(__file__).resolve().parent
        include = directory.parents[1] / "opt"
        for contraction, explicit in (("off", False), ("fast", True), ("fast", False)):
            with (
                self.subTest(contraction=contraction, explicit=explicit),
                tempfile.TemporaryDirectory() as temp,
            ):
                path = Path(temp)
                (path / "terminal_rows_probe.h").write_text(
                    generate(include / "mtp_graph_reverse_plan.h")
                )
                (path / "main.cpp").write_text(DRIVER)
                subprocess.run(
                    [
                        os.environ.get("CXX", "c++"),
                        "-std=c++17",
                        "-O3",
                        "-march=native",
                        "-ffp-contract=" + contraction,
                        "-DMTP_OPT_LAB_GRAPH_VECTOR",
                        *(["-DMTP_ROWS_EXPLICIT_FMA"] if explicit else []),
                        *(
                            ["-DMTP_ROWS_ALLOW_ROUNDING"]
                            if contraction == "fast" and not explicit
                            else []
                        ),
                        "-I",
                        str(include),
                        "-I",
                        str(directory),
                        *shlex.split(os.environ.get("MTP_ROWS_TEST_FLAGS", "")),
                        str(path / "main.cpp"),
                        "-o",
                        str(path / "check"),
                    ],
                    check=True,
                )
                subprocess.run([str(path / "check")], check=True)

    def test_parent_change_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp) / "parent.h"
            parent.write_text("parent function removed")
            with self.assertRaises(ValueError):
                generate(parent)

    def test_prepare_records_inputs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            model = directory / "model.mtp"
            model.write_text(MODEL + "moment_coeffs = {0.13, -0.29, 0.11}\n")
            output = directory / "probe"
            prepare(model, output)
            record = json.loads((output / "source-record.json").read_text())
            self.assertEqual(record["model_sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
            self.assertEqual((output / "graph.txt").read_text().splitlines()[0], "2 8 6 3")
            for name, digest in record["sha256"].items():
                self.assertEqual(hashlib.sha256((output / name).read_bytes()).hexdigest(), digest)
            with self.assertRaises(ValueError):
                prepare(model, output)
            model.write_text(MODEL + "moment_coeffs = {0.13}\n")
            with self.assertRaises(ValueError):
                prepare(model, directory / "bad")

    def test_micro_driver_both_initializers(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            model = directory / "model.mtp"
            model.write_text(MODEL + "moment_coeffs = {0.13, -0.29, 0.11}\n")
            output = directory / "probe"
            prepare(model, output)
            record = json.loads((output / "source-record.json").read_text())
            for initialization in ("copy", "seeds"):
                command = [
                    os.environ.get("CXX", "g++"),
                    *record["compile"][1:],
                    *shlex.split(os.environ.get("MTP_ROWS_TEST_FLAGS", "")),
                ]
                if initialization == "seeds":
                    command = [*command, record["adapter_seed_initialization_extra_flag"]]
                subprocess.run(command, cwd=output, check=True)
                result = subprocess.run(
                    ["./micro", "graph.txt", "0", "-2", "3"],
                    cwd=output,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                samples = [json.loads(line) for line in result.stdout.splitlines()]
                self.assertEqual(len(samples), 40)
                self.assertEqual({s["initialization"] for s in samples}, {initialization})
                self.assertEqual({s["protocol"] for s in samples}, {"paired"})
                self.assertEqual(
                    {s["variant"] for s in samples}, {"accepted", "packed", "soa512p", "split512p"}
                )
                for row in map(json.loads, result.stderr.splitlines()):
                    if "max_scaled" in row:
                        self.assertLessEqual(row["max_scaled"], 32 * 2**-23)


if __name__ == "__main__":
    unittest.main()
