// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "MTPBasisEquivalence.h"
#include <boost/multiprecision/cpp_int.hpp>

namespace BasisAnalysis::detail
{
using Integer = boost::multiprecision::cpp_int;
using BasicKey = std::array<int, 4>;
using Monomial = std::vector<BasicKey>;
using Polynomial = std::map<Monomial, Integer>;

std::vector<Polynomial> expand_mtp_scalar_polynomials(const MTPBasisDefinition &definition,
                                                      int max_factors);
}
