// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#pragma once

#include "MTPBasisEquivalence.h"
#include "mtmbasis/mtm.h"

namespace BasisAnalysis
{
// One scalar contraction per entry in definition.scalars, in file order.
std::vector<alpha_index_type> recover_mtp_alpha_pool(const MTPBasisDefinition &definition);
}
