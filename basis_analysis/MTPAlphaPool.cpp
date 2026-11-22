// Copyright (c) 2026 IMR-MLP contributors
// SPDX-License-Identifier: MIT

#include "MTPAlphaPool.h"
#include "MTPBasisPolynomial.h"

namespace BasisAnalysis
{
namespace
{
using detail::Integer;
using detail::Monomial;
using detail::Polynomial;
using Factors = std::vector<std::pair<int, int>>;

struct Edge
{
    int left, right, count;
};

// An edge of multiplicity n distributes its n contracted indices over x, y, z
// with weight n!/(x! y! z!). Visit each distribution once, using exact integers.
void expand_edges(const std::vector<Edge> &edges, size_t index, Monomial &components,
                  const Integer &weight, Polynomial &polynomial)
{
    if (index == edges.size())
    {
        auto term = components;
        std::sort(term.begin(), term.end());
        polynomial[std::move(term)] += weight;
        return;
    }
    const auto [left, right, count] = edges[index];
    Integer choose_x = weight;
    for (int x = 0; x <= count; ++x)
    {
        Integer ways = choose_x;
        for (int y = 0; y <= count - x; ++y)
        {
            const int z = count - x - y;
            for (int vertex : {left, right})
            {
                components[vertex][1] += x;
                components[vertex][2] += y;
                components[vertex][3] += z;
            }
            expand_edges(edges, index + 1, components, ways, polynomial);
            for (int vertex : {left, right})
            {
                components[vertex][1] -= x;
                components[vertex][2] -= y;
                components[vertex][3] -= z;
            }
            ways = ways * z / (y + 1);
        }
        choose_x = choose_x * (count - x) / (x + 1);
    }
}

Polynomial expand_contraction(const alpha_index_type &alpha)
{
    Monomial components;
    std::vector<Edge> edges;
    for (int i = 0; i < alpha.first.size(); ++i)
    {
        components.push_back({alpha.first[i], 0, 0, 0});
        for (int j = 0; j < i; ++j)
            if (alpha.second(i, j) > 0)
                edges.push_back({i, j, alpha.second(i, j)});
    }
    Polynomial result;
    expand_edges(edges, 0, components, 1, result);
    return result;
}
}

std::vector<alpha_index_type> recover_mtp_alpha_pool(const MTPBasisDefinition &definition)
{
    auto scalars = detail::expand_mtp_scalar_polynomials(definition, 7);
    auto failure = [&](size_t index, const std::string &reason)
    {
        return std::runtime_error(
            fmt::format("scalar {} (moment {}): {}", index, definition.scalars[index], reason));
    };

    // Every monomial of one contraction has the same multiset of (mu, rank).
    // Use one term to narrow the search, then match the entire polynomial exactly.
    std::map<Factors, std::map<Polynomial, size_t>> groups;
    for (size_t index = 0; index < scalars.size(); ++index)
    {
        Factors factors;
        for (const auto &[mu, x, y, z] : scalars[index].begin()->first)
        {
            if (mu < 0 || x < 0 || y < 0 || z < 0)
                throw failure(index, "negative basic moment index");
            factors.emplace_back(mu, x + y + z);
        }
        std::sort(factors.begin(), factors.end());
        auto [entry, inserted] = groups[factors].emplace(std::move(scalars[index]), index);
        if (!inserted)
            throw failure(index, fmt::format("duplicates scalar {} (mtmbasis merges duplicates)",
                                             entry->second));
    }

    std::vector<alpha_index_type> pool(scalars.size());
    for (auto &[factors, unmatched] : groups)
    {
        std::vector<int> mus, ranks;
        for (auto [mu, rank] : factors)
        {
            mus.push_back(mu);
            ranks.push_back(rank);
        }
        auto candidates = mtmbasis_detail::enumerate_scalar_alpha_indices(mus, ranks);
        for (auto &candidate : candidates)
        {
            auto match = unmatched.find(expand_contraction(candidate));
            if (match != unmatched.end())
            {
                pool[match->second] = std::move(candidate);
                unmatched.erase(match);
                if (unmatched.empty())
                    break;
            }
        }
        if (!unmatched.empty())
            throw failure(unmatched.begin()->second,
                          "cannot be expressed as a single scalar alpha");
    }
    return pool;
}
}
