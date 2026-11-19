#pragma once
#include "train/property_problem.h"

namespace PropertyFitTest
{
inline Atoms geometry(int k)
{
    Atoms a;
    a.cell_ = 14. * Eigen::Matrix3d::Identity();
    a.pbc_ = {false, false, false};
    a.pos_ = {
        {2., 2., 2.}, {4.1 + .17 * std::sin(k), 2.3, 2.2}, {2.4, 4.3 + .13 * std::cos(k), 2.5}};
    a.chemmap_ = k % 2 ? std::vector<int>{0, 1, 1} : std::vector<int>{0, 1, 0};
    return a;
}

}
