#pragma once
#include "train/property_problem.h"
#include "train/property_execution.h"
#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

inline void bind_properties(pybind11::module_ &m)
{
    namespace py = pybind11;
    m.def(
        "_property_problem",
        [](Potentials::AnyPotential &potential, const std::string &json, const std::string &base,
           const std::map<std::string, Atoms> &states, bool fit, const std::string &output,
           py::object optimizer) -> py::object
        {
            Training::Properties::ReducedPropertyOptimizer reduced;
            if (!optimizer.is_none())
            {
                reduced =
                    [optimizer](
                        const Training::Properties::ReducedQuadratic &objective,
                        const std::vector<Training::Properties::ReducedQuadratic> &constraints,
                        int iterations, double tolerance)
                {
                    py::gil_scoped_acquire acquire;
                    py::list bounds;
                    for (const auto &q : constraints)
                        bounds.append(py::make_tuple(q.h, q.b, q.c));
                    py::dict result = optimizer(objective.h, objective.b, objective.c, bounds,
                                                iterations, tolerance)
                                          .cast<py::dict>();
                    Training::Properties::ReducedSolution solution;
                    if (!result["best"].is_none())
                        solution.best = result["best"].cast<Eigen::VectorXd>();
                    if (!result["terminal"].is_none())
                        solution.terminal = result["terminal"].cast<Eigen::VectorXd>();
                    solution.iterations = result["iterations"].cast<int>();
                    return solution;
                };
            }
            std::string report;
            {
                py::gil_scoped_release release;
                Training::Properties::Detail::property_parallel_run(
                    potential,
                    [&]
                    {
                        if (!optimizer.is_none())
                        {
                            py::gil_scoped_acquire acquire;
                            if (!fit || !PyCallable_Check(optimizer.ptr()))
                                throw std::invalid_argument(
                                    "Reduced optimizer must be callable for fitting");
                        }
                        auto problem =
                            Training::Properties::PropertyProblem::from_json(json, base, states);
                        report = fit ? Training::Properties::result_json(
                                           problem, Training::Properties::fit_properties(
                                                        potential, problem, output, reduced))
                                     : Training::Properties::evaluation_json(
                                           problem, Training::Properties::evaluate_properties(
                                                        potential, problem));
                    });
            }
            return mpi.rank == 0 ? py::object(py::str(report)) : py::object(py::none());
        },
        py::arg("potential"), py::arg("json"), py::arg("base_directory"), py::arg("states"),
        py::arg("fit"), py::arg("output"), py::arg("optimizer") = py::none());
}
