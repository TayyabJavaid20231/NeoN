// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/variant.h>

#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/cooSparsityPattern.hpp"
#include "NeoN/linearAlgebra/csrSparsityPattern.hpp"
#include "NeoN/linearAlgebra/solver.hpp"
#include "NeoN/linearAlgebra/ginkgo.hpp" // Register this backend in the Python extension's factory.
#include "NeoN/ad/scalar.hpp"
#include "NeoN/dsl/convergence.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{

template<typename ValueType>
void declare_linear_system(nb::module_& m, const std::string& suffix)
{
    using LS = la::LinearSystem<ValueType>;

    nb::class_<LS>(m, ("LinearSystem" + suffix).c_str())
        .def("reset", &LS::reset)
        .def("rhs", [](LS& system) -> Vector<ValueType>& { return system.rhs(); },
             nb::rv_policy::reference_internal)
        .def("copy_to_host", &LS::copyToHost);
}

void registerLinearAlgebra(nb::module_& m)
{
    nb::class_<la::CsrSparsityPattern<localIdx>>(m, "CsrSparsityPattern")
        .def("rows", &la::CsrSparsityPattern<localIdx>::rows)
        .def("nnz", &la::CsrSparsityPattern<localIdx>::nnz);

    nb::class_<la::CooSparsityPattern<localIdx>>(m, "CooSparsityPattern")
        .def("rows", &la::CooSparsityPattern<localIdx>::rows)
        .def("nnz", &la::CooSparsityPattern<localIdx>::nnz);

    nb::class_<la::SolverStats>(m, "SolverStats").def_rw("entries", &la::SolverStats::entries);

    nb::class_<la::SolverStatsEntry>(m, "SolverStatsEntry")
        .def_rw("num_iter", &la::SolverStatsEntry::numIter)
        .def_rw("initial_residual", &la::SolverStatsEntry::initResNorm)
        .def_rw("final_residual", &la::SolverStatsEntry::finalResNorm)
        .def_rw("time", &la::SolverStatsEntry::solveTime);


    declare_linear_system<scalar>(m, "Scalar");
    declare_linear_system<Vec3>(m, "Vector");
    declare_linear_system<ad::Scalar>(m, "Dual");

    nb::class_<la::Solver>(m, "LinearSolver")
        .def("__init__", [](la::Solver* self, const Executor& exec, const Dictionary& settings) {
            const auto key = settings.get<std::string>("solver");
            const auto entries = la::SolverFactory::entries();
            if (std::find(entries.begin(), entries.end(), key) == entries.end())
                throw nb::value_error(("Linear-solver backend is unavailable: " + key).c_str());
            new (self) la::Solver(exec, settings);
        }, "exec"_a, "settings"_a)
        .def("solve", [](const la::Solver& solver, const la::LinearSystem<scalar>& system,
                          Vector<scalar>& values) { return solver.solve(system, values); })
        .def("solve", [](const la::Solver& solver, const la::LinearSystem<ad::Scalar>& system,
                          Vector<ad::Scalar>& values) { return solver.solve(system, values); });
    m.def("create_empty_linear_system_scalar", [](const UnstructuredMesh& mesh) {
        return la::createEmptyLinearSystem<scalar>(mesh);
    });
    m.def("create_empty_linear_system_dual", [](const UnstructuredMesh& mesh) {
        return la::createEmptyLinearSystem<ad::Scalar>(mesh);
    });
    m.def("linear_residuals", [](const la::LinearSystem<scalar>& system, const Vector<scalar>& x) {
        return dsl::residualReport(system, x).relativeNorms;
    });
    m.def("linear_residuals", [](const la::LinearSystem<ad::Scalar>& system, const Vector<ad::Scalar>& x) {
        return dsl::residualReport(system, x).relativeNorms;
    });
}

} // namespace NeoN::bindings
