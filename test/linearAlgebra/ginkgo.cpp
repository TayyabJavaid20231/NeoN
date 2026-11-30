// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#include "catch2_common.hpp"

#include "NeoN/NeoN.hpp"
#include "NeoN/ad/scalar.hpp"
#include "NeoN/ad/vec3.hpp"

#include <algorithm>
#include <limits>


#if NF_WITH_GINKGO

using NeoN::Executor;
using NeoN::Dictionary;
using NeoN::scalar;
using NeoN::Vec3;
using NeoN::localIdx;
using NeoN::Vector;
using NeoN::la::LinearSystem;
using NeoN::la::CsrSparsityPattern;
using NeoN::la::CooSparsityPattern;
using NeoN::la::CSRMatrix;
using NeoN::la::COOMatrix;
using NeoN::la::Solver;
using NeoN::la::Dimensions;

TEST_CASE("Dictionary Parsing - Ginkgo")
{
    SECTION("String")
    {
        NeoN::Dictionary dict {{{"key", std::string("value")}}};

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected({{"key", gko::config::pnode {"value"}}});
        CHECK(node == expected);
    }
    SECTION("Const Char *")
    {
        NeoN::Dictionary dict {{{"key", "value"}}};

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected({{"key", gko::config::pnode {"value"}}});
        CHECK(node == expected);
    }
    SECTION("Int")
    {
        NeoN::Dictionary dict {{{"key", 10}}};

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected({{"key", gko::config::pnode {10}}});
        CHECK(node == expected);
    }
    SECTION("Double")
    {
        NeoN::Dictionary dict {{{"key", 1.0}}};

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected({{"key", gko::config::pnode {1.0}}});
        CHECK(node == expected);
    }
    SECTION("Float")
    {
        NeoN::Dictionary dict {{{"key", 1.0f}}};

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected({{"key", gko::config::pnode {1.0}}});
        CHECK(node == expected);
    }
    SECTION("Dict")
    {
        NeoN::Dictionary dict;
        dict.insert("key", NeoN::Dictionary {{"key", "value"}});

        auto node = NeoN::la::ginkgo::parse(dict);

        gko::config::pnode expected(
            {{"key", gko::config::pnode({{"key", gko::config::pnode {"value"}}})}}
        );
        CHECK(node == expected);
    }
    SECTION("Throws")
    {
        NeoN::Dictionary dict({{"key", std::pair<int*, std::vector<double>> {}}});

        REQUIRE_THROWS_AS(NeoN::la::ginkgo::parse(dict), NeoN::NeoNException);
    }
}

TEST_CASE("gkoVecView - Ginkgo")
{
    NeoN::Executor exec = NeoN::SerialExecutor {};
    auto gkoExec = NeoN::la::ginkgo::getGkoExecutor(exec);

    SECTION("scalar mutable: 1-column non-owning Dense")
    {
        localIdx n = 4;
        Vector<scalar> v(exec, {1.0, 2.0, 3.0, 4.0});
        auto dense = NeoN::la::ginkgo::gkoVecView(gkoExec, v.data(), n);

        CHECK(dense->get_size()[0] == static_cast<gko::size_type>(n));
        CHECK(dense->get_size()[1] == gko::size_type {1});
        CHECK(dense->get_stride() == gko::size_type {1});
        CHECK(dense->get_values() == v.data());
    }

    SECTION("scalar const: 1-column non-owning Dense")
    {
        localIdx n = 4;
        const Vector<scalar> v(exec, {1.0, 2.0, 3.0, 4.0});
        auto dense = NeoN::la::ginkgo::gkoVecView(gkoExec, v.data(), n);

        CHECK(dense->get_size()[0] == static_cast<gko::size_type>(n));
        CHECK(dense->get_size()[1] == gko::size_type {1});
        CHECK(dense->get_stride() == gko::size_type {1});
        CHECK(dense->get_const_values() == v.data());
    }

    SECTION("Vec3 mutable: 3-column non-owning Dense")
    {
        localIdx n = 3;
        Vector<Vec3> v(exec, {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}});
        auto dense = NeoN::la::ginkgo::gkoVecView(gkoExec, v.data(), n);

        CHECK(dense->get_size()[0] == static_cast<gko::size_type>(n));
        CHECK(dense->get_size()[1] == gko::size_type {3});
        CHECK(dense->get_stride() == gko::size_type {3});
        CHECK(dense->get_values() == reinterpret_cast<scalar*>(v.data()));
    }

    SECTION("Vec3 const: 3-column non-owning Dense")
    {
        localIdx n = 3;
        const Vector<Vec3> v(exec, {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}});
        auto dense = NeoN::la::ginkgo::gkoVecView(gkoExec, v.data(), n);

        CHECK(dense->get_size()[0] == static_cast<gko::size_type>(n));
        CHECK(dense->get_size()[1] == gko::size_type {3});
        CHECK(dense->get_stride() == gko::size_type {3});
        CHECK(dense->get_const_values() == reinterpret_cast<const scalar*>(v.data()));
    }
}

TEST_CASE("MatrixConversion - Ginkgo")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    auto values = Vector<scalar>(exec, {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0});
    auto rowIdx = Vector<localIdx>(exec, {0, 0, 1, 1, 1, 2, 2, 2, 3, 3});
    auto colIdx = Vector<localIdx>(exec, {0, 1, 0, 1, 2, 1, 2, 3, 2, 3});
    auto rowPtr = Vector<localIdx>(exec, {0, 2, 5, 8, 10});

    SECTION("CSRMatrix " + execName)
    {
        auto csrMatrix = CSRMatrix<scalar, localIdx>(values, colIdx, rowPtr, {4, 4});
        auto gkoCsrMtx = NeoN::la::ginkgo::createGkoMtx(csrMatrix);
    }

    SECTION("COOMatrix " + execName)
    {
        auto cooMatrix = COOMatrix<scalar, localIdx>(values, colIdx, rowIdx, {4, 4});
        auto gkoCooMtx = NeoN::la::ginkgo::createGkoMtx(cooMatrix);
    }
}

TEST_CASE("MatrixAssembly - Ginkgo")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    gko::matrix_data<double, int> expected {{2, -1, 0}, {-1, 2, -1}, {0, -1, 2}};

    Vector<localIdx> colIdx(exec, {0, 1, 0, 1, 2, 1, 2});
    Vector<localIdx> rowOffs(exec, {0, 2, 5, 7});
    Vector<localIdx> bColIdx(exec, {});
    Vector<localIdx> bRowOffs(exec, {});

    const auto nRows = static_cast<localIdx>(rowOffs.size()) - 1;
    auto sparsity = std::make_shared<CsrSparsityPattern<localIdx>>(
        std::move(colIdx), std::move(rowOffs), Dimensions {nRows, nRows}
    );
    auto bSparsity = std::make_shared<CooSparsityPattern<localIdx>>(
        std::move(bColIdx), std::move(bRowOffs), Dimensions {0, 0}
    );

    SECTION("Solve linear system scalar " + execName)
    {
        Vector<scalar> values(exec, {1.0, -0.1, -0.1, 1.0, -0.1, -0.1, 1.0});
        CSRMatrix<scalar, localIdx> csrMatrix(values, sparsity);
        Vector<scalar> rhs(exec, {1.0, 2.0, 3.0});

        Vector<scalar> bValues(exec, {});
        COOMatrix<scalar, localIdx> bCooMatrix(bValues, bSparsity);
        Vector<scalar> bRhs(exec, {});

        auto linearSystem = LinearSystem<scalar>(csrMatrix, rhs, bCooMatrix, bCooMatrix, bRhs);

        Vector<scalar> x(exec, {0.0, 0.0, 0.0});

        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Cg"},
             {"criteria", Dictionary {{{"iteration", 3}, {"relative_residual_norm", 1e-7}}}}}
        };

        // Create solver
        auto solver = NeoN::la::Solver(exec, solverDict);

        // Solve system
        auto solverStats = solver.solve(linearSystem, x);
        auto [numIter, initResNorm, finalResNorm, solveTime] = solverStats.entries[0];

        auto hostX = x.copyToHost();
        auto hostXS = hostX.view();
        REQUIRE((hostXS[0]) == Catch::Approx(1.24489796).margin(1e-8));
        REQUIRE((hostXS[1]) == Catch::Approx(2.44897959).margin(1e-8));
        REQUIRE((hostXS[2]) == Catch::Approx(3.24489796).margin(1e-8));
        REQUIRE(numIter == 3);
        REQUIRE(initResNorm == Catch::Approx(3.741657386).margin(1e-8));
        REQUIRE(finalResNorm < 1.0e-04);
    }

    SECTION("Solve linear system vector " + execName)
    {
        Vector<Vec3> values(
            exec,
            {{1.0, 1.0, 1.0},
             {-0.1, -0.1, -0.1},
             {-0.1, -0.1, -0.1},
             {1.0, 1.0, 1.0},
             {-0.1, -0.1, -0.1},
             {-0.1, -0.1, -0.1},
             {1.0, 1.0, 1.0}}
        );

        CSRMatrix<Vec3, localIdx> csrMatrix(values, sparsity);
        Vector<Vec3> bValues(exec, {});
        COOMatrix<Vec3, localIdx> bCooMatrix(bValues, bSparsity);
        Vector<Vec3> bRhs(exec, {});

        Vector<Vec3> rhs(exec, {{1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}, {3.0, 3.0, 3.0}});
        Vector<Vec3> x(exec, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});

        auto linearSystem = LinearSystem<Vec3>(csrMatrix, rhs, bCooMatrix, bCooMatrix, bRhs);

        SECTION("Segregated" + execName)
        {

            Dictionary solverDict {
                {{"solver", std::string {"Ginkgo"}},
                 {"type", "solver::Cg"},
                 {"coupled", false},
                 {"criteria", Dictionary {{{"iteration", 3}, {"relative_residual_norm", 1e-7}}}}}
            };

            // Create solver
            auto solver = NeoN::la::Solver(exec, solverDict);

            // Solve system
            auto solverStats = solver.solve(linearSystem, x);
            for (auto entry : solverStats.entries)
            {
                auto [numIter, initResNorm, finalResNorm, solveTime] = entry;
                auto hostX = x.copyToHost();
                auto hostXS = hostX.view();
                REQUIRE((hostXS[0][0]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][0]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][0]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE((hostXS[0][1]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][1]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][1]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE((hostXS[0][2]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][2]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][2]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE(numIter == 3);
                REQUIRE(initResNorm == Catch::Approx(3.741657386).margin(1e-8));
                REQUIRE(finalResNorm < 1.0e-04);
            }
        }
        SECTION("Coupled" + execName)
        {

            Dictionary solverDict {
                {{"solver", std::string {"Ginkgo"}},
                 {"type", "solver::Cg"},
                 {"coupled", true},
                 {"criteria", Dictionary {{{"iteration", 3}, {"relative_residual_norm", 1e-7}}}}}
            };

            // Create solver
            auto solver = NeoN::la::Solver(exec, solverDict);

            // Solve system
            auto solverStats = solver.solve(linearSystem, x);
            for (auto entry : solverStats.entries)
            {
                auto [numIter, initResNorm, finalResNorm, solveTime] = entry;
                auto hostX = x.copyToHost();
                auto hostXS = hostX.view();
                REQUIRE((hostXS[0][0]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][0]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][0]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE((hostXS[0][1]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][1]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][1]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE((hostXS[0][2]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][2]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][2]) == Catch::Approx(3.24489796).margin(1e-8));

                REQUIRE(numIter == 3);
                REQUIRE(initResNorm == Catch::Approx(6.4807406984).margin(1e-8));
                REQUIRE(finalResNorm < 1.0e-04);
            }
        }

        SECTION("Solve linear system wo boundary scalar with multiple rhs " + execName)
        {
            Vector<scalar> values(exec, {1.0, -0.1, -0.1, 1.0, -0.1, -0.1, 1.0});
            CSRMatrix<scalar, localIdx> csrMatrix(values, sparsity);
            Vector<Vec3> rhs(exec, {{1.0, 1.0, 1.0}, {2.0, 2.0, 2.0}, {3.0, 3.0, 3.0}});

            Vector<scalar> bValues(exec, {});
            COOMatrix<scalar, localIdx> bCsrMatrix(bValues, bSparsity);
            Vector<Vec3> bRhs(exec, {});

            auto linearSystem = LinearSystem<
                scalar,
                NeoN::Vec3,
                NeoN::la::CSRMatrix<scalar, NeoN::localIdx>,
                NeoN::la::COOMatrix<scalar, NeoN::localIdx>>(csrMatrix, rhs, bCsrMatrix, bRhs);

            Vector<Vec3> x(exec, {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});

            Dictionary solverDict {
                {{"solver", std::string {"Ginkgo"}},
                 {"type", "solver::Cg"},
                 {"criteria", Dictionary {{{"iteration", 3}, {"relative_residual_norm", 1e-7}}}}}
            };

            // Create solver
            auto solver = NeoN::la::Solver(exec, solverDict);

            // Solve system
            auto solverStats = solver.solve(linearSystem, x);
            auto [numIter, initResNorm, finalResNorm, solveTime] = solverStats.entries[0];

            auto hostX = x.copyToHost();
            auto hostXS = hostX.view();
            for (int c = 0; c < 3; ++c)
            {
                REQUIRE((hostXS[0][c]) == Catch::Approx(1.24489796).margin(1e-8));
                REQUIRE((hostXS[1][c]) == Catch::Approx(2.44897959).margin(1e-8));
                REQUIRE((hostXS[2][c]) == Catch::Approx(3.24489796).margin(1e-8));
            }
            REQUIRE(numIter == 3);
            REQUIRE(initResNorm == Catch::Approx(3.741657386).margin(1e-8));
            REQUIRE(finalResNorm < 1.0e-04);
        }
    }
}

// Exercises the implicit transform-BC solver path: a scalar matrix with a Vec3 RHS plus a
// per-component diagonal correction (diagCmpt). The three components are solved segregated, with
// each column's correction temporarily subtracted from the shared diagonal and then restored.
// Using a purely diagonal matrix gives an analytic answer x_c = b_c / (D - diagCmpt_c).
TEST_CASE("Implicit transform diagonal correction solve - Ginkgo")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx nCells = 4;
    auto mesh = NeoN::create1DUniformMesh(exec, nCells);
    auto ls = NeoN::la::createEmptyLinearSystem<scalar, Vec3>(mesh);

    // diagonal D·I (off-diagonals left at zero)
    const scalar D = 10.0;
    {
        auto values = ls.matrix().values().view();
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
        NeoN::parallelFor(
            exec,
            {0, nCells},
            NEON_LAMBDA(const localIdx c) { values[ma.diagIdx(c)] = D; },
            "setDiag"
        );
    }

    // per-component diagonal correction (subtracted by the solver) and a uniform RHS
    const Vec3 dc(1.0, 2.0, 3.0);
    NeoN::fill(ls.ensureDiagCmpt(), dc);
    const scalar bVal = 6.0;
    NeoN::fill(ls.rhs(), Vec3(bVal, bVal, bVal));

    // analytic per-component solution: x_c = b_c / (D - diagCmpt_c)
    auto requireAnalytic = [&](const Vector<Vec3>& sol)
    {
        auto host = sol.copyToHost();
        auto v = host.view();
        for (localIdx i = 0; i < nCells; ++i)
        {
            REQUIRE(v[i][0] == Catch::Approx(bVal / (D - dc[0])).margin(1e-8));
            REQUIRE(v[i][1] == Catch::Approx(bVal / (D - dc[1])).margin(1e-8));
            REQUIRE(v[i][2] == Catch::Approx(bVal / (D - dc[2])).margin(1e-8));
        }
    };

    SECTION("standard stopping criterion " + execName)
    {
        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Cg"},
             {"criteria", Dictionary {{{"iteration", 20}, {"relative_residual_norm", 1e-10}}}}}
        };
        auto solver = NeoN::la::Solver(exec, solverDict);

        Vector<Vec3> x(exec, nCells, Vec3(0.0, 0.0, 0.0));
        auto stats = solver.solve(ls, x);
        REQUIRE(stats.entries.size() == 3); // three segregated component solves
        requireAnalytic(x);

        // Re-solving must give the same answer: only holds if the shared diagonal was restored
        // after each column (otherwise it would be doubly corrected, D - 2·dc).
        Vector<Vec3> x2(exec, nCells, Vec3(0.0, 0.0, 0.0));
        solver.solve(ls, x2);
        requireAnalytic(x2);
    }

    SECTION("l1ScaledResidual stopping criterion " + execName)
    {
        Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Cg"},
             {"l1ScaledResidual", true},
             {"criteria", Dictionary {{{"iteration", 20}, {"absolute_residual_norm", 1e-10}}}}}
        };
        auto solver = NeoN::la::Solver(exec, solverDict);

        Vector<Vec3> x(exec, nCells, Vec3(0.0, 0.0, 0.0));
        auto stats = solver.solve(ls, x);
        REQUIRE(stats.entries.size() == 3);
        requireAnalytic(x);
    }
}
TEST_CASE("Dual implicit sensitivities - Ginkgo", "[dual][solver]")
{
    using Dual = NeoN::ad::Scalar;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool zeroPrimal = GENERATE(false, true);
    INFO(execName);
    INFO("zero primal: " << zeroPrimal);

    // Manufactured solution: b(alpha) = A(alpha) x(alpha). This exercises
    // matrix AND RHS dependence, including off-diagonal matrix derivatives.
    std::vector<Dual> expected {Dual(1), Dual(2), Dual(-1)};
    for (int i = 0; i < 3; ++i)
    {
        if (zeroPrimal) expected[i].value() = 0;
        expected[i].deriv(0) = scalar(i - 1);
        if constexpr (Dual::nDeriv > 1) expected[i].deriv(1) = scalar(2 - i);
    }
    std::vector<Dual> values {Dual(4), Dual(-1), Dual(-1), Dual(4), Dual(-1), Dual(-1), Dual(3)};
    values[0].deriv(0) = 1;
    values[1].deriv(0) = scalar(0.5);
    values[2].deriv(0) = scalar(0.5);
    values[6].deriv(0) = -1;
    const std::vector<localIdx> cols {0, 1, 0, 1, 2, 1, 2};
    const std::vector<localIdx> rows {0, 2, 5, 7};
    std::vector<Dual> rhs(3);
    for (int row = 0; row < 3; ++row)
    {
        for (int entry = rows[row]; entry < rows[row + 1]; ++entry)
        {
            rhs[row] += values[entry] * expected[cols[entry]];
        }
    }

    NeoN::la::CSRMatrix<Dual, localIdx> matrix(
        Vector<Dual>(exec, values), Vector<localIdx>(exec, cols),
        Vector<localIdx>(exec, rows), Dimensions {3, 3}
    );
    // Nonzero boundary bookkeeping must not be added a second time by solve().
    NeoN::la::COOMatrix<Dual, localIdx> boundary(
        Vector<Dual>(exec, {Dual(7, 0)}), Vector<localIdx>(exec, std::vector<localIdx> {0}),
        Vector<localIdx>(exec, std::vector<localIdx> {0}), Dimensions {3, 3}
    );
    LinearSystem<Dual> system(matrix, Vector<Dual>(exec, rhs), boundary, Vector<Dual>(exec, {Dual(9, 0)}));
    Dual initial(zeroPrimal ? scalar(0) : scalar(0.25));
    for (int slot = 0; slot < Dual::nDeriv; ++slot) initial.deriv(slot) = scalar(-0.5);
    Vector<Dual> x(exec, 3, initial);
    const scalar tolerance = std::max(scalar(1e-12), scalar(100) * std::numeric_limits<scalar>::epsilon());
    Solver solver(exec, Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", Dictionary {{"iteration", 20}, {"relative_residual_norm", tolerance}}}
    });

    SECTION("Primal and all derivative slots")
    {
        const auto stats = solver.solve(system, x);
        REQUIRE(stats.entries.size() == static_cast<size_t>(1 + Dual::nDeriv));
        const auto hostX = x.copyToHost();
        const auto hostMatrix = system.matrix().values().copyToHost();
        const auto hostRhs = system.rhs().copyToHost();
        const scalar margin = std::max(scalar(1e-9), scalar(1000) * std::numeric_limits<scalar>::epsilon());
        for (int i = 0; i < 3; ++i)
        {
            CHECK(hostX.view()[i].value() == Catch::Approx(expected[i].value()).margin(margin));
            CHECK(hostRhs.view()[i].value() == rhs[i].value());
            for (int slot = 0; slot < Dual::nDeriv; ++slot)
            {
                CHECK(hostX.view()[i].deriv(slot) == Catch::Approx(expected[i].deriv(slot)).margin(margin));
                CHECK(hostRhs.view()[i].deriv(slot) == rhs[i].deriv(slot));
            }
        }
        for (size_t i = 0; i < values.size(); ++i)
        {
            CHECK(hostMatrix.view()[i].value() == values[i].value());
            for (int slot = 0; slot < Dual::nDeriv; ++slot)
            {
                CHECK(hostMatrix.view()[i].deriv(slot) == values[i].deriv(slot));
            }
        }
    }
    SECTION("Reject mismatched solution size")
    {
        Vector<Dual> wrongSize(exec, 2, Dual(0));
        REQUIRE_THROWS_AS(solver.solve(system, wrongSize), NeoN::NeoNException);
    }
    SECTION("Reject aliased RHS and solution")
    {
        REQUIRE_THROWS_AS(solver.solve(system, system.rhs()), NeoN::NeoNException);
    }
    SECTION("Reject off-process entries")
    {
        LinearSystem<Dual> distributed(matrix, Vector<Dual>(exec, rhs), boundary, boundary,
                                       Vector<Dual>(exec, {Dual(9, 0)}));
        REQUIRE_THROWS_AS(solver.solve(distributed, x), NeoN::NeoNException);
    }
}
TEMPLATE_TEST_CASE(
    "Vec3 of dual implicit sensitivities - Ginkgo", "[dual][solver]",
    NeoN::ad::Scalar, NeoN::ad::Vec3
)
{
    using D = NeoN::ad::Scalar;
    using V = NeoN::ad::Vec3;
    using M = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const bool zeroPrimal = GENERATE(false, true);
    const bool coupled = GENERATE(false, true);
    INFO(execName);
    INFO("zero primal: " << zeroPrimal << ", coupled: " << coupled);
    std::vector<V> expected {V(1, 2, -1), V(-2, 1, 3), V(3, -1, 2)};
    for (int row = 0; row < 3; ++row)
    {
        for (int c = 0; c < 3; ++c)
        {
            if (zeroPrimal) expected[row][c].value() = 0;
            expected[row][c].deriv(0) = scalar(row - 1) * (c + 1);
            if constexpr (D::nDeriv > 1) expected[row][c].deriv(1) = scalar(2 - row) * (3 - c);
        }
    }
    const std::vector<scalar> base {4, -1, -1, 4, -1, -1, 3};
    const std::vector<localIdx> cols {0, 1, 0, 1, 2, 1, 2};
    const std::vector<localIdx> rows {0, 2, 5, 7};
    std::vector<M> values;
    for (size_t entry = 0; entry < base.size(); ++entry)
    {
        D coefficient(base[entry]);
        coefficient.deriv(0) = entry == 1 || entry == 2 ? scalar(0.5) : scalar(0.25);
        if constexpr (std::is_same_v<M, D>)
        {
            values.push_back(coefficient);
        }
        else
        {
            // Different matrices for x/y/z expose component packing mistakes.
            values.emplace_back(coefficient, scalar(2) * coefficient, scalar(3) * coefficient);
        }
    }
    std::vector<V> rhs(3);
    for (int row = 0; row < 3; ++row)
    {
        for (int entry = rows[row]; entry < rows[row + 1]; ++entry)
        {
            rhs[row] += values[entry] * expected[cols[entry]];
        }
    }
    CSRMatrix<M, localIdx> matrix(
        Vector<M>(exec, values), Vector<localIdx>(exec, cols),
        Vector<localIdx>(exec, rows), Dimensions {3, 3}
    );
    COOMatrix<M, localIdx> boundary(
        Vector<M>(exec, 0), Vector<localIdx>(exec, 0), Vector<localIdx>(exec, 0), Dimensions {0, 0}
    );
    LinearSystem<M, V> system(matrix, Vector<V>(exec, rhs), boundary, Vector<V>(exec, 0));
    V initial(zeroPrimal ? scalar(0) : scalar(0.25));
    for (int c = 0; c < 3; ++c)
    {
        for (int slot = 0; slot < D::nDeriv; ++slot) initial[c].deriv(slot) = scalar(-0.5);
    }
    Vector<V> x(exec, 3, initial);
    const scalar tolerance = std::max(scalar(1e-12), scalar(100) * std::numeric_limits<scalar>::epsilon());
    Solver solver(exec, Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"coupled", coupled},
        {"criteria", Dictionary {{"iteration", 20}, {"relative_residual_norm", tolerance}}}
    });

    SECTION("Primal and every component/derivative")
    {
        const auto stats = solver.solve(system, x);
        const size_t entriesPerPass = std::is_same_v<M, V> && coupled ? 1 : 3;
        REQUIRE(stats.entries.size() == entriesPerPass * (1 + D::nDeriv));
        const auto host = x.copyToHost();
        const auto hostRhs = system.rhs().copyToHost();
        const scalar margin = std::max(scalar(1e-8), scalar(1000) * std::numeric_limits<scalar>::epsilon());
        for (int row = 0; row < 3; ++row)
        {
            for (int c = 0; c < 3; ++c)
            {
                CHECK(host.view()[row][c].value() == Catch::Approx(expected[row][c].value()).margin(margin));
                CHECK(hostRhs.view()[row][c].value() == rhs[row][c].value());
                for (int slot = 0; slot < D::nDeriv; ++slot)
                {
                    CHECK(host.view()[row][c].deriv(slot) == Catch::Approx(expected[row][c].deriv(slot)).margin(margin));
                    CHECK(hostRhs.view()[row][c].deriv(slot) == rhs[row][c].deriv(slot));
                }
            }
        }
    }
    SECTION("Reject invalid size")
    {
        Vector<V> wrongSize(exec, 2);
        REQUIRE_THROWS_AS(solver.solve(system, wrongSize), NeoN::NeoNException);
    }
    SECTION("Reject aliased RHS")
    {
        REQUIRE_THROWS_AS(solver.solve(system, system.rhs()), NeoN::NeoNException);
    }
    SECTION("Reject transform correction without compatible matrix addressing")
    {
        (void)system.ensureDiagCmpt();
        REQUIRE_THROWS_AS(solver.solve(system, x), NeoN::NeoNException);
    }
#ifdef NF_WITH_MPI_SUPPORT
    SECTION("Reject distributed metadata")
    {
        system.commPattern().sendCounts = {0};
        REQUIRE_THROWS_AS(solver.solve(system, x), NeoN::NeoNException);
    }
#endif
}

TEST_CASE("Dual shared-matrix transform correction solve - Ginkgo", "[dual][solver]")
{
    using D = NeoN::ad::Scalar;
    using V = NeoN::ad::Vec3;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO(execName);
    constexpr localIdx n = 4;
    auto mesh = NeoN::create1DUniformMesh(exec, n);
    auto system = NeoN::la::createEmptyLinearSystem<D, V>(mesh);
    D diagonal(10);
    V correction(1, 2, 3), source(6, 5, 4);
    for (int slot = 0; slot < D::nDeriv; ++slot)
    {
        diagonal.deriv(slot) = scalar(0.2) * (slot + 1);
        for (int c = 0; c < 3; ++c)
        {
            correction[c].deriv(slot) = scalar(0.05) * (slot + 1) * (c + 1);
            source[c].deriv(slot) = scalar(0.1) * (slot + 1) * (3 - c);
        }
    }
    auto values = system.matrix().values().view();
    const auto addresses = system.faceToMatrixAddress()->view(system.matrix().rowOffs().view());
    NeoN::parallelFor(exec, {0, n}, NEON_LAMBDA(const localIdx row) {
        values[addresses.diagIdx(row)] = diagonal;
    });
    NeoN::fill(system.ensureDiagCmpt(), correction);
    NeoN::fill(system.rhs(), source);
    Vector<V> x(exec, n);
    const scalar tolerance = std::max(scalar(1e-12), scalar(100) * std::numeric_limits<scalar>::epsilon());
    Solver solver(exec, Dictionary {
        {"solver", std::string("Ginkgo")}, {"type", std::string("solver::Cg")},
        {"criteria", Dictionary {{"iteration", 20}, {"relative_residual_norm", tolerance}}}
    });
    const auto stats = solver.solve(system, x);
    REQUIRE(stats.entries.size() == static_cast<size_t>(3 * (1 + D::nDeriv)));
    const auto host = x.copyToHost();
    const scalar margin = std::max(scalar(1e-8), scalar(1000) * std::numeric_limits<scalar>::epsilon());
    for (localIdx row = 0; row < n; ++row)
    {
        for (int c = 0; c < 3; ++c)
        {
            const D expected = source[c] / (diagonal - correction[c]);
            REQUIRE(host.view()[row][c].value() == Catch::Approx(expected.value()).margin(margin));
            for (int slot = 0; slot < D::nDeriv; ++slot)
            {
                REQUIRE(host.view()[row][c].deriv(slot) == Catch::Approx(expected.deriv(slot)).margin(margin));
            }
        }
    }
}
#endif
