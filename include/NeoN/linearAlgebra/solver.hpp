// SPDX-FileCopyrightText: 2025 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#pragma once

#include "NeoN/core/input.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/dual.hpp"
#include "NeoN/core/runtimeSelectionFactory.hpp"
#include "NeoN/linearAlgebra/distributedMatrixApply.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/operators.hpp"
#endif

namespace NeoN::la
{

struct SolverStatsEntry
{
    size_t numIter;
    scalar initResNorm;
    scalar finalResNorm;
    scalar solveTime;
};

/* @brief A helper to collect statistics of the solver */
struct SolverStats
{
    std::vector<SolverStatsEntry> entries;

    SolverStats() : entries() {}

    SolverStats(size_t numIter, scalar initResNorm, scalar finalResNorm, scalar solveTime)
        : entries({SolverStatsEntry {numIter, initResNorm, finalResNorm, solveTime}})
    {}

    SolverStats(SolverStatsEntry entry) : entries({entry}) {}
};

/* @class SolverFactory
**
*/
class SolverFactory :
    public RuntimeSelectionFactory<SolverFactory, Parameters<const Executor&, const Dictionary&>>
{
public:

    static std::unique_ptr<SolverFactory> create(const Executor& exec, const Dictionary& dict)
    {
        auto key = dict.get<std::string>("solver");
        SolverFactory::keyExistsOrError(key);
        return SolverFactory::table().at(key)(exec, dict);
    }

    static std::string name() { return "SolverFactory"; }

    SolverFactory(const Executor& exec) : exec_(exec) {};

    virtual SolverStats
    solve(const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>&, Vector<scalar>&)
        const = 0;

    virtual SolverStats
    solve(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>&, Vector<Vec3>&) const = 0;

    virtual SolverStats
    solve(const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&, Vector<Vec3>&)
        const
    {
        NF_THROW("solve(scalar matrix, Vec3 rhs) not implemented for this solver");
    }

#ifdef NF_WITH_MPI_SUPPORT
    virtual SolverStats
    solveDist(const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>&, Vector<scalar>&)
        const
    {
        NF_THROW("solveDist not implemented for this solver");
    }

    virtual SolverStats
    solveDist(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>&, Vector<Vec3>&) const
    {
        NF_THROW("solveDist not implemented for this solver");
    }

    virtual SolverStats
    solveDist(const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&, Vector<Vec3>&)
        const
    {
        NF_THROW("solveDist(scalar matrix, Vec3 rhs) not implemented for this solver");
    }
#endif

    // Pure virtual function for cloning
    virtual std::unique_ptr<SolverFactory> clone() const = 0;

protected:

    const Executor exec_;
};

class Solver
{

public:

    Solver(const Solver& solver)
        : exec_(solver.exec_), solverInstance_(solver.solverInstance_->clone()) {};

    Solver(Solver&& solver)
        : exec_(solver.exec_), solverInstance_(std::move(solver.solverInstance_)) {};

    Solver(const Executor& exec, std::unique_ptr<SolverFactory> solverInstance)
        : exec_(exec), solverInstance_(std::move(solverInstance)) {};

    Solver(const Executor& exec, const Dictionary& dict)
        : exec_(exec), solverInstance_(SolverFactory::create(exec, dict)) {};

    SolverStats solve(
        const LinearSystem<scalar, scalar, CSRMatrix<scalar, localIdx>>& ls, Vector<scalar>& field
    ) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

    /// @brief Solve A x = b and A_0 x_k = b_k - A_k x_0 using the scalar backend.
    /// Statistics are ordered primal first, followed by each derivative slot.
    /// Distributed systems use the passive MPI solver and a distributed tangent product.
    template<int NDeriv>
    SolverStats solve(
        const LinearSystem<Dual<scalar, NDeriv>>& ls,
        Vector<Dual<scalar, NDeriv>>& field
    ) const
    {
        const char* error = nullptr;
        if (ls.exec() != field.exec() || ls.exec() != exec_
            || field.size() != ls.rhs().size()
            || ls.matrix().sparsity()->dimension().cols != field.size())
        {
            error = "Dual solve requires a square system and matching solution size/executor";
        }
        else if (field.size() > 0 && field.data() == ls.rhs().data())
        {
            error = "Dual solve requires separate RHS and solution storage";
        }
        else if (ls.diagCmpt())
        {
            error = "Dual scalar solve does not support vector component diagonal corrections";
        }
        validateDualSolve(ls, error);

        // Share immutable sparsity, but keep all numeric storage separate from ls.
        LinearSystem<scalar> primalSystem(
            CSRMatrix<scalar, localIdx>(
                primalValues(ls.matrix().values()), ls.matrix().sparsity(),
                ls.faceToMatrixAddress()
            ),
            primalValues(ls.rhs()),
            COOMatrix<scalar, localIdx>(
                primalValues(ls.offDiagonalMatrix().values()), ls.offDiagonalMatrix().sparsity()
            ),
            COOMatrix<scalar, localIdx>(
                primalValues(ls.boundaryMatrix().values()), ls.boundaryMatrix().sparsity()
            ),
            primalValues(ls.boundaryRhs())
        );
#ifdef NF_WITH_MPI_SUPPORT
        primalSystem.commPattern() = ls.commPattern();
        const bool distributed = !ls.commPattern().sendCounts.empty();
        detail::DistributedApplyCache tangentCache;
#endif
        auto primalSolution = primalValues(field);
        auto stats = solve(primalSystem, primalSolution);
        auto output = field.view();
        const auto x0 = primalSolution.view();
        parallelFor(
            exec_, {0, field.size()},
            NEON_LAMBDA(const localIdx i) { output[i].value() = x0[i]; },
            "storeDualPrimalSolution"
        );

        const auto matrix = ls.matrix().view();
        const auto rhs = ls.rhs().view();
        auto tangentRhs = primalSystem.rhs().view();
        Vector<scalar> tangentSolution(exec_, field.size());
        auto xk = tangentSolution.view();
        for (int slot = 0; slot < NDeriv; ++slot)
        {
#ifdef NF_WITH_MPI_SUPPORT
            if (distributed)
            {
                formDistributedTangentRhs(
                    ls, field, slot, primalSolution, primalSystem.rhs(), tangentSolution, tangentCache
                );
            }
            else
#endif
            parallelFor(
                exec_, {0, field.size()},
                NEON_LAMBDA(const localIdx row) {
                    scalar value = rhs[row].deriv(slot);
                    for (localIdx entry = matrix.sparsity.rowOffs[row];
                         entry < matrix.sparsity.rowOffs[row + 1]; ++entry)
                    {
                        value -= matrix.values[entry].deriv(slot)
                            * x0[matrix.sparsity.colIdxs[entry]];
                    }
                    tangentRhs[row] = value;
                    xk[row] = output[row].deriv(slot);
                },
                "formDualTangentSystem"
            );
            // A_0 is unchanged; boundary derivatives are already included in b_k.
            auto tangentStats = solve(primalSystem, tangentSolution);
            stats.entries.insert(
                stats.entries.end(), tangentStats.entries.begin(), tangentStats.entries.end()
            );
            parallelFor(
                exec_, {0, field.size()},
                NEON_LAMBDA(const localIdx i) { output[i].deriv(slot) = xk[i]; },
                "storeDualTangentSolution"
            );
        }
        return stats;
    }

    /// @brief Solve vectors of duals using existing passive Vec3 backend passes.
    /// Matrix entries may be shared dual scalars or componentwise dual vectors.
    /// Statistics are grouped by pass (primal, then derivative slots); the number
    /// of entries per pass follows the selected backend's vector-solve mode.
    /// Shared matrices also support per-component transform-BC diagonal corrections.
    template<int NDeriv, typename MatrixValue>
        requires(
            std::is_same_v<MatrixValue, Dual<scalar, NDeriv>>
            || std::is_same_v<MatrixValue, Vec3T<Dual<scalar, NDeriv>>>
        )
    SolverStats solve(
        const LinearSystem<MatrixValue, Vec3T<Dual<scalar, NDeriv>>>& ls,
        Vector<Vec3T<Dual<scalar, NDeriv>>>& field
    ) const
    {
        const char* error = nullptr;
        if (ls.exec() != field.exec() || ls.exec() != exec_
            || field.size() != ls.rhs().size()
            || ls.matrix().sparsity()->dimension().cols != field.size())
        {
            error = "Dual vector solve requires a square system and matching solution size/executor";
        }
        else if (field.size() > 0 && field.data() == ls.rhs().data())
        {
            error = "Dual vector solve requires separate RHS and solution storage";
        }
        const bool hasDiagonalCorrection = ls.diagCmpt() && ls.diagCmpt()->size() > 0;
        bool useDiagonalCorrection = hasDiagonalCorrection;
#ifdef NF_WITH_MPI_SUPPORT
        const bool distributed = !ls.commPattern().sendCounts.empty();
        if (distributed)
        {
            mpi::allReduce(useDiagonalCorrection, mpi::ReduceOp::Lor, ls.commPattern().env.comm());
        }
        detail::DistributedApplyCache tangentCache;
#endif
        if (useDiagonalCorrection)
        {
            if constexpr (!std::is_same_v<MatrixValue, Dual<scalar, NDeriv>>)
            {
                error = "Dual transform-BC corrections require a shared scalar coefficient matrix";
            }
            else if (ls.rhs().size() == 0)
            {
                error = "Dual transform-BC corrections require owned rows on every MPI rank";
            }
            else if (!ls.faceToMatrixAddress()
                     || (hasDiagonalCorrection
                         && (ls.diagCmpt()->size() != field.size() || ls.diagCmpt()->exec() != exec_)))
            {
                error = "Dual transform-BC corrections require matching size/executor and diagonal addressing";
            }
        }
        validateDualSolve(ls, error);

        using PrimalMatrixValue = std::conditional_t<
            std::is_same_v<MatrixValue, Dual<scalar, NDeriv>>, scalar, Vec3>;
        LinearSystem<PrimalMatrixValue, Vec3> primalSystem(
            CSRMatrix<PrimalMatrixValue, localIdx>(
                primalValues(ls.matrix().values()), ls.matrix().sparsity(),
                ls.faceToMatrixAddress()
            ),
            primalValues(ls.rhs()),
            COOMatrix<PrimalMatrixValue, localIdx>(
                primalValues(ls.offDiagonalMatrix().values()), ls.offDiagonalMatrix().sparsity()
            ),
            COOMatrix<PrimalMatrixValue, localIdx>(
                primalValues(ls.boundaryMatrix().values()), ls.boundaryMatrix().sparsity()
            ),
            primalValues(ls.boundaryRhs())
        );
#ifdef NF_WITH_MPI_SUPPORT
        primalSystem.commPattern() = ls.commPattern();
#endif
        if (useDiagonalCorrection)
        {
            auto& diagonal = primalSystem.ensureDiagCmpt();
            if (hasDiagonalCorrection) diagonal = primalValues(*ls.diagCmpt());
        }
        auto primalSolution = primalValues(field);
        auto stats = solve(primalSystem, primalSolution);
        auto output = field.view();
        const auto x0 = primalSolution.view();
        parallelFor(
            exec_, {0, field.size()},
            NEON_LAMBDA(const localIdx i) {
                for (int c = 0; c < 3; ++c) output[i][c].value() = x0[i][c];
            },
            "storeDualVectorPrimalSolution"
        );

        const auto matrix = ls.matrix().view();
        const auto rhs = ls.rhs().view();
        auto tangentRhs = primalSystem.rhs().view();
        Vector<Vec3> tangentSolution(exec_, field.size());
        auto xk = tangentSolution.view();
        const auto diagonalCorrection = ls.diagCmpt()
            ? ls.diagCmpt()->view() : View<Vec3T<Dual<scalar, NDeriv>>> {};
        for (int slot = 0; slot < NDeriv; ++slot)
        {
#ifdef NF_WITH_MPI_SUPPORT
            if (distributed)
            {
                formDistributedTangentRhs(
                    ls, field, slot, primalSolution, primalSystem.rhs(), tangentSolution, tangentCache
                );
            }
            else
#endif
            parallelFor(
                exec_, {0, field.size()},
                NEON_LAMBDA(const localIdx row) {
                    Vec3 value;
                    for (int c = 0; c < 3; ++c)
                    {
                        value[c] = rhs[row][c].deriv(slot);
                        xk[row][c] = output[row][c].deriv(slot);
                        // The backend solves (A - diag(D_c)) x_c = b_c.
                        if (hasDiagonalCorrection)
                        {
                            value[c] += diagonalCorrection[row][c].deriv(slot) * x0[row][c];
                        }
                    }
                    for (localIdx entry = matrix.sparsity.rowOffs[row];
                         entry < matrix.sparsity.rowOffs[row + 1]; ++entry)
                    {
                        const auto column = matrix.sparsity.colIdxs[entry];
                        if constexpr (std::is_same_v<PrimalMatrixValue, scalar>)
                        {
                            value -= matrix.values[entry].deriv(slot) * x0[column];
                        }
                        else
                        {
                            for (int c = 0; c < 3; ++c)
                            {
                                value[c] -= matrix.values[entry][c].deriv(slot) * x0[column][c];
                            }
                        }
                    }
                    tangentRhs[row] = value;
                },
                "formDualVectorTangentSystem"
            );
            auto tangentStats = solve(primalSystem, tangentSolution);
            stats.entries.insert(
                stats.entries.end(), tangentStats.entries.begin(), tangentStats.entries.end()
            );
            parallelFor(
                exec_, {0, field.size()},
                NEON_LAMBDA(const localIdx i) {
                    for (int c = 0; c < 3; ++c) output[i][c].deriv(slot) = xk[i][c];
                },
                "storeDualVectorTangentSolution"
            );
        }
        return stats;
    }

    SolverStats
    solve(const LinearSystem<Vec3, Vec3, CSRMatrix<Vec3, localIdx>>& ls, Vector<Vec3>& field) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

    /// @brief Solve a system with a scalar matrix and Vec3 right-hand side (segregated vector
    ///        solve). Dispatches to the distributed backend when the linear system carries a
    ///        non-empty communication pattern, otherwise solves locally.
    SolverStats solve(
        const LinearSystem<scalar, Vec3, CSRMatrix<scalar, localIdx>, COOMatrix<scalar, localIdx>>&
            ls,
        Vector<Vec3>& field
    ) const
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty()) return solverInstance_->solveDist(ls, field);
#endif
        return solverInstance_->solve(ls, field);
    }

private:

    template<typename M, typename V>
    static void validateDualSolve(const LinearSystem<M, V>& ls, const char* error)
    {
#ifdef NF_WITH_MPI_SUPPORT
        if (!ls.commPattern().sendCounts.empty())
        {
#if !NF_WITH_GINKGO
            NF_THROW("Distributed dual solve requires Ginkgo support");
#endif
            bool invalid = error != nullptr;
            mpi::allReduce(invalid, mpi::ReduceOp::Lor, ls.commPattern().env.comm());
            if (invalid) NF_THROW(error ? error : "Invalid dual solve input on another MPI rank");
            return;
        }
#endif
        if (error) NF_THROW(error);
        if (ls.offDiagonalMatrix().values().size() != 0)
        {
            NF_THROW("Dual solve requires a communication pattern for off-process contributions");
        }
    }

#ifdef NF_WITH_MPI_SUPPORT
    template<typename M, typename V, typename W>
    static void formDistributedTangentRhs(
        const LinearSystem<M, V>& ls, const Vector<V>& field, int slot,
        const Vector<W>& primalSolution, Vector<W>& rhs, Vector<W>& guess,
        detail::DistributedApplyCache& cache
    )
    {
        detail::applyDistributedSlot(ls, slot, primalSolution, rhs, cache);
        const auto initial = field.view();
        const auto dualRhs = ls.rhs().view();
        const auto tangentRhs = rhs.view();
        const auto tangentGuess = guess.view();
        parallelFor(
            ls.exec(), field.range(),
            NEON_LAMBDA(localIdx row) {
                tangentRhs[row] = detail::slotValue(dualRhs[row], slot) - tangentRhs[row];
                tangentGuess[row] = detail::slotValue(initial[row], slot);
            },
            "formDistributedTangentRhs"
        );
    }
#endif

    template<int NDeriv>
    static Vector<Vec3> primalValues(const Vector<Vec3T<Dual<scalar, NDeriv>>>& values)
    {
        Vector<Vec3> result(values.exec(), values.size());
        const auto input = values.view();
        auto output = result.view();
        parallelFor(
            values.exec(), {0, values.size()},
            NEON_LAMBDA(const localIdx i) {
                for (int c = 0; c < 3; ++c) output[i][c] = input[i][c].value();
            },
            "extractDualVectorPrimalValues"
        );
        return result;
    }

    template<int NDeriv>
    static Vector<scalar> primalValues(const Vector<Dual<scalar, NDeriv>>& values)
    {
        Vector<scalar> result(values.exec(), values.size());
        const auto input = values.view();
        auto output = result.view();
        parallelFor(
            values.exec(), {0, values.size()},
            NEON_LAMBDA(const localIdx i) { output[i] = input[i].value(); },
            "extractDualPrimalValues"
        );
        return result;
    }

    const Executor exec_;
    std::unique_ptr<SolverFactory> solverInstance_;
};

}
