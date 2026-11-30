# SPDX-FileCopyrightText: 2026 NeoN authors
# SPDX-License-Identifier: MIT

import numpy as np
import pytest
import neon


def test_dual_scalar_and_host_vector(executor):
    _, execution = executor
    dual = neon.DualScalar
    x = dual(2.0, 0)
    y = x * x + 3.0 * x - 1.0
    assert y.value() == 9.0
    assert y.deriv(0) == 7.0
    assert dual(2.0).deriv(0) == 0.0
    with pytest.raises(IndexError):
        dual(1.0, neon.ad_n_derivatives)
    vector = neon.DualVector(execution, 2, x)
    neon.fill(vector, x + 1.0)
    np.testing.assert_allclose(vector.values(), [3.0, 3.0])
    np.testing.assert_allclose(vector.derivatives(0), [1.0, 1.0])
    if isinstance(execution, neon.GPUExecutor):
        vector = vector.copy_to_host()
    vector[0] = y
    assert vector[0].deriv(0) == 7.0
    with pytest.raises(IndexError):
        vector[2]
    unavailable = neon.Dictionary()
    unavailable.insert_string("solver", "missing_backend")
    with pytest.raises(ValueError, match="unavailable"):
        neon.LinearSolver(execution, unavailable)


@pytest.mark.parametrize("source", [0.0, 20.0])
def test_steady_diffusion_native_tangent(executor, source):
    _, execution = executor
    if isinstance(execution, neon.GPUExecutor):
        pytest.skip("The notebook assembly helper writes RHS entries on the host")
    criteria = neon.Dictionary()
    criteria.insert_int("iteration", 100)
    criteria.insert_double("relative_residual_norm", 1e-13)
    settings = neon.Dictionary()
    settings.insert_string("solver", "Ginkgo")
    settings.insert_string("type", "solver::Cg")
    settings.insert_dict("criteria", criteria)
    try:
        solver = neon.LinearSolver(execution, settings)
    except ValueError as error:
        if "Linear-solver backend is unavailable: Ginkgo" in str(error):
            pytest.skip("The diffusion solve requires NeoN_WITH_GINKGO=ON")
        raise

    def temperature(k, active):
        component = neon.DualScalar if active else float
        mesh = neon.create_2d_uniform_mesh(execution, 4, 4)
        volumes = np.asarray(mesh.cell_volumes.copy_to_host()).copy()
        bcs = neon.fixed_value_volume_bcs(mesh, [component(v) for v in [1, 0, 0, 0]])
        field = (neon.DualVolumeField if active else neon.ScalarVolumeField)(
            execution, "T", mesh, bcs)
        gamma = (neon.DualSurfaceField if active else neon.ScalarSurfaceField)(
            execution, "k", mesh)
        system = (neon.create_empty_linear_system_dual if active
                  else neon.create_empty_linear_system_scalar)(mesh)
        neon.fill(field.internal_vector(), component(0))
        field.correct_boundary_conditions()
        neon.fill(gamma.internal_vector(), k)
        neon.fill(gamma.boundary_data_value(), k)
        laplacian = -1.0 * neon.imp.laplacian(gamma, field)
        laplacian.read(neon.TokenList(["Gauss", "linear", "uncorrected"]))
        laplacian.implicit_operation(system)
        rhs = system.rhs()
        for cell, volume in enumerate(volumes):
            rhs[cell] = rhs[cell] + float(source * volume)
        solver.solve(system, field.internal_vector())
        assert max(neon.linear_residuals(system, field.internal_vector())) < 1e-10
        if active:
            return np.array(field.internal_vector().values()), np.array(
                field.internal_vector().derivatives(0))
        return np.asarray(field.internal_vector().copy_to_host()).copy()

    k, h = 2.0, 1e-4
    values, derivative = temperature(neon.DualScalar(k, 0), True)
    np.testing.assert_allclose(values, temperature(k, False), atol=1e-11)
    finite_difference = (temperature(k + h, False) - temperature(k - h, False)) / (2 * h)
    np.testing.assert_allclose(derivative, finite_difference, rtol=1e-6, atol=1e-8)
    if source == 0.0:
        np.testing.assert_allclose(derivative, 0.0, atol=1e-11)
    else:
        assert np.max(np.abs(derivative)) > 1e-3
