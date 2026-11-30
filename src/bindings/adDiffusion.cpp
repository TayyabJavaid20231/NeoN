// SPDX-FileCopyrightText: 2026 NeoN authors
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "NeoN/ad/scalar.hpp"
#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoN::bindings
{
namespace
{
namespace fv = finiteVolume::cellCentred;
using D = ad::Scalar;

void checkSlot(int slot)
{
    if (slot < 0 || slot >= D::nDeriv) throw nb::index_error("Derivative slot out of range");
}

void checkIndex(const Vector<D>& vector, localIdx i)
{
    if (std::holds_alternative<GPUExecutor>(vector.exec()))
        throw nb::value_error("Indexing requires a host vector; use copy_to_host first");
    if (i < 0 || i >= vector.size()) throw nb::index_error();
}

template<typename T>
std::vector<fv::VolumeBoundary<T>> fixedValueBCs(
    const UnstructuredMesh& mesh, const std::vector<T>& values)
{
    if (values.size() != static_cast<size_t>(mesh.nBoundaries()))
        throw nb::value_error("Provide one fixed value per mesh boundary patch");
    std::vector<fv::VolumeBoundary<T>> result;
    for (localIdx patch = 0; patch < mesh.nBoundaries(); ++patch)
        result.emplace_back(mesh, Dictionary {
            {"type", std::string("fixedValue")}, {"fixedValue", values[patch]}
        }, patch);
    return result;
}
} // namespace

void registerADDiffusion(nb::module_& m)
{
    nb::class_<D>(m, "DualScalar")
        .def(nb::init<scalar>(), "value"_a = scalar(0))
        .def("__init__", [](D* self, scalar value, int slot) {
            checkSlot(slot);
            new (self) D(value, slot);
        }, "value"_a, "slot"_a)
        .def("value", [](const D& value) { return value.value(); })
        .def("deriv", [](const D& value, int slot) { checkSlot(slot); return value.deriv(slot); },
             "slot"_a = 0)
        .def(nb::self + nb::self).def(nb::self - nb::self)
        .def(nb::self * nb::self).def(nb::self / nb::self)
        .def(nb::self + scalar()).def(scalar() + nb::self)
        .def(nb::self - scalar()).def(scalar() - nb::self)
        .def(nb::self * scalar()).def(scalar() * nb::self)
        .def(nb::self / scalar()).def(scalar() / nb::self)
        .def(-nb::self);
    m.attr("ad_n_derivatives") = D::nDeriv;

    nb::class_<Vector<D>>(m, "DualVector")
        .def(nb::init<const Executor&, localIdx, D>(), "exec"_a, "size"_a, "value"_a = D(0))
        .def("size", &Vector<D>::size)
        .def("__len__", &Vector<D>::size)
        .def("__getitem__", [](const Vector<D>& vector, localIdx i) {
            checkIndex(vector, i); return vector.view()[i];
        })
        .def("__setitem__", [](Vector<D>& vector, localIdx i, D value) {
            checkIndex(vector, i); vector.view()[i] = value;
        })
        .def("copy_to_host", [](const Vector<D>& vector) { return vector.copyToHost(); })
        .def("values", [](const Vector<D>& vector) {
            const auto host = vector.copyToHost();
            std::vector<scalar> result(static_cast<size_t>(host.size()));
            for (localIdx i = 0; i < host.size(); ++i) result[i] = host.view()[i].value();
            return result;
        })
        .def("derivatives", [](const Vector<D>& vector, int slot) {
            checkSlot(slot);
            const auto host = vector.copyToHost();
            std::vector<scalar> result(static_cast<size_t>(host.size()));
            for (localIdx i = 0; i < host.size(); ++i) result[i] = host.view()[i].deriv(slot);
            return result;
        }, "slot"_a = 0);

    nb::class_<fv::VolumeBoundary<D>>(m, "DualVolumeBoundary");
    nb::class_<fv::VolumeField<D>>(m, "DualVolumeField")
        .def(nb::init<const Executor&, std::string, const UnstructuredMesh&,
                      const std::vector<fv::VolumeBoundary<D>>&>(),
             "exec"_a, "name"_a, "mesh"_a, "boundary_conditions"_a, nb::keep_alive<1, 4>())
        .def("internal_vector", [](fv::VolumeField<D>& field) -> Vector<D>& {
            return field.internalVector();
        }, nb::rv_policy::reference_internal)
        .def("correct_boundary_conditions", nb::overload_cast<>(
            &fv::VolumeField<D>::correctBoundaryConditions));

    nb::class_<fv::SurfaceField<D>>(m, "DualSurfaceField")
        .def("__init__", [](fv::SurfaceField<D>* field, const Executor& exec,
                             std::string name, const UnstructuredMesh& mesh) {
            new (field) fv::SurfaceField<D>(exec, std::move(name), mesh,
                fv::createCalculatedBCs<fv::SurfaceBoundary<D>>(mesh));
        }, "exec"_a, "name"_a, "mesh"_a, nb::keep_alive<1, 4>())
        .def("internal_vector", [](fv::SurfaceField<D>& field) -> Vector<D>& {
            return field.internalVector();
        }, nb::rv_policy::reference_internal)
        .def("boundary_data_value", [](fv::SurfaceField<D>& field) -> Vector<D>& {
            return field.boundaryData().value();
        }, nb::rv_policy::reference_internal);

    m.def("fill", [](Vector<D>& vector, D value) { NeoN::fill(vector, value); });
    m.def("fixed_value_volume_bcs", &fixedValueBCs<scalar>, "mesh"_a, "values"_a);
    m.def("fixed_value_volume_bcs", &fixedValueBCs<D>, "mesh"_a, "values"_a);
    m.def("create_2d_uniform_mesh", &create2DUniformMesh,
          "exec"_a, "nx"_a, "ny"_a, "Lx"_a = scalar(1), "Ly"_a = scalar(1));
}
} // namespace NeoN::bindings
