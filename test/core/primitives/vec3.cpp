// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors
//
// SPDX-License-Identifier: MIT

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include <catch2/catch_session.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators_all.hpp>

#include "NeoN/NeoN.hpp"
#include "NeoN/ad/vec3.hpp"
#include "catch2_common.hpp"

#include <type_traits>

static_assert(sizeof(NeoN::Vec3) == 3 * sizeof(NeoN::scalar));
static_assert(std::is_standard_layout_v<NeoN::Vec3>);
static_assert(std::is_trivially_copyable_v<NeoN::Vec3>);
static_assert(!std::is_constructible_v<NeoN::Vec3, NeoN::ad::Vec3>);
static_assert(std::is_convertible_v<NeoN::Vec3, NeoN::ad::Vec3>);

TEST_CASE("Primitives")
{

    SECTION("Vec3")
    {
        SECTION("CPU")
        {
            NeoN::Vec3 a(1.0, 2.0, 3.0);
            REQUIRE(a(0) == 1.0);
            REQUIRE(a(1) == 2.0);
            REQUIRE(a(2) == 3.0);

            NeoN::Vec3 b(1.0, 2.0, 3.0);
            REQUIRE(a == b);

            NeoN::Vec3 c(2.0, 4.0, 6.0);

            REQUIRE(a + b == c);

            REQUIRE((a - b) == NeoN::Vec3(0.0, 0.0, 0.0));

            a += b;
            REQUIRE(a == c);

            a -= b;
            REQUIRE(a == b);
            a *= 2;
            REQUIRE(a == c);
            a = b;

            REQUIRE(a == b);

            NeoN::Vec3 d(4.0, 8.0, 12.0);
            REQUIRE((a + a + a + a) == d);
            REQUIRE((4 * a) == d);
            REQUIRE((a * 4) == d);
            REQUIRE((a + 3 * a) == d);
            REQUIRE((a + 2 * a + a) == d);
        }
    }

    SECTION("Vec3", "[Traits]")
    {

        auto one = NeoN::one<NeoN::Vec3>();

        REQUIRE(one(0) == 1.0);
        REQUIRE(one(1) == 1.0);
        REQUIRE(one(2) == 1.0);

        auto zero = NeoN::zero<NeoN::Vec3>();

        REQUIRE(zero(0) == 0.0);
        REQUIRE(zero(1) == 0.0);
        REQUIRE(zero(2) == 0.0);
    }
}

TEST_CASE("Vec3 with dual components", "[dual][vec3]")
{
    using namespace NeoN;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    INFO(execName);
    ad::Vec3 a(2, 3, 6);
    ad::Scalar scale(2);
    for (int slot = 0; slot < ad::Scalar::nDeriv; ++slot)
    {
        scale.deriv(slot) = scalar(-0.2) * (slot + 1);
        for (int c = 0; c < 3; ++c) a[c].deriv(slot) = scalar(0.5) * (slot + 1) * (c + 1);
    }
    const Vec3 passive(1, -2, scalar(0.5));
    Vector<ad::Vec3> results(exec, 10);
    Vector<ad::Scalar> scalarResults(exec, 2);
    auto out = results.view();
    auto scalarOut = scalarResults.view();
    parallelFor(exec, {0, 1}, NEON_LAMBDA(const localIdx) {
        out[0] = a + passive;
        out[1] = passive - a;
        out[2] = a * scale;
        out[3] = scale * passive;
        out[4] = a / scale;
        out[5] = a * passive;
        out[6] = -a;
        out[7] = a;
        out[7] += passive;
        out[7] -= passive;
        out[7] *= scale;
        out[7] /= scale;
        out[8] = inv(a);
        out[9] = one<ad::Vec3>() + zero<ad::Vec3>();
        scalarOut[0] = a & passive;
        scalarOut[1] = mag(a);
    });
    const auto host = results.copyToHost();
    const auto scalarHost = scalarResults.copyToHost();
    const scalar margin = scalar(1e-5);
    const Vec3 primal(2, 3, 6);
    const Vec3 values[] = {
        primal + passive, passive - primal, primal * scalar(2), scalar(2) * passive,
        primal / scalar(2), primal * passive, -primal, primal, inv(primal), Vec3(1)
    };
    for (int slot = 0; slot < ad::Scalar::nDeriv; ++slot)
    {
        const Vec3 d(a[0].deriv(slot), a[1].deriv(slot), a[2].deriv(slot));
        const scalar ds = scale.deriv(slot);
        const Vec3 derivatives[] = {
            d, -d, d * scalar(2) + primal * ds, passive * ds,
            d / scalar(2) - primal * (ds / scalar(4)), d * passive, -d, d,
            Vec3(-d[0] / scalar(4), -d[1] / scalar(9), -d[2] / scalar(36)), Vec3(0)
        };
        for (int operation = 0; operation < 10; ++operation)
        {
            for (int c = 0; c < 3; ++c)
            {
                CHECK(host.view()[operation][c].value() == Catch::Approx(values[operation][c]).margin(margin));
                CHECK(host.view()[operation][c].deriv(slot) == Catch::Approx(derivatives[operation][c]).margin(margin));
            }
        }
        CHECK(scalarHost.view()[0].deriv(slot) == Catch::Approx(d & passive).margin(margin));
        CHECK(scalarHost.view()[1].deriv(slot) == Catch::Approx((primal & d) / scalar(7)).margin(margin));
    }
    CHECK(scalarHost.view()[0].value() == Catch::Approx(primal & passive).margin(margin));
    CHECK(scalarHost.view()[1].value() == Catch::Approx(7).margin(margin));

    // Exercise compiled container arithmetic and component extraction/packing.
    Vector<ad::Vec3> field(exec, 3, a);
    auto scaled = field * scalar(2);
    auto sum = scaled + field;
    const auto component = getComponent<1>(sum);
    setComponent<2>(component, sum);
    const auto hostSum = sum.copyToHost();
    for (int i = 0; i < 3; ++i)
    {
        CHECK(hostSum.view()[i][2].value() == Catch::Approx(9).margin(margin));
        for (int slot = 0; slot < ad::Scalar::nDeriv; ++slot)
        {
            CHECK(hostSum.view()[i][2].deriv(slot) == Catch::Approx(3 * a[1].deriv(slot)).margin(margin));
        }
    }
}
