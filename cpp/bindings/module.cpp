// commoditiesq._core: the C++ kernels, exposed with nanobind.
//
// Each kernel has a pure-Python oracle in tests/reference/ that it matches
// bit for bit.

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "cq/hamilton.hpp"
#include "cq/kalman.hpp"
#include "cq/lsmc.hpp"

namespace nb = nanobind;

using In = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using InI = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using InI2 = nb::ndarray<const std::int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Out1 = nb::ndarray<nb::numpy, double, nb::ndim<1>>;
using Out2 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

static void expect_shape(const In &a, const char *name, std::initializer_list<std::size_t> shape,
                         const char *kernel = "kalman_filter") {
    bool ok = a.ndim() == shape.size();
    std::size_t i = 0;
    for (std::size_t n : shape) ok = ok && a.shape(i++) == n;
    if (!ok) throw nb::value_error((std::string(kernel) + ": wrong shape for " + name).c_str());
}

static nb::tuple kalman_filter(In y, In Z, In d, In A, In c, In Q, In h, In x0, In P0) {
    if (y.ndim() != 2 || x0.ndim() != 1) throw nb::value_error("kalman_filter: wrong shape for y or x0");
    const std::size_t T = y.shape(0), m = y.shape(1), k = x0.shape(0);
    expect_shape(Z, "Z", {T, m, k});
    expect_shape(d, "d", {T, m});
    expect_shape(A, "A", {T, k, k});
    expect_shape(c, "c", {T, k});
    expect_shape(Q, "Q", {T, k, k});
    expect_shape(h, "h", {m});
    expect_shape(P0, "P0", {k, k});

    double *filtered = new double[T * k];
    double ll;
    {
        nb::gil_scoped_release release;
        ll = cq::kalman_filter(y.data(), Z.data(), d.data(), A.data(), c.data(), Q.data(), h.data(), x0.data(),
                               P0.data(), T, m, k, filtered);
    }
    nb::capsule owner(filtered, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    return nb::make_tuple(ll, Out2(filtered, {T, k}, owner));
}

static nb::tuple hamilton_filter(In logeta, In P, In pi0) {
    if (logeta.ndim() != 2) throw nb::value_error("hamilton_filter: wrong shape for logeta");
    const std::size_t T = logeta.shape(0), K = logeta.shape(1);
    expect_shape(P, "P", {K, K}, "hamilton_filter");
    expect_shape(pi0, "pi0", {K}, "hamilton_filter");

    double *filtered = new double[T * K];
    double ll;
    {
        nb::gil_scoped_release release;
        ll = cq::hamilton_filter(logeta.data(), P.data(), pi0.data(), T, K, filtered);
    }
    nb::capsule owner(filtered, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    return nb::make_tuple(ll, Out2(filtered, {T, K}, owner));
}

static Out1 lsmc_inventory(In S, In F0, In df, In v, InI2 up, InI2 down, InI lo, InI hi, std::int64_t i0,
                           double cost_in, double cost_out, int degree, double ridge, double trade, double buy,
                           In pay) {
    if (S.ndim() != 2) throw nb::value_error("lsmc_inventory: wrong shape for S");
    const std::size_t n = S.shape(0), T = S.shape(1), L = v.shape(0);
    expect_shape(F0, "F0", {T}, "lsmc_inventory");
    expect_shape(df, "df", {T}, "lsmc_inventory");
    expect_shape(v, "v", {L}, "lsmc_inventory");
    expect_shape(pay, "pay", {L}, "lsmc_inventory");
    if (up.shape(0) != T || down.shape(0) != T || up.shape(1) != L || down.shape(1) != L ||
        lo.shape(0) != T + 1 || hi.shape(0) != T + 1)
        throw nb::value_error("lsmc_inventory: wrong shape for up/down/lo/hi");
    if (degree < 0 || degree > 8) throw nb::value_error("lsmc_inventory: degree must be 0-8");
    for (std::size_t t = 0; t <= T; t++)
        if (lo.data()[t] < 0 || hi.data()[t] >= static_cast<std::int64_t>(L) || lo.data()[t] > hi.data()[t])
            throw nb::value_error("lsmc_inventory: lo/hi outside the grid");
    if (i0 < lo.data()[0] || i0 > hi.data()[0]) throw nb::value_error("lsmc_inventory: i0 outside lo/hi");

    double *out = new double[n];
    {
        nb::gil_scoped_release release;
        cq::lsmc_inventory(S.data(), F0.data(), df.data(), v.data(), up.data(), down.data(), lo.data(), hi.data(),
                           n, T, L, i0, cost_in, cost_out, degree, ridge, trade, buy, pay.data(), out);
    }
    nb::capsule owner(out, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    return Out1(out, {n}, owner);
}

NB_MODULE(_core, m) {
    m.doc() = "CommoditiesQ C++ kernels.";
    m.def("kalman_filter", &kalman_filter, nb::arg("y"), nb::arg("Z"), nb::arg("d"), nb::arg("A"), nb::arg("c"),
          nb::arg("Q"), nb::arg("h"), nb::arg("x0"), nb::arg("P0"),
          "Kalman filter log-likelihood and filtered states for a linear Gaussian state space model.");
    m.def("hamilton_filter", &hamilton_filter, nb::arg("logeta"), nb::arg("P"), nb::arg("pi0"),
          "Hamilton filter log-likelihood and filtered regime probabilities.");
    m.def("lsmc_inventory", &lsmc_inventory, nb::arg("S"), nb::arg("F0"), nb::arg("df"), nb::arg("v"),
          nb::arg("up"), nb::arg("down"), nb::arg("lo"), nb::arg("hi"), nb::arg("i0"), nb::arg("cost_in"),
          nb::arg("cost_out"), nb::arg("degree"), nb::arg("ridge"), nb::arg("trade"), nb::arg("buy"), nb::arg("pay"),
          "LSMC backward induction for an inventory asset; returns V_0 per path.");
}
