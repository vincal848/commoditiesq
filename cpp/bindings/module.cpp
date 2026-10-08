// commoditiesq._core: the C++ kernels, exposed with nanobind.
//
// Each kernel has a pure-Python oracle in tests/reference/ that it matches
// bit for bit.

#include <cstddef>
#include <initializer_list>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include "cq/kalman.hpp"

namespace nb = nanobind;

using In = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
using Out2 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

static void expect_shape(const In &a, const char *name, std::initializer_list<std::size_t> shape) {
    bool ok = a.ndim() == shape.size();
    std::size_t i = 0;
    for (std::size_t n : shape) ok = ok && a.shape(i++) == n;
    if (!ok) throw nb::value_error((std::string("kalman_filter: wrong shape for ") + name).c_str());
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

NB_MODULE(_core, m) {
    m.doc() = "CommoditiesQ C++ kernels.";
    m.def("kalman_filter", &kalman_filter, nb::arg("y"), nb::arg("Z"), nb::arg("d"), nb::arg("A"), nb::arg("c"),
          nb::arg("Q"), nb::arg("h"), nb::arg("x0"), nb::arg("P0"),
          "Kalman filter log-likelihood and filtered states for a linear Gaussian state space model.");
}
