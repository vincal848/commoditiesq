// commoditiesq._core: the C++ kernels, exposed with nanobind.
//
// M0 ships one smoke kernel, axpy, which proves NumPy arrays cross the
// boundary in both directions on every platform. The real kernels (rng, sde,
// kalman, lsmc, stack) arrive from M3 on, each with a NumPy oracle in
// tests/reference/.

#include <cstddef>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

namespace nb = nanobind;

using InVec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using OutVec = nb::ndarray<nb::numpy, double, nb::ndim<1>>;

static OutVec axpy(double a, InVec x, InVec y) {
    if (x.shape(0) != y.shape(0)) {
        throw nb::value_error("x and y must have the same length");
    }
    const std::size_t n = x.shape(0);
    double *out = new double[n];
    const double *xp = x.data();
    const double *yp = y.data();
    for (std::size_t i = 0; i < n; i++) {
        out[i] = a * xp[i] + yp[i];
    }
    nb::capsule owner(out, [](void *p) noexcept { delete[] static_cast<double *>(p); });
    return OutVec(out, {n}, owner);
}

NB_MODULE(_core, m) {
    m.doc() = "CommoditiesQ C++ kernels.";
    m.def("axpy", &axpy, nb::arg("a"), nb::arg("x"), nb::arg("y"), "Return a * x + y for 1-D float64 arrays.");
}
