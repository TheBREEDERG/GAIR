#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "ourFlow.cpp"

namespace py = pybind11;
constexpr auto byref = py::return_value_policy::reference_internal;

PYBIND11_MODULE(MMAware, m) {
    py::class_<GC_MMA>(m, "GC_MMA")
    .def(py::init<int &, std::unordered_map<int, std::vector<int>> &>())
    .def("normals_labelling_single_model", &GC_MMA::normals_labelling_single_model)
    .def("labelling_single_model", &GC_MMA::labelling_single_model)
    .def_readonly("energy", &GC_MMA::energy)
    .def_readonly("optimal_labeling", &GC_MMA::optimal_labeling)
    .def_readonly("neighborhood", &GC_MMA::neighborhood)
    .def_readonly("inliers", &GC_MMA::inliers)
    .def_readonly("n_points", &GC_MMA::n_points);
}