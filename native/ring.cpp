// Native data-copy kernels. Shared allocation and inter-process locking are owned by Python.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<long long, py::array::c_style>;

// 同样的环形布局，批量拷贝最多只需要两次 memcpy。
void write_rows(Array dst, Array src, size_t start) {
    if (dst.ndim() != 2 || src.ndim() != 2 || dst.shape(1) != src.shape(1) ||
        dst.shape(0) <= 0 || start >= static_cast<size_t>(dst.shape(0)) ||
        src.shape(0) > dst.shape(0) || !dst.writeable()) {
        throw std::invalid_argument("invalid ring write");
    }
    const size_t capacity = dst.shape(0);
    const size_t count = src.shape(0);
    const size_t stride = dst.shape(1) * sizeof(double);
    const size_t first = std::min(count, capacity - start);
    auto* out = reinterpret_cast<char*>(dst.mutable_data());
    const auto* in = reinterpret_cast<const char*>(src.data());
    py::gil_scoped_release release; // 外层进程锁仍然持有，避免并发覆盖。
    std::memcpy(out + start * stride, in, first * stride);
    std::memcpy(out, in + first * stride, (count - first) * stride);
}

// 随机采样：复制需要的行，返回独立快照，避免解锁后数据被覆盖。
py::array_t<double> sample_rows(Array src, Indices indices) {
    if (src.ndim() != 2 || indices.ndim() != 1) {
        throw std::invalid_argument("invalid sample shape");
    }
    const auto n = indices.shape(0);
    const size_t width = src.shape(1);
    const auto* ids = indices.data();
    for (py::ssize_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= src.shape(0)) {
            throw std::out_of_range("sample row");
        }
    }
    py::array_t<double> result({n, static_cast<py::ssize_t>(width)});
    const auto* input = src.data();
    auto* output = result.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < n; ++i) {
            std::memcpy(output + i * width, input + ids[i] * width, width * sizeof(double));
        }
    }
    return result;
}
PYBIND11_MODULE(_native, m) {
    m.def("write_rows", &write_rows);
    m.def("sample_rows", &sample_rows);
}
