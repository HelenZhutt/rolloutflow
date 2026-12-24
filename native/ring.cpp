// Native replay data-plane kernels. Shared allocation and inter-process locking
// are owned by Python so the buffers remain compatible with multiprocessing's
// spawn start method on Linux and macOS.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style>;
using Indices = py::array_t<long long, py::array::c_style>;
using Uniforms = py::array_t<double, py::array::c_style>;

// Rows are contiguous in the ring, so a batch needs at most two memcpy calls.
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
    py::gil_scoped_release release; // The caller still holds the process-shared lock.
    std::memcpy(out + start * stride, in, first * stride);
    std::memcpy(out, in + first * stride, (count - first) * stride);
}

// Copies the requested rows, so the result stays valid after the lock is released.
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

// Fused occupancy-weighted sampling across replay shards. Python supplies two
// arrays of U[0, 1) draws so reproducibility remains controlled by NumPy's RNG.
// The caller holds every shard mutex in ascending order while this function
// validates the views and gathers the result.
py::array_t<double> sample_sharded(py::sequence shard_objects,
                                   Indices sizes,
                                   Uniforms shard_uniforms,
                                   Uniforms row_uniforms) {
    const py::ssize_t shard_count = py::len(shard_objects);
    if (shard_count <= 0 || sizes.ndim() != 1 || sizes.shape(0) != shard_count ||
        shard_uniforms.ndim() != 1 || row_uniforms.ndim() != 1 ||
        shard_uniforms.shape(0) != row_uniforms.shape(0)) {
        throw std::invalid_argument("invalid sharded sample shape");
    }

    std::vector<Array> shards;
    std::vector<const double*> inputs;
    std::vector<long long> cumulative;
    shards.reserve(static_cast<size_t>(shard_count));
    inputs.reserve(static_cast<size_t>(shard_count));
    cumulative.reserve(static_cast<size_t>(shard_count));

    const auto* occupancy = sizes.data();
    py::ssize_t width = -1;
    long long total = 0;
    for (py::ssize_t i = 0; i < shard_count; ++i) {
        Array shard = py::cast<Array>(shard_objects[i]);
        if (shard.ndim() != 2 || shard.shape(0) <= 0 ||
            occupancy[i] < 0 || occupancy[i] > shard.shape(0)) {
            throw std::invalid_argument("invalid replay shard");
        }
        if (width < 0) {
            width = shard.shape(1);
        } else if (shard.shape(1) != width) {
            throw std::invalid_argument("replay shard width mismatch");
        }
        if (occupancy[i] > std::numeric_limits<long long>::max() - total) {
            throw std::overflow_error("replay occupancy overflow");
        }
        total += occupancy[i];
        cumulative.push_back(total);
        inputs.push_back(shard.data());
        shards.push_back(std::move(shard));  // Keep NumPy owners alive.
    }
    if (total == 0) {
        throw std::invalid_argument("cannot sample empty buffer");
    }

    const py::ssize_t batch = shard_uniforms.shape(0);
    const auto* shard_draws = shard_uniforms.data();
    const auto* row_draws = row_uniforms.data();
    for (py::ssize_t i = 0; i < batch; ++i) {
        if (!(shard_draws[i] >= 0.0 && shard_draws[i] < 1.0) ||
            !(row_draws[i] >= 0.0 && row_draws[i] < 1.0)) {
            throw std::invalid_argument("random draws must be in [0, 1)");
        }
    }

    py::array_t<double> result({batch, width});
    auto* output = result.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < batch; ++i) {
            // Casting after multiplication avoids producing `total` because
            // the validated draw is strictly less than one.
            const long long ticket = static_cast<long long>(shard_draws[i] * total);
            const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), ticket);
            const size_t shard_id = static_cast<size_t>(it - cumulative.begin());
            const long long before = shard_id == 0 ? 0 : cumulative[shard_id - 1];
            const long long shard_size = cumulative[shard_id] - before;
            const long long row = static_cast<long long>(row_draws[i] * shard_size);
            std::memcpy(output + i * width,
                        inputs[shard_id] + row * width,
                        static_cast<size_t>(width) * sizeof(double));
        }
    }
    return result;
}

// Build a grouped sampling plan without touching replay storage. `offsets`
// identifies each shard's slice in `rows` and `positions`; the latter restores
// the original random order in the final output. This lets Python hold only one
// process-shared shard mutex at a time during gather.
py::tuple make_sample_plan(Indices sizes,
                           Uniforms shard_uniforms,
                           Uniforms row_uniforms) {
    if (sizes.ndim() != 1 || sizes.shape(0) <= 0 ||
        shard_uniforms.ndim() != 1 || row_uniforms.ndim() != 1 ||
        shard_uniforms.shape(0) != row_uniforms.shape(0)) {
        throw std::invalid_argument("invalid sample plan shape");
    }
    const py::ssize_t shard_count = sizes.shape(0);
    const py::ssize_t batch = shard_uniforms.shape(0);
    const auto* occupancy = sizes.data();
    const auto* shard_draws = shard_uniforms.data();
    const auto* row_draws = row_uniforms.data();
    std::vector<long long> cumulative(static_cast<size_t>(shard_count));
    long long total = 0;
    for (py::ssize_t i = 0; i < shard_count; ++i) {
        if (occupancy[i] < 0 ||
            occupancy[i] > std::numeric_limits<long long>::max() - total) {
            throw std::invalid_argument("invalid replay occupancy");
        }
        total += occupancy[i];
        cumulative[static_cast<size_t>(i)] = total;
    }
    if (total == 0) {
        throw std::invalid_argument("cannot sample empty buffer");
    }
    for (py::ssize_t i = 0; i < batch; ++i) {
        if (!(shard_draws[i] >= 0.0 && shard_draws[i] < 1.0) ||
            !(row_draws[i] >= 0.0 && row_draws[i] < 1.0)) {
            throw std::invalid_argument("random draws must be in [0, 1)");
        }
    }

    py::array_t<long long> offsets(shard_count + 1);
    py::array_t<long long> rows(batch);
    py::array_t<long long> positions(batch);
    auto* out_offsets = offsets.mutable_data();
    auto* out_rows = rows.mutable_data();
    auto* out_positions = positions.mutable_data();
    std::vector<long long> selected_shards(static_cast<size_t>(batch));
    {
        py::gil_scoped_release release;
        std::fill(out_offsets, out_offsets + shard_count + 1, 0);
        for (py::ssize_t i = 0; i < batch; ++i) {
            const long long ticket = static_cast<long long>(shard_draws[i] * total);
            const auto it = std::upper_bound(cumulative.begin(), cumulative.end(), ticket);
            const long long shard = static_cast<long long>(it - cumulative.begin());
            selected_shards[static_cast<size_t>(i)] = shard;
            ++out_offsets[shard + 1];
        }
        for (py::ssize_t shard = 0; shard < shard_count; ++shard) {
            out_offsets[shard + 1] += out_offsets[shard];
        }
        std::vector<long long> cursors(out_offsets, out_offsets + shard_count);
        for (py::ssize_t i = 0; i < batch; ++i) {
            const long long shard = selected_shards[static_cast<size_t>(i)];
            const long long slot = cursors[static_cast<size_t>(shard)]++;
            out_positions[slot] = i;
            out_rows[slot] = static_cast<long long>(row_draws[i] * occupancy[shard]);
        }
    }
    return py::make_tuple(std::move(offsets), std::move(rows), std::move(positions));
}

// Gather selected source rows directly into arbitrary rows of a preallocated
// result. Validation happens under the GIL; only the memcpy loop releases it.
void gather_rows_into(Array src, Indices rows, Array dst, Indices positions) {
    if (src.ndim() != 2 || dst.ndim() != 2 || !dst.writeable() ||
        src.shape(1) != dst.shape(1) || rows.ndim() != 1 ||
        positions.ndim() != 1 || rows.shape(0) != positions.shape(0)) {
        throw std::invalid_argument("invalid gather shape");
    }
    const auto count = rows.shape(0);
    const auto width = src.shape(1);
    const auto* row_ids = rows.data();
    const auto* output_ids = positions.data();
    for (py::ssize_t i = 0; i < count; ++i) {
        if (row_ids[i] < 0 || row_ids[i] >= src.shape(0) ||
            output_ids[i] < 0 || output_ids[i] >= dst.shape(0)) {
            throw std::out_of_range("gather row");
        }
    }
    const auto* input = src.data();
    auto* output = dst.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t i = 0; i < count; ++i) {
            std::memcpy(output + output_ids[i] * width,
                        input + row_ids[i] * width,
                        static_cast<size_t>(width) * sizeof(double));
        }
    }
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "C++17 replay-buffer data-plane kernels";
    m.attr("__version__") = "0.7.0";
    m.def("write_rows", &write_rows, py::arg("destination"), py::arg("source"),
          py::arg("start"));
    m.def("sample_rows", &sample_rows, py::arg("source"), py::arg("indices"));
    m.def("sample_sharded", &sample_sharded, py::arg("shards"), py::arg("sizes"),
          py::arg("shard_uniforms"), py::arg("row_uniforms"));
    m.def("make_sample_plan", &make_sample_plan, py::arg("sizes"),
          py::arg("shard_uniforms"), py::arg("row_uniforms"));
    m.def("gather_rows_into", &gather_rows_into, py::arg("source"), py::arg("rows"),
          py::arg("destination"), py::arg("positions"));
}
