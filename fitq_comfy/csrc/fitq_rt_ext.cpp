// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 IHaBiS02 / comfyui-fitq contributors
// Host-only FITQ launcher. The CUDA Driver API is loaded at runtime.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <dlfcn.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

struct CudaOomError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class Driver {
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);

    template<class T>
    T symbol(const char* name) {
        void* address = dlsym(library, name);
        if (!address) throw std::runtime_error(std::string("Missing CUDA driver symbol ") + name);
        return reinterpret_cast<T>(address);
    }

public:
    Driver() {
        if (!library) throw std::runtime_error(dlerror());
    }

    const decltype(&cuCtxGetCurrent) context = available<decltype(context)>("cuCtxGetCurrent");
    const decltype(&cuModuleLoadDataEx) load = available<decltype(load)>("cuModuleLoadDataEx");
    const decltype(&cuModuleGetFunction) function = available<decltype(function)>("cuModuleGetFunction");
    const decltype(&cuFuncSetAttribute) set_attribute = available<decltype(set_attribute)>("cuFuncSetAttribute");
    const decltype(&cuLaunchKernel) launch = available<decltype(launch)>("cuLaunchKernel");
    const decltype(&cuGetErrorString) error_string = available<decltype(error_string)>("cuGetErrorString");

    void check(CUresult result, const char* operation) {
        if (result == CUDA_SUCCESS) return;
        const char* message = nullptr;
        error_string(result, &message);
        std::string text = std::string(operation) + " failed (" + std::to_string(result) +
                           "): " + (message ? message : "unknown CUDA error");
        if (result == CUDA_ERROR_OUT_OF_MEMORY) throw CudaOomError(text);
        throw std::runtime_error(text);
    }

private:
    template<class T>
    T available(const char* name) {
        if (!library) throw std::runtime_error(dlerror());
        return symbol<T>(name);
    }
};

class Runtime {
    using Dim = std::array<unsigned, 3>;
    std::string cubin;
    struct Context {
        CUmodule module = nullptr;
        std::map<std::string, std::pair<CUfunction, unsigned>> functions;
    };
    std::map<CUcontext, Context> contexts;
    std::mutex mutex;

    static unsigned grid_size(uint64_t blocks) {
        if (blocks > 0x7fffffffu) throw std::invalid_argument("FITQ CUDA grid is too large");
        return static_cast<unsigned>(blocks);
    }

    static Driver& driver() {
        static Driver api;
        return api;
    }

    CUfunction resolve(const std::string& name, unsigned shared) {
        auto& api = driver();
        CUcontext context = nullptr;
        api.check(api.context(&context), "cuCtxGetCurrent");
        std::lock_guard lock(mutex);
        auto& entry = contexts[context];
        if (!entry.module) {
            api.check(api.load(&entry.module, cubin.data(), 0, nullptr, nullptr), "cuModuleLoadDataEx");
        }
        auto found = entry.functions.find(name);
        if (found == entry.functions.end()) {
            CUfunction kernel;
            api.check(api.function(&kernel, entry.module, name.c_str()), name.c_str());
            if (name.rfind("fitq_gemm_sm86_", 0) == 0) {
                api.set_attribute(kernel, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
            }
            found = entry.functions.emplace(name, std::make_pair(kernel, 0u)).first;
        }
        auto& [kernel, opted_in] = found->second;
        // The quantizer uses up to 256 bytes of static shared memory for reductions.
        constexpr unsigned default_dynamic_limit = 48 * 1024 - 256;
        if (shared > default_dynamic_limit && shared > opted_in) {
            api.check(api.set_attribute(kernel, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                        shared), "cuFuncSetAttribute");
            opted_in = shared;
        }
        return kernel;
    }

    void launch(const std::string& name, int device, Dim grid, Dim block,
                unsigned shared, void** params) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        CUfunction kernel = resolve(name, shared);
        auto stream = c10::cuda::getCurrentCUDAStream(device).stream();
        auto& api = driver();
        api.check(api.launch(kernel, grid[0], grid[1], grid[2], block[0], block[1], block[2],
                             shared, stream, params, nullptr), name.c_str());
    }

public:
    explicit Runtime(std::string image) : cubin(std::move(image)) {}

    void init_device(int device, const std::string& probe_symbol) {
        c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
        resolve(probe_symbol, 0);
    }

    // Loaded modules live with their CUDA contexts so asynchronous launches can finish.
    void launch_kernel(const std::string& name, int device, Dim grid, Dim block,
                       unsigned shared, const std::vector<std::string>& values) {
        std::vector<void*> params;
        params.reserve(values.size());
        for (const auto& value : values) params.push_back(const_cast<char*>(value.data()));
        launch(name, device, grid, block, shared, params.data());
    }

    void dequant_u8(int device, uintptr_t words, uintptr_t out, unsigned tiles,
                    int cols, int code, int nvals) {
        void* params[] = {&words, &out, &cols, &code, &nvals};
        launch("fitq_dequant_tiles_u8", device, {tiles, 1, 1}, {64, 1, 1}, 0, params);
    }

    void dequant_s8(int device, uintptr_t words, uintptr_t out, int cols, int code,
                    int n_start, int n_chunk, int words_per_row) {
        words += uint64_t(n_start / 16) * words_per_row * sizeof(uint32_t);
        void* params[] = {&words, &out, &cols, &code};
        if (cols % 64 == 0) {
            unsigned groups = grid_size(uint64_t(n_chunk / 16) * (cols / 64));
            launch("fitq_dequant_tiles_s8_c4", device, {groups, 1, 1}, {256, 1, 1}, 0, params);
        } else {
            unsigned tiles = grid_size(uint64_t(n_chunk / 16) * (cols / 16));
            launch("fitq_dequant_tiles_s8", device, {tiles, 1, 1}, {64, 1, 1}, 0, params);
        }
    }

    void dequant_s8_centered(int device, uintptr_t words, uintptr_t out, int cols, int code,
                             int n_start, int n_chunk, int words_per_row) {
        words += uint64_t(n_start / 16) * words_per_row * sizeof(uint32_t);
        void* params[] = {&words, &out, &cols, &code};
        if (cols % 64 == 0) {
            unsigned groups = grid_size(uint64_t(n_chunk / 16) * (cols / 64));
            launch("fitq_dequant_tiles_s8_centered_c4", device, {groups, 1, 1}, {256, 1, 1}, 0, params);
        } else {
            unsigned tiles = grid_size(uint64_t(n_chunk / 16) * (cols / 16));
            launch("fitq_dequant_tiles_s8_centered", device, {tiles, 1, 1}, {64, 1, 1}, 0, params);
        }
    }

    void bf16_rank1_epilogue(int device, uintptr_t src, uintptr_t xscale, uintptr_t sum,
                             uintptr_t effscale, uintptr_t bias, uintptr_t residual, uintptr_t out,
                             int m, int n, int chunk, int offset, int64_t residual_stride,
                             float neg_rem_centre, float res_scale, uintptr_t res_scales,
                             int res_scale_stride) {
        void* params[] = {&src, &xscale, &sum, &effscale, &bias, &residual, &out,
                          &n, &chunk, &offset, &residual_stride, &neg_rem_centre,
                          &res_scale, &res_scales, &res_scale_stride};
        bool vec8 = (chunk % 8 == 0 && offset % 8 == 0 && n % 8 == 0
                     && (src % 16 == 0) && (out % 16 == 0) && (effscale % 16 == 0)
                     && (bias == 0 || bias % 16 == 0)
                     && (residual == 0 || (residual % 16 == 0 && residual_stride % 8 == 0))
                     && (res_scales == 0 || res_scale_stride == 0 || res_scales % 16 == 0));
        if (vec8) {
            unsigned col_blocks = (unsigned(chunk / 8) + 255) / 256;
            launch("fitq_bf16_rank1_epilogue_v8", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
            return;
        }
        unsigned col_blocks = (unsigned(chunk / 4) + 255) / 256;
        launch("fitq_bf16_rank1_epilogue_v4", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
    }

    void int32_epilogue(int device, uintptr_t acc, uintptr_t xscale, uintptr_t sum,
                        uintptr_t effscale, uintptr_t bias, uintptr_t residual, uintptr_t out,
                        int m, int n, int chunk, int offset, int64_t residual_stride,
                        int dtype, int bias_dtype, int residual_dtype, float shifted_centre,
                        float res_scale, uintptr_t res_scales, int res_scale_stride) {
        bool vec4_bf16 = (dtype == 2
                          && (bias == 0 || (bias_dtype == 2 && bias % 8 == 0))
                          && (residual == 0 || (residual_dtype == 2 && residual % 8 == 0 && residual_stride % 4 == 0))
                          && (res_scales == 0 || res_scale_stride == 0 || res_scales % 16 == 0)
                          && chunk % 4 == 0 && offset % 4 == 0 && n % 4 == 0
                          && (acc % 16 == 0) && (effscale % 16 == 0) && (out % 8 == 0));
        if (vec4_bf16) {
            void* params[] = {&acc, &xscale, &sum, &effscale, &bias, &residual, &out,
                              &n, &chunk, &offset, &residual_stride, &shifted_centre,
                              &res_scale, &res_scales, &res_scale_stride};
            unsigned col_blocks = (unsigned(chunk / 4) + 255) / 256;
            launch("fitq_int32_epilogue_bf16_v4", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
            return;
        }
        void* params[] = {&acc, &xscale, &sum, &effscale, &bias, &residual, &out,
                          &n, &chunk, &offset, &residual_stride, &dtype, &bias_dtype,
                          &residual_dtype, &shifted_centre, &res_scale, &res_scales, &res_scale_stride};
        unsigned col_blocks = (unsigned(chunk) + 255) / 256;
        launch("fitq_int32_epilogue", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
    }

    void fwht_quant_i8(int device, uintptr_t x, uintptr_t signs, uintptr_t out,
                       uintptr_t scale, uintptr_t sum, uintptr_t scratch, unsigned rows,
                       int cols, int rot, float norm, int dtype, int act) {
        void* params[] = {&x, &signs, &out, &scale, &sum, &scratch, &cols, &rot, &norm, &dtype, &act};
        unsigned batch = scratch ? std::min(cols, std::max(rot, 1024)) : cols;
        unsigned shared = (batch + (batch >> 5)) * sizeof(float);
        unsigned threads = batch >= 8192 ? 1024 : (batch >= 4096 ? 512 : 256);
        launch("fitq_fwht_quant_i8", device, {rows, 1, 1}, {threads, 1, 1}, shared, params);
    }

    void fwht_quant_i8_block(int device, uintptr_t x, uintptr_t signs, uintptr_t out,
                             uintptr_t scales, uintptr_t sums, uintptr_t scratch, unsigned rows,
                             int cols, int rot, int block_size, float norm, int dtype, int act) {
        void* params[] = {&x, &signs, &out, &scales, &sums, &scratch,
                          &cols, &rot, &block_size, &norm, &dtype, &act};
        unsigned batch = scratch ? std::min(cols, std::max(rot, 1024)) : cols;
        unsigned shared = (batch + (batch >> 5)) * sizeof(float);
        unsigned threads = batch >= 8192 ? 1024 : (batch >= 4096 ? 512 : 256);
        launch("fitq2_fwht_quant_i8_block", device, {rows, 1, 1}, {threads, 1, 1}, shared, params);
    }

    void block_a8_accum(int device, uintptr_t dot_s8, uintptr_t x_scale_blk, uintptr_t sum_a_blk,
                        uintptr_t f_acc, int m, int chunk, int clear) {
        void* params[] = {&dot_s8, &x_scale_blk, &sum_a_blk, &f_acc, &chunk, &clear};
        unsigned col_blocks = (unsigned(chunk) + 255) / 256;
        launch("fitq2_block_a8_accum", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
    }

    void block_a8_epilogue(int device, uintptr_t f_acc, uintptr_t weighted_sum_a,
                           uintptr_t eff_scale, uintptr_t bias, uintptr_t residual, uintptr_t out,
                           int m, int n, int chunk, int offset, int64_t residual_stride,
                           int dtype, int bias_dtype, int residual_dtype, float centre,
                           float res_scale, uintptr_t res_scales, int res_scale_stride) {
        void* params[] = {&f_acc, &weighted_sum_a, &eff_scale, &bias, &residual, &out,
                          &n, &chunk, &offset, &residual_stride, &dtype, &bias_dtype,
                          &residual_dtype, &centre, &res_scale, &res_scales, &res_scale_stride};
        unsigned col_blocks = (unsigned(chunk) + 255) / 256;
        launch("fitq2_block_a8_epilogue", device, {unsigned(m), col_blocks, 1}, {256, 1, 1}, 0, params);
    }

    void gemm_sm86(const std::string& name, int device, uintptr_t x, uintptr_t words,
                   uintptr_t xscale, uintptr_t sum, uintptr_t effscale, uintptr_t bias,
                   uintptr_t residual, uintptr_t out, int m, int n, int k, int dtype,
                   int bias_dtype, int residual_dtype, float res_scale, uintptr_t res_scales, int res_scale_stride) {
        void* params[] = {&x, &words, &xscale, &sum, &effscale, &bias, &residual, &out,
                          &m, &n, &k, &dtype, &bias_dtype, &residual_dtype, &res_scale, &res_scales, &res_scale_stride};
        bool small = m <= 64 || k % 64 != 0;
        if (!small && n >= 256 && m >= 256 && (dtype != 2 || (out & 3u) == 0u)) {
            unsigned words = 32;
            if (name.ends_with("_t2") || name.ends_with("_fq2")) words = 16;
            else if (name.ends_with("_t2p5") || name.ends_with("_fq2p5")) words = 20;
            else if (name.ends_with("_t3") || name.ends_with("_fq3")) words = 24;
            else if (name.ends_with("_t3p5") || name.ends_with("_fq3p5")) words = 28;
            else if (name.ends_with("_t4") || name.ends_with("_fq4")) words = 32;
            else if (name.ends_with("_fq4p5")) words = 36;
            else if (name.ends_with("_t5") || name.ends_with("_fq5")) words = 40;
            else if (name.ends_with("_fq5p5")) words = 44;
            else if (name.ends_with("_t6") || name.ends_with("_fq6")) words = 48;
            else if (name.ends_with("_fq0p5")) words = 4;
            else if (name.ends_with("_fq0p75")) words = 6;
            else if (name.ends_with("_fq1")) words = 8;
            else if (name.ends_with("_fq1p25")) words = 10;
            else if (name.ends_with("_fq1p5")) words = 12;
            else if (name.ends_with("_fq1p75")) words = 14;
            unsigned smem = 3u * (128u * 16u + 16u * 4u * words) * 4u;
            unsigned tiles = grid_size(((uint64_t(n) + 255) / 256) * ((unsigned(m) + 127) / 128));
            launch(name + "_wide", device, {tiles, 1, 1}, {256, 1, 1}, smem, params);
            return;
        }
        unsigned bm = small ? 64 : 128;
        unsigned tiles = grid_size(((uint64_t(n) + 63) / 64) * ((unsigned(m) + bm - 1) / bm));
        launch(small ? name + "_small" : name, device, {tiles, 1, 1},
               {2 * bm, 1, 1}, 0, params);
    }

    void inv_hadamard(int device, uintptr_t input, uintptr_t signs, uintptr_t bias,
                      uintptr_t residual, uintptr_t out, unsigned rows, int cols, int rot,
                      float norm, int in_dtype, int out_dtype, int bias_dtype,
                      int residual_dtype, float res_scale, uintptr_t res_scales, int res_scale_stride) {
        void* params[] = {&input, &signs, &bias, &residual, &out, &cols, &rot, &norm,
                          &in_dtype, &out_dtype, &bias_dtype, &residual_dtype, &res_scale, &res_scales, &res_scale_stride};
        unsigned tiles = grid_size(uint64_t(cols / rot) * rows);
        launch("fitq_inv_hadamard", device, {tiles, 1, 1},
               {unsigned(rot), 1, 1}, rot * sizeof(float), params);
    }
};

PYBIND11_MODULE(fitq_rt_ext, m) {
    py::register_exception<CudaOomError>(m, "CudaOomError");
    py::class_<Runtime>(m, "Runtime")
        .def(py::init<std::string>())
        .def("init_device", &Runtime::init_device, py::call_guard<py::gil_scoped_release>())
        .def("launch_kernel", &Runtime::launch_kernel, py::call_guard<py::gil_scoped_release>())
        .def("dequant_u8", &Runtime::dequant_u8, py::call_guard<py::gil_scoped_release>())
        .def("dequant_s8", &Runtime::dequant_s8, py::call_guard<py::gil_scoped_release>())
        .def("dequant_s8_centered", &Runtime::dequant_s8_centered, py::call_guard<py::gil_scoped_release>())
        .def("bf16_rank1_epilogue", &Runtime::bf16_rank1_epilogue, py::call_guard<py::gil_scoped_release>())
        .def("int32_epilogue", &Runtime::int32_epilogue, py::call_guard<py::gil_scoped_release>())
        .def("fwht_quant_i8", &Runtime::fwht_quant_i8, py::call_guard<py::gil_scoped_release>())
        .def("fwht_quant_i8_block", &Runtime::fwht_quant_i8_block, py::call_guard<py::gil_scoped_release>())
        .def("block_a8_accum", &Runtime::block_a8_accum, py::call_guard<py::gil_scoped_release>())
        .def("block_a8_epilogue", &Runtime::block_a8_epilogue, py::call_guard<py::gil_scoped_release>())
        .def("gemm_sm86", &Runtime::gemm_sm86, py::call_guard<py::gil_scoped_release>())
        .def("inv_hadamard", &Runtime::inv_hadamard, py::call_guard<py::gil_scoped_release>());
}
