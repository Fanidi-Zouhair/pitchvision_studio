#pragma once

#include "config.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <windows.h>

namespace pv::ov {

struct ov_core_t;
struct ov_model_t;
struct ov_compiled_model_t;
struct ov_infer_request_t;
struct ov_tensor_t;
struct ov_layout_t;
struct ov_preprocess_prepostprocessor_t;
struct ov_preprocess_input_info_t;
struct ov_preprocess_input_tensor_info_t;
struct ov_preprocess_input_model_info_t;
struct ov_preprocess_preprocess_steps_t;
struct ov_output_const_port_t;

struct ov_shape_t {
    int64_t rank;
    int64_t* dims;
};

struct ov_available_devices_t {
    char** devices;
    size_t size;
};

struct ov_property_t {
    const char* key;
    const void* value;
};

enum ov_element_type_e : int32_t {
    OV_DYNAMIC = 0,
    OV_F32 = 4,
    OV_U8 = 16,
};

enum ov_color_format_e : int32_t {
    OV_RGB = 5,
    OV_BGR = 6,
};

constexpr int32_t OV_OK = 0;

struct OvApi {
    HMODULE dll = nullptr;

    int32_t (*ov_core_create)(ov_core_t**) = nullptr;
    void (*ov_core_free)(ov_core_t*) = nullptr;
    int32_t (*ov_core_set_properties)(const ov_core_t*, const char*, size_t, const ov_property_t*) = nullptr;
    int32_t (*ov_core_get_available_devices)(const ov_core_t*, ov_available_devices_t*) = nullptr;
    void (*ov_available_devices_free)(ov_available_devices_t*) = nullptr;
    int32_t (*ov_core_read_model)(const ov_core_t*, const char*, const char*, ov_model_t**) = nullptr;
    int32_t (*ov_core_compile_model_props)(const ov_core_t*, const ov_model_t*, const char*, size_t, const ov_property_t*, ov_compiled_model_t**) = nullptr;

    void (*ov_model_free)(ov_model_t*) = nullptr;
    int32_t (*ov_model_const_input_by_index)(const ov_model_t*, size_t, ov_output_const_port_t**) = nullptr;
    int32_t (*ov_const_port_get_shape)(const ov_output_const_port_t*, ov_shape_t*) = nullptr;
    void (*ov_output_const_port_free)(ov_output_const_port_t*) = nullptr;
    void (*ov_shape_free)(ov_shape_t*) = nullptr;

    int32_t (*ov_layout_create)(const char*, ov_layout_t**) = nullptr;
    void (*ov_layout_free)(ov_layout_t*) = nullptr;

    int32_t (*ov_preprocess_prepostprocessor_create)(const ov_model_t*, ov_preprocess_prepostprocessor_t**) = nullptr;
    void (*ov_preprocess_prepostprocessor_free)(ov_preprocess_prepostprocessor_t*) = nullptr;
    int32_t (*ov_preprocess_prepostprocessor_get_input_info_by_index)(const ov_preprocess_prepostprocessor_t*, size_t, ov_preprocess_input_info_t**) = nullptr;
    void (*ov_preprocess_input_info_free)(ov_preprocess_input_info_t*) = nullptr;
    int32_t (*ov_preprocess_input_info_get_tensor_info)(const ov_preprocess_input_info_t*, ov_preprocess_input_tensor_info_t**) = nullptr;
    void (*ov_preprocess_input_tensor_info_free)(ov_preprocess_input_tensor_info_t*) = nullptr;
    int32_t (*ov_preprocess_input_tensor_info_set_element_type)(ov_preprocess_input_tensor_info_t*, ov_element_type_e) = nullptr;
    int32_t (*ov_preprocess_input_tensor_info_set_layout)(ov_preprocess_input_tensor_info_t*, ov_layout_t*) = nullptr;
    int32_t (*ov_preprocess_input_tensor_info_set_color_format)(ov_preprocess_input_tensor_info_t*, ov_color_format_e) = nullptr;
    int32_t (*ov_preprocess_input_info_get_preprocess_steps)(const ov_preprocess_input_info_t*, ov_preprocess_preprocess_steps_t**) = nullptr;
    void (*ov_preprocess_preprocess_steps_free)(ov_preprocess_preprocess_steps_t*) = nullptr;
    int32_t (*ov_preprocess_preprocess_steps_convert_element_type)(ov_preprocess_preprocess_steps_t*, ov_element_type_e) = nullptr;
    int32_t (*ov_preprocess_preprocess_steps_convert_color)(ov_preprocess_preprocess_steps_t*, ov_color_format_e) = nullptr;
    int32_t (*ov_preprocess_preprocess_steps_scale)(ov_preprocess_preprocess_steps_t*, float) = nullptr;
    int32_t (*ov_preprocess_input_info_get_model_info)(const ov_preprocess_input_info_t*, ov_preprocess_input_model_info_t**) = nullptr;
    void (*ov_preprocess_input_model_info_free)(ov_preprocess_input_model_info_t*) = nullptr;
    int32_t (*ov_preprocess_input_model_info_set_layout)(ov_preprocess_input_model_info_t*, ov_layout_t*) = nullptr;
    int32_t (*ov_preprocess_prepostprocessor_build)(const ov_preprocess_prepostprocessor_t*, ov_model_t**) = nullptr;

    void (*ov_compiled_model_free)(ov_compiled_model_t*) = nullptr;
    int32_t (*ov_compiled_model_outputs_size)(const ov_compiled_model_t*, size_t*) = nullptr;
    int32_t (*ov_compiled_model_output_by_index)(const ov_compiled_model_t*, size_t, ov_output_const_port_t**) = nullptr;
    int32_t (*ov_compiled_model_create_infer_request)(const ov_compiled_model_t*, ov_infer_request_t**) = nullptr;
    int32_t (*ov_compiled_model_get_property)(const ov_compiled_model_t*, const char*, char**) = nullptr;

    void (*ov_infer_request_free)(ov_infer_request_t*) = nullptr;
    int32_t (*ov_infer_request_start_async)(ov_infer_request_t*) = nullptr;
    int32_t (*ov_infer_request_wait)(ov_infer_request_t*) = nullptr;
    int32_t (*ov_infer_request_get_input_tensor_by_index)(const ov_infer_request_t*, size_t, ov_tensor_t**) = nullptr;
    int32_t (*ov_infer_request_get_output_tensor_by_index)(const ov_infer_request_t*, size_t, ov_tensor_t**) = nullptr;

    void (*ov_tensor_free)(ov_tensor_t*) = nullptr;
    int32_t (*ov_tensor_data)(const ov_tensor_t*, void**) = nullptr;
    int32_t (*ov_tensor_get_byte_size)(const ov_tensor_t*, size_t*) = nullptr;
    int32_t (*ov_tensor_get_shape)(const ov_tensor_t*, ov_shape_t*) = nullptr;

    const char* (*ov_get_error_info)(int32_t) = nullptr;
    void (*ov_free)(const char*) = nullptr;

    void check(int32_t st, const char* ctx) const {
        if (st == OV_OK) return;
        const char* info = ov_get_error_info ? ov_get_error_info(st) : "unknown";
        throw std::runtime_error(std::string("OpenVINO error in ") + ctx + " (status=" + std::to_string(st) + "): " + (info ? info : "unknown"));
    }

    template <typename Fn>
    void load_sym(Fn& fn, const char* name) {
        FARPROC p = GetProcAddress(dll, name);
        if (!p) throw std::runtime_error(std::string("Missing OpenVINO symbol: ") + name);
        fn = reinterpret_cast<Fn>(p);
    }

    static fs::path find_libs_dir() {
        std::error_code ec;
        // 1. Portable bundle next to executable (zero Python/OpenVINO install required!)
        wchar_t exe_buf[MAX_PATH];
        if (GetModuleFileNameW(nullptr, exe_buf, MAX_PATH) > 0) {
            fs::path exe_dir = fs::path(exe_buf).parent_path();
            if (fs::exists(exe_dir / "ov_libs" / "openvino_c.dll", ec)) return exe_dir / "ov_libs";
            if (fs::exists(exe_dir / "openvino_c.dll", ec)) return exe_dir;
        }
        // 2. Explicit env override
        if (const char* env = std::getenv("OPENVINO_LIB_DIR")) {
            fs::path p(env);
            if (fs::exists(p / "openvino_c.dll", ec)) return p;
        }
        // 3. Python site-packages fallback
        const char* home = std::getenv("USERPROFILE");
        fs::path hp = home ? fs::path(home) : fs::path(R"(C:\Users\hp)");
        const char* cands[] = {
            R"(AppData\Roaming\Python\Python314\site-packages\openvino\libs)",
            R"(AppData\Roaming\Python\Python313\site-packages\openvino\libs)",
            R"(AppData\Roaming\Python\Python312\site-packages\openvino\libs)",
            R"(AppData\Roaming\Python\Python311\site-packages\openvino\libs)",
        };
        for (const char* rel : cands) {
            fs::path p = hp / rel;
            if (fs::exists(p / "openvino_c.dll", ec)) return p;
        }
        throw std::runtime_error("Could not locate openvino_c.dll. Place OpenVINO DLLs in ./ov_libs or set OPENVINO_LIB_DIR.");
    }

    static std::shared_ptr<OvApi> instance() {
        static std::mutex mu;
        static std::shared_ptr<OvApi> api;
        std::lock_guard<std::mutex> lk(mu);
        if (api) return api;

        fs::path libs_dir = find_libs_dir();
        // Prepend libs_dir to PATH so plugin DLLs (GPU, NPU, CPU, IR, TBB) load cleanly
        const char* old_path = std::getenv("PATH");
        std::string new_path = path_to_utf8(libs_dir) + ";" + (old_path ? old_path : "");
        _putenv_s("PATH", new_path.c_str());

        auto a = std::make_shared<OvApi>();
        fs::path dll_path = libs_dir / "openvino_c.dll";
        a->dll = LoadLibraryExW(dll_path.wstring().c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (!a->dll) {
            a->dll = LoadLibraryW(dll_path.wstring().c_str());
        }
        if (!a->dll) {
            throw std::runtime_error("LoadLibrary failed for " + path_to_utf8(dll_path));
        }

        a->load_sym(a->ov_core_create, "ov_core_create");
        a->load_sym(a->ov_core_free, "ov_core_free");
        a->load_sym(a->ov_core_set_properties, "ov_core_set_properties");
        a->load_sym(a->ov_core_get_available_devices, "ov_core_get_available_devices");
        a->load_sym(a->ov_available_devices_free, "ov_available_devices_free");
        a->load_sym(a->ov_core_read_model, "ov_core_read_model");
        a->load_sym(a->ov_core_compile_model_props, "ov_core_compile_model_props");
        a->load_sym(a->ov_model_free, "ov_model_free");
        a->load_sym(a->ov_model_const_input_by_index, "ov_model_const_input_by_index");
        a->load_sym(a->ov_const_port_get_shape, "ov_const_port_get_shape");
        a->load_sym(a->ov_output_const_port_free, "ov_output_const_port_free");
        a->load_sym(a->ov_shape_free, "ov_shape_free");
        a->load_sym(a->ov_layout_create, "ov_layout_create");
        a->load_sym(a->ov_layout_free, "ov_layout_free");
        a->load_sym(a->ov_preprocess_prepostprocessor_create, "ov_preprocess_prepostprocessor_create");
        a->load_sym(a->ov_preprocess_prepostprocessor_free, "ov_preprocess_prepostprocessor_free");
        a->load_sym(a->ov_preprocess_prepostprocessor_get_input_info_by_index, "ov_preprocess_prepostprocessor_get_input_info_by_index");
        a->load_sym(a->ov_preprocess_input_info_free, "ov_preprocess_input_info_free");
        a->load_sym(a->ov_preprocess_input_info_get_tensor_info, "ov_preprocess_input_info_get_tensor_info");
        a->load_sym(a->ov_preprocess_input_tensor_info_free, "ov_preprocess_input_tensor_info_free");
        a->load_sym(a->ov_preprocess_input_tensor_info_set_element_type, "ov_preprocess_input_tensor_info_set_element_type");
        a->load_sym(a->ov_preprocess_input_tensor_info_set_layout, "ov_preprocess_input_tensor_info_set_layout");
        a->load_sym(a->ov_preprocess_input_tensor_info_set_color_format, "ov_preprocess_input_tensor_info_set_color_format");
        a->load_sym(a->ov_preprocess_input_info_get_preprocess_steps, "ov_preprocess_input_info_get_preprocess_steps");
        a->load_sym(a->ov_preprocess_preprocess_steps_free, "ov_preprocess_preprocess_steps_free");
        a->load_sym(a->ov_preprocess_preprocess_steps_convert_element_type, "ov_preprocess_preprocess_steps_convert_element_type");
        a->load_sym(a->ov_preprocess_preprocess_steps_convert_color, "ov_preprocess_preprocess_steps_convert_color");
        a->load_sym(a->ov_preprocess_preprocess_steps_scale, "ov_preprocess_preprocess_steps_scale");
        a->load_sym(a->ov_preprocess_input_info_get_model_info, "ov_preprocess_input_info_get_model_info");
        a->load_sym(a->ov_preprocess_input_model_info_free, "ov_preprocess_input_model_info_free");
        a->load_sym(a->ov_preprocess_input_model_info_set_layout, "ov_preprocess_input_model_info_set_layout");
        a->load_sym(a->ov_preprocess_prepostprocessor_build, "ov_preprocess_prepostprocessor_build");
        a->load_sym(a->ov_compiled_model_free, "ov_compiled_model_free");
        a->load_sym(a->ov_compiled_model_outputs_size, "ov_compiled_model_outputs_size");
        a->load_sym(a->ov_compiled_model_output_by_index, "ov_compiled_model_output_by_index");
        a->load_sym(a->ov_compiled_model_create_infer_request, "ov_compiled_model_create_infer_request");
        a->load_sym(a->ov_compiled_model_get_property, "ov_compiled_model_get_property");
        a->load_sym(a->ov_infer_request_free, "ov_infer_request_free");
        a->load_sym(a->ov_infer_request_start_async, "ov_infer_request_start_async");
        a->load_sym(a->ov_infer_request_wait, "ov_infer_request_wait");
        a->load_sym(a->ov_infer_request_get_input_tensor_by_index, "ov_infer_request_get_input_tensor_by_index");
        a->load_sym(a->ov_infer_request_get_output_tensor_by_index, "ov_infer_request_get_output_tensor_by_index");
        a->load_sym(a->ov_tensor_free, "ov_tensor_free");
        a->load_sym(a->ov_tensor_data, "ov_tensor_data");
        a->load_sym(a->ov_tensor_get_byte_size, "ov_tensor_get_byte_size");
        a->load_sym(a->ov_tensor_get_shape, "ov_tensor_get_shape");
        a->load_sym(a->ov_get_error_info, "ov_get_error_info");
        a->load_sym(a->ov_free, "ov_free");

        api = a;
        return api;
    }
};

struct InferRequest {
    std::shared_ptr<OvApi> api;
    ov_infer_request_t* ptr = nullptr;

    // Cache tensor pointers/data buffers? No, safe lookup is ~100ns and avoids lifetime issues.
    InferRequest(std::shared_ptr<OvApi> a, ov_infer_request_t* p) : api(std::move(a)), ptr(p) {}
    ~InferRequest() { if (ptr) api->ov_infer_request_free(ptr); }
    InferRequest(const InferRequest&) = delete;
    InferRequest& operator=(const InferRequest&) = delete;
    InferRequest(InferRequest&& o) noexcept : api(std::move(o.api)), ptr(o.ptr) { o.ptr = nullptr; }

    void set_input_u8(size_t idx, const uint8_t* data, size_t nbytes) {
        ov_tensor_t* ten = nullptr;
        api->check(api->ov_infer_request_get_input_tensor_by_index(ptr, idx, &ten), "get_input_tensor");
        void* dst = nullptr;
        size_t cap = 0;
        int32_t s1 = api->ov_tensor_data(ten, &dst);
        int32_t s2 = api->ov_tensor_get_byte_size(ten, &cap);
        if (s1 != OV_OK || s2 != OV_OK || !dst) {
            api->ov_tensor_free(ten);
            api->check(s1 != OV_OK ? s1 : s2, "input tensor data");
        }
        std::memcpy(dst, data, std::min(nbytes, cap));
        api->ov_tensor_free(ten);
    }

    void start_async() { api->check(api->ov_infer_request_start_async(ptr), "start_async"); }
    void wait() { api->check(api->ov_infer_request_wait(ptr), "wait"); }

    struct OutputView {
        std::shared_ptr<OvApi> api;
        ov_tensor_t* ten = nullptr;
        const float* data = nullptr;
        size_t count = 0;
        std::vector<int64_t> shape;

        OutputView() = default;
        ~OutputView() { if (ten) api->ov_tensor_free(ten); }
        OutputView(const OutputView&) = delete;
        OutputView& operator=(const OutputView&) = delete;
        OutputView(OutputView&& o) noexcept : api(std::move(o.api)), ten(o.ten), data(o.data), count(o.count), shape(std::move(o.shape)) {
            o.ten = nullptr;
        }
    };

    // Zero-copy view of output tensor (NO memcpy per frame!)
    OutputView get_output_view(size_t idx) const {
        OutputView v;
        v.api = api;
        api->check(api->ov_infer_request_get_output_tensor_by_index(ptr, idx, &v.ten), "get_output_tensor");
        void* src = nullptr;
        size_t bsz = 0;
        ov_shape_t sh{0, nullptr};
        int32_t s1 = api->ov_tensor_data(v.ten, &src);
        int32_t s2 = api->ov_tensor_get_byte_size(v.ten, &bsz);
        int32_t s3 = api->ov_tensor_get_shape(v.ten, &sh);
        if (s1 != OV_OK || s2 != OV_OK || s3 != OV_OK || !src) {
            api->ov_shape_free(&sh);
            api->ov_tensor_free(v.ten);
            v.ten = nullptr;
            api->check(s1 != OV_OK ? s1 : (s2 != OV_OK ? s2 : s3), "output tensor view");
        }
        v.data = reinterpret_cast<const float*>(src);
        v.count = bsz / sizeof(float);
        v.shape.assign(sh.dims, sh.dims + std::max<int64_t>(0, sh.rank));
        api->ov_shape_free(&sh);
        return v;
    }
};

struct CompiledModel {
    std::shared_ptr<OvApi> api;
    ov_compiled_model_t* ptr = nullptr;

    CompiledModel(std::shared_ptr<OvApi> a, ov_compiled_model_t* p) : api(std::move(a)), ptr(p) {}
    ~CompiledModel() { if (ptr) api->ov_compiled_model_free(ptr); }
    CompiledModel(const CompiledModel&) = delete;
    CompiledModel& operator=(const CompiledModel&) = delete;

    size_t outputs_size() const {
        size_t n = 0;
        api->check(api->ov_compiled_model_outputs_size(ptr, &n), "outputs_size");
        return n;
    }

    std::vector<int64_t> output_shape(size_t idx) const {
        ov_output_const_port_t* port = nullptr;
        api->check(api->ov_compiled_model_output_by_index(ptr, idx, &port), "output_by_index");
        ov_shape_t sh{0, nullptr};
        int32_t st = api->ov_const_port_get_shape(port, &sh);
        api->ov_output_const_port_free(port);
        api->check(st, "output_shape");
        std::vector<int64_t> dims(sh.dims, sh.dims + std::max<int64_t>(0, sh.rank));
        api->ov_shape_free(&sh);
        return dims;
    }

    size_t optimal_n_ireq() const {
        char* val = nullptr;
        int32_t st = api->ov_compiled_model_get_property(ptr, "OPTIMAL_NUMBER_OF_INFER_REQUESTS", &val);
        if (st != OV_OK || !val) return 4;
        size_t n = 4;
        try { n = std::max<size_t>(1, std::stoul(val)); } catch (...) {}
        api->ov_free(val);
        return n;
    }

    InferRequest create_infer_request() const {
        ov_infer_request_t* r = nullptr;
        api->check(api->ov_compiled_model_create_infer_request(ptr, &r), "create_infer_request");
        return InferRequest(api, r);
    }
};

struct Model {
    std::shared_ptr<OvApi> api;
    ov_model_t* ptr = nullptr;
    size_t img_h = 0;
    size_t img_w = 0;

    Model(std::shared_ptr<OvApi> a, ov_model_t* p, size_t h, size_t w) : api(std::move(a)), ptr(p), img_h(h), img_w(w) {}
    ~Model() { if (ptr) api->ov_model_free(ptr); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
};

struct Core {
    std::shared_ptr<OvApi> api;
    ov_core_t* ptr = nullptr;

    explicit Core(const fs::path& cache_dir) : api(OvApi::instance()) {
        api->check(api->ov_core_create(&ptr), "ov_core_create");
        std::string cd = path_to_utf8(cache_dir);
        ov_property_t prop{"CACHE_DIR", cd.c_str()};
        api->ov_core_set_properties(ptr, nullptr, 1, &prop);
    }
    ~Core() { if (ptr) api->ov_core_free(ptr); }
    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    std::vector<std::string> available_devices() const {
        ov_available_devices_t devs{nullptr, 0};
        api->check(api->ov_core_get_available_devices(ptr, &devs), "available_devices");
        std::vector<std::string> out;
        out.reserve(devs.size);
        for (size_t i = 0; i < devs.size; ++i) {
            if (devs.devices[i]) out.emplace_back(devs.devices[i]);
        }
        api->ov_available_devices_free(&devs);
        return out;
    }

    Model read_model_u8_bgr_ppp(const fs::path& xml_path) const {
        std::string xml_u8 = path_to_utf8(xml_path);
        ov_model_t* raw_m = nullptr;
        api->check(api->ov_core_read_model(ptr, xml_u8.c_str(), nullptr, &raw_m), "read_model");

        ov_output_const_port_t* port = nullptr;
        api->check(api->ov_model_const_input_by_index(raw_m, 0, &port), "const_input");
        ov_shape_t sh{0, nullptr};
        int32_t st = api->ov_const_port_get_shape(port, &sh);
        api->ov_output_const_port_free(port);
        if (st != OV_OK || sh.rank < 4) {
            api->ov_shape_free(&sh);
            api->ov_model_free(raw_m);
            api->check(st, "input shape");
            throw std::runtime_error("Expected 4D input shape");
        }
        size_t img_h = static_cast<size_t>(sh.dims[2]);
        size_t img_w = static_cast<size_t>(sh.dims[3]);
        api->ov_shape_free(&sh);

        ov_preprocess_prepostprocessor_t* ppp = nullptr;
        api->check(api->ov_preprocess_prepostprocessor_create(raw_m, &ppp), "ppp_create");
        ov_preprocess_input_info_t* in_info = nullptr;
        api->check(api->ov_preprocess_prepostprocessor_get_input_info_by_index(ppp, 0, &in_info), "ppp_in");

        ov_preprocess_input_tensor_info_t* t_info = nullptr;
        api->check(api->ov_preprocess_input_info_get_tensor_info(in_info, &t_info), "ppp_tinfo");
        ov_layout_t* nhwc = nullptr;
        api->check(api->ov_layout_create("NHWC", &nhwc), "layout NHWC");
        api->check(api->ov_preprocess_input_tensor_info_set_element_type(t_info, OV_U8), "set_u8");
        api->check(api->ov_preprocess_input_tensor_info_set_layout(t_info, nhwc), "set_nhwc");
        api->check(api->ov_preprocess_input_tensor_info_set_color_format(t_info, OV_BGR), "set_bgr");
        api->ov_layout_free(nhwc);
        api->ov_preprocess_input_tensor_info_free(t_info);

        ov_preprocess_preprocess_steps_t* steps = nullptr;
        api->check(api->ov_preprocess_input_info_get_preprocess_steps(in_info, &steps), "ppp_steps");
        api->check(api->ov_preprocess_preprocess_steps_convert_element_type(steps, OV_F32), "to_f32");
        api->check(api->ov_preprocess_preprocess_steps_convert_color(steps, OV_RGB), "to_rgb");
        api->check(api->ov_preprocess_preprocess_steps_scale(steps, 255.0f), "scale255");
        api->ov_preprocess_preprocess_steps_free(steps);

        ov_preprocess_input_model_info_t* m_info = nullptr;
        api->check(api->ov_preprocess_input_info_get_model_info(in_info, &m_info), "ppp_minfo");
        ov_layout_t* nchw = nullptr;
        api->check(api->ov_layout_create("NCHW", &nchw), "layout NCHW");
        api->check(api->ov_preprocess_input_model_info_set_layout(m_info, nchw), "set_nchw");
        api->ov_layout_free(nchw);
        api->ov_preprocess_input_model_info_free(m_info);
        api->ov_preprocess_input_info_free(in_info);

        ov_model_t* built = nullptr;
        api->check(api->ov_preprocess_prepostprocessor_build(ppp, &built), "ppp_build");
        api->ov_preprocess_prepostprocessor_free(ppp);
        api->ov_model_free(raw_m);
        return Model(api, built, img_h, img_w);
    }

    std::shared_ptr<CompiledModel> compile_model(const Model& m, const char* device, const char* hint) const {
        ov_property_t prop{"PERFORMANCE_HINT", hint};
        ov_compiled_model_t* cm = nullptr;
        api->check(api->ov_core_compile_model_props(ptr, m.ptr, device, 1, &prop, &cm), "compile_model");
        return std::make_shared<CompiledModel>(api, cm);
    }

    static std::shared_ptr<Core> shared() {
        static std::mutex mu;
        static std::shared_ptr<Core> c;
        std::lock_guard<std::mutex> lk(mu);
        if (!c) c = std::make_shared<Core>(AppPaths::instance().ov_cache_dir);
        return c;
    }
};

struct AcceleratorEngine {
    std::string device_name;
    std::shared_ptr<CompiledModel> compiled;
    size_t n_ireq = 4;
};

inline std::vector<AcceleratorEngine> compile_work_stealing_engines(
    const Core& core,
    const Model& model,
    const std::string& req_device) {
    auto avail = core.available_devices();
    auto has_dev = [&](const char* d) {
        return std::find(avail.begin(), avail.end(), d) != avail.end();
    };
    std::vector<AcceleratorEngine> engines;
    std::string dev = req_device;
    if (const char* env_dev = std::getenv("PITCHVISION_DEVICE")) {
        if (*env_dev) dev = env_dev;
    }
    std::transform(dev.begin(), dev.end(), dev.begin(), [](unsigned char c) { return static_cast<char>(std::toupper(c)); });

    if (dev == "GPU" || dev == "AUTO" || dev == "MULTI") {
        if (has_dev("GPU")) {
            try {
                engines.push_back({"GPU", core.compile_model(model, "GPU", "LATENCY"), 4});
            } catch (...) {}
        }
        if (has_dev("NPU")) {
            try {
                auto cn = core.compile_model(model, "NPU", "THROUGHPUT");
                size_t opt_n = std::clamp<size_t>(cn->optimal_n_ireq(), 4, 8);
                engines.push_back({"NPU", cn, opt_n});
            } catch (...) {}
        }
    } else if (dev == "NPU" && has_dev("NPU")) {
        auto cn = core.compile_model(model, "NPU", "THROUGHPUT");
        size_t opt_n = std::clamp<size_t>(cn->optimal_n_ireq(), 4, 8);
        engines.push_back({"NPU", cn, opt_n});
    }

    if (engines.empty()) {
        const char* fb = has_dev(dev.c_str()) ? dev.c_str() : (has_dev("GPU") ? "GPU" : "CPU");
        const char* hint = (std::strcmp(fb, "GPU") == 0) ? "LATENCY" : "THROUGHPUT";
        auto cf = core.compile_model(model, fb, hint);
        size_t n_req = (std::strcmp(fb, "GPU") == 0) ? 4 : std::clamp<size_t>(cf->optimal_n_ireq(), 4, 8);
        engines.push_back({fb, cf, n_req});
    }
    return engines;
}

} // namespace pv::ov
