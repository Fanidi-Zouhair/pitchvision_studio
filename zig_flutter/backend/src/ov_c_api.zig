//! Dynamic OpenVINO 2026.4.1 C API bindings via Win32 LoadLibraryExW / GetProcAddress.
const std = @import("std");
const c = std.c;

pub const HMODULE = ?*anyopaque;
pub const FARPROC = ?*anyopaque;

extern "kernel32" fn LoadLibraryExW(lpLibFileName: [*:0]const u16, hFile: ?*anyopaque, dwFlags: u32) callconv(.winapi) HMODULE;
extern "kernel32" fn LoadLibraryW(lpLibFileName: [*:0]const u16) callconv(.winapi) HMODULE;
extern "kernel32" fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) FARPROC;
extern "kernel32" fn MultiByteToWideChar(CodePage: u32, dwFlags: u32, lpMultiByteStr: [*]const u8, cbMultiByte: i32, lpWideCharStr: ?[*]u16, cchWideChar: i32) callconv(.winapi) i32;
extern "kernel32" fn _putenv_s(name: [*:0]const u8, value: [*:0]const u8) callconv(.winapi) i32;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
extern "c" fn putenv(str: [*:0]u8) i32;
extern "c" fn snprintf(buf: [*]u8, n: usize, fmt: [*:0]const u8, ...) c_int;

pub const OvCore = opaque {};
pub const OvModel = opaque {};
pub const OvCompiledModel = opaque {};
pub const OvInferRequest = opaque {};
pub const OvTensor = opaque {};
pub const OvLayout = opaque {};
pub const OvPrePostProcessor = opaque {};
pub const OvInputInfo = opaque {};
pub const OvInputTensorInfo = opaque {};
pub const OvInputModelInfo = opaque {};
pub const OvSteps = opaque {};
pub const OvConstPort = opaque {};

pub const OvShape = extern struct {
    rank: i64,
    dims: ?[*]i64,
};

pub const OvAvailableDevices = extern struct {
    devices: ?[*][*:0]u8,
    size: usize,
};

pub const OvProperty = extern struct {
    key: [*:0]const u8,
    value: ?*const anyopaque,
};

pub const OV_OK: i32 = 0;
pub const OV_F32: i32 = 4;
pub const OV_U8: i32 = 16;
pub const OV_RGB: i32 = 5;
pub const OV_BGR: i32 = 6;

pub const Api = struct {
    dll: HMODULE,
    ov_core_create: *const fn (*?*OvCore) callconv(.c) i32,
    ov_core_free: *const fn (*OvCore) callconv(.c) void,
    ov_core_set_properties: *const fn (*const OvCore, ?[*:0]const u8, usize, [*]const OvProperty) callconv(.c) i32,
    ov_core_get_available_devices: *const fn (*const OvCore, *OvAvailableDevices) callconv(.c) i32,
    ov_available_devices_free: *const fn (*OvAvailableDevices) callconv(.c) void,
    ov_core_read_model: *const fn (*const OvCore, [*:0]const u8, ?[*:0]const u8, *?*OvModel) callconv(.c) i32,
    ov_core_compile_model_props: *const fn (*const OvCore, *const OvModel, [*:0]const u8, usize, [*]const OvProperty, *?*OvCompiledModel) callconv(.c) i32,

    ov_model_free: *const fn (*OvModel) callconv(.c) void,
    ov_model_const_input_by_index: *const fn (*const OvModel, usize, *?*OvConstPort) callconv(.c) i32,
    ov_const_port_get_shape: *const fn (*const OvConstPort, *OvShape) callconv(.c) i32,
    ov_output_const_port_free: *const fn (*OvConstPort) callconv(.c) void,
    ov_shape_free: *const fn (*OvShape) callconv(.c) void,

    ov_layout_create: *const fn ([*:0]const u8, *?*OvLayout) callconv(.c) i32,
    ov_layout_free: *const fn (*OvLayout) callconv(.c) void,

    ov_preprocess_prepostprocessor_create: *const fn (*const OvModel, *?*OvPrePostProcessor) callconv(.c) i32,
    ov_preprocess_prepostprocessor_free: *const fn (*OvPrePostProcessor) callconv(.c) void,
    ov_preprocess_prepostprocessor_get_input_info_by_index: *const fn (*const OvPrePostProcessor, usize, *?*OvInputInfo) callconv(.c) i32,
    ov_preprocess_input_info_free: *const fn (*OvInputInfo) callconv(.c) void,
    ov_preprocess_input_info_get_tensor_info: *const fn (*const OvInputInfo, *?*OvInputTensorInfo) callconv(.c) i32,
    ov_preprocess_input_tensor_info_free: *const fn (*OvInputTensorInfo) callconv(.c) void,
    ov_preprocess_input_tensor_info_set_element_type: *const fn (*OvInputTensorInfo, i32) callconv(.c) i32,
    ov_preprocess_input_tensor_info_set_layout: *const fn (*OvInputTensorInfo, *OvLayout) callconv(.c) i32,
    ov_preprocess_input_tensor_info_set_color_format: *const fn (*OvInputTensorInfo, i32) callconv(.c) i32,
    ov_preprocess_input_info_get_preprocess_steps: *const fn (*const OvInputInfo, *?*OvSteps) callconv(.c) i32,
    ov_preprocess_preprocess_steps_free: *const fn (*OvSteps) callconv(.c) void,
    ov_preprocess_preprocess_steps_convert_element_type: *const fn (*OvSteps, i32) callconv(.c) i32,
    ov_preprocess_preprocess_steps_convert_color: *const fn (*OvSteps, i32) callconv(.c) i32,
    ov_preprocess_preprocess_steps_scale: *const fn (*OvSteps, f32) callconv(.c) i32,
    ov_preprocess_input_info_get_model_info: *const fn (*const OvInputInfo, *?*OvInputModelInfo) callconv(.c) i32,
    ov_preprocess_input_model_info_free: *const fn (*OvInputModelInfo) callconv(.c) void,
    ov_preprocess_input_model_info_set_layout: *const fn (*OvInputModelInfo, *OvLayout) callconv(.c) i32,
    ov_preprocess_prepostprocessor_build: *const fn (*const OvPrePostProcessor, *?*OvModel) callconv(.c) i32,

    ov_compiled_model_free: *const fn (*OvCompiledModel) callconv(.c) void,
    ov_compiled_model_outputs_size: *const fn (*const OvCompiledModel, *usize) callconv(.c) i32,
    ov_compiled_model_output_by_index: *const fn (*const OvCompiledModel, usize, *?*OvConstPort) callconv(.c) i32,
    ov_compiled_model_create_infer_request: *const fn (*const OvCompiledModel, *?*OvInferRequest) callconv(.c) i32,
    ov_compiled_model_get_property: *const fn (*const OvCompiledModel, [*:0]const u8, *?[*:0]u8) callconv(.c) i32,

    ov_infer_request_free: *const fn (*OvInferRequest) callconv(.c) void,
    ov_infer_request_start_async: *const fn (*OvInferRequest) callconv(.c) i32,
    ov_infer_request_wait: *const fn (*OvInferRequest) callconv(.c) i32,
    ov_infer_request_get_input_tensor_by_index: *const fn (*const OvInferRequest, usize, *?*OvTensor) callconv(.c) i32,
    ov_infer_request_get_output_tensor_by_index: *const fn (*const OvInferRequest, usize, *?*OvTensor) callconv(.c) i32,

    ov_tensor_free: *const fn (*OvTensor) callconv(.c) void,
    ov_tensor_data: *const fn (*const OvTensor, *?*anyopaque) callconv(.c) i32,
    ov_tensor_get_byte_size: *const fn (*const OvTensor, *usize) callconv(.c) i32,
    ov_tensor_get_shape: *const fn (*const OvTensor, *OvShape) callconv(.c) i32,

    ov_get_error_info: *const fn (i32) callconv(.c) ?[*:0]const u8,
    ov_free: *const fn ([*:0]u8) callconv(.c) void,

    pub fn check(self: *const Api, st: i32, ctx: [*:0]const u8) !void {
        if (st == OV_OK) return;
        const msg = self.ov_get_error_info(st) orelse "unknown";
        _ = c.printf("[OV ERROR] %s (status=%d): %s\n", ctx, st, msg);
        return error.OpenVinoError;
    }
};

fn loadSym(comptime T: type, dll: HMODULE, name: [*:0]const u8) !T {
    const p = GetProcAddress(dll, name) orelse {
        _ = c.printf("[OV ERROR] Missing symbol: %s\n", name);
        return error.MissingSymbol;
    };
    return @ptrCast(@alignCast(p));
}

pub fn utf8ToWideBuf(utf8: []const u8, out: []u16) usize {
    if (utf8.len == 0 or out.len == 0) return 0;
    const n = MultiByteToWideChar(65001, 0, utf8.ptr, @intCast(utf8.len), out.ptr, @intCast(out.len - 1));
    if (n <= 0) return 0;
    const nu: usize = @intCast(n);
    out[nu] = 0;
    return nu;
}

fn fileExists(path_z: [*:0]const u8) bool {
    const f = c.fopen(path_z, "rb") orelse return false;
    _ = c.fclose(f);
    return true;
}

var g_api_init: bool = false;
var g_api: Api = undefined;
var g_core: ?*OvCore = null;

pub fn getSharedApiAndCore(cache_dir_z: [*:0]const u8) !struct { api: *Api, core: *OvCore } {
    if (g_api_init and g_core != null) {
        return .{ .api = &g_api, .core = g_core.? };
    }

    var libs_dir_buf: [512]u8 = undefined;
    var found: bool = false;

    if (getenv("OPENVINO_LIB_DIR")) |env_p| {
        const s = std.mem.span(env_p);
        var test_buf: [560]u8 = undefined;
        const n = snprintf(&test_buf, test_buf.len, "%s\\openvino_c.dll", s.ptr);
        if (n > 0 and fileExists(@ptrCast(&test_buf))) {
            _ = snprintf(&libs_dir_buf, libs_dir_buf.len, "%s", s.ptr);
            found = true;
        }
    }

    if (!found) {
        const home = getenv("USERPROFILE") orelse "C:\\Users\\hp";
        const rels = [_][*:0]const u8{
            "AppData\\Roaming\\Python\\Python314\\site-packages\\openvino\\libs",
            "AppData\\Roaming\\Python\\Python313\\site-packages\\openvino\\libs",
            "AppData\\Roaming\\Python\\Python312\\site-packages\\openvino\\libs",
            "AppData\\Roaming\\Python\\Python311\\site-packages\\openvino\\libs",
        };
        for (rels) |rel| {
            var test_buf: [600]u8 = undefined;
            _ = snprintf(&test_buf, test_buf.len, "%s\\%s\\openvino_c.dll", home, rel);
            if (fileExists(@ptrCast(&test_buf))) {
                _ = snprintf(&libs_dir_buf, libs_dir_buf.len, "%s\\%s", home, rel);
                found = true;
                break;
            }
        }
    }

    if (!found) return error.OpenVinoDllNotFound;

    const libs_dir_z: [*:0]const u8 = @ptrCast(&libs_dir_buf);
    const old_path = getenv("PATH") orelse "";
    var new_path_buf: [16384]u8 = undefined;
    _ = snprintf(&new_path_buf, new_path_buf.len, "PATH=%s;%s", libs_dir_z, old_path);
    _ = putenv(@ptrCast(&new_path_buf));

    var dll_u8: [600]u8 = undefined;
    const dn = snprintf(&dll_u8, dll_u8.len, "%s\\openvino_c.dll", libs_dir_z);
    var dll_w: [600]u16 = undefined;
    _ = utf8ToWideBuf(dll_u8[0..@intCast(dn)], &dll_w);

    var dll = LoadLibraryExW(@ptrCast(&dll_w), null, 0x00000008); // LOAD_WITH_ALTERED_SEARCH_PATH
    if (dll == null) dll = LoadLibraryW(@ptrCast(&dll_w));
    if (dll == null) return error.OpenVinoLoadFailed;

    g_api = .{
        .dll = dll,
        .ov_core_create = try loadSym(*const fn (*?*OvCore) callconv(.c) i32, dll, "ov_core_create"),
        .ov_core_free = try loadSym(*const fn (*OvCore) callconv(.c) void, dll, "ov_core_free"),
        .ov_core_set_properties = try loadSym(*const fn (*const OvCore, ?[*:0]const u8, usize, [*]const OvProperty) callconv(.c) i32, dll, "ov_core_set_properties"),
        .ov_core_get_available_devices = try loadSym(*const fn (*const OvCore, *OvAvailableDevices) callconv(.c) i32, dll, "ov_core_get_available_devices"),
        .ov_available_devices_free = try loadSym(*const fn (*OvAvailableDevices) callconv(.c) void, dll, "ov_available_devices_free"),
        .ov_core_read_model = try loadSym(*const fn (*const OvCore, [*:0]const u8, ?[*:0]const u8, *?*OvModel) callconv(.c) i32, dll, "ov_core_read_model"),
        .ov_core_compile_model_props = try loadSym(*const fn (*const OvCore, *const OvModel, [*:0]const u8, usize, [*]const OvProperty, *?*OvCompiledModel) callconv(.c) i32, dll, "ov_core_compile_model_props"),
        .ov_model_free = try loadSym(*const fn (*OvModel) callconv(.c) void, dll, "ov_model_free"),
        .ov_model_const_input_by_index = try loadSym(*const fn (*const OvModel, usize, *?*OvConstPort) callconv(.c) i32, dll, "ov_model_const_input_by_index"),
        .ov_const_port_get_shape = try loadSym(*const fn (*const OvConstPort, *OvShape) callconv(.c) i32, dll, "ov_const_port_get_shape"),
        .ov_output_const_port_free = try loadSym(*const fn (*OvConstPort) callconv(.c) void, dll, "ov_output_const_port_free"),
        .ov_shape_free = try loadSym(*const fn (*OvShape) callconv(.c) void, dll, "ov_shape_free"),
        .ov_layout_create = try loadSym(*const fn ([*:0]const u8, *?*OvLayout) callconv(.c) i32, dll, "ov_layout_create"),
        .ov_layout_free = try loadSym(*const fn (*OvLayout) callconv(.c) void, dll, "ov_layout_free"),
        .ov_preprocess_prepostprocessor_create = try loadSym(*const fn (*const OvModel, *?*OvPrePostProcessor) callconv(.c) i32, dll, "ov_preprocess_prepostprocessor_create"),
        .ov_preprocess_prepostprocessor_free = try loadSym(*const fn (*OvPrePostProcessor) callconv(.c) void, dll, "ov_preprocess_prepostprocessor_free"),
        .ov_preprocess_prepostprocessor_get_input_info_by_index = try loadSym(*const fn (*const OvPrePostProcessor, usize, *?*OvInputInfo) callconv(.c) i32, dll, "ov_preprocess_prepostprocessor_get_input_info_by_index"),
        .ov_preprocess_input_info_free = try loadSym(*const fn (*OvInputInfo) callconv(.c) void, dll, "ov_preprocess_input_info_free"),
        .ov_preprocess_input_info_get_tensor_info = try loadSym(*const fn (*const OvInputInfo, *?*OvInputTensorInfo) callconv(.c) i32, dll, "ov_preprocess_input_info_get_tensor_info"),
        .ov_preprocess_input_tensor_info_free = try loadSym(*const fn (*OvInputTensorInfo) callconv(.c) void, dll, "ov_preprocess_input_tensor_info_free"),
        .ov_preprocess_input_tensor_info_set_element_type = try loadSym(*const fn (*OvInputTensorInfo, i32) callconv(.c) i32, dll, "ov_preprocess_input_tensor_info_set_element_type"),
        .ov_preprocess_input_tensor_info_set_layout = try loadSym(*const fn (*OvInputTensorInfo, *OvLayout) callconv(.c) i32, dll, "ov_preprocess_input_tensor_info_set_layout"),
        .ov_preprocess_input_tensor_info_set_color_format = try loadSym(*const fn (*OvInputTensorInfo, i32) callconv(.c) i32, dll, "ov_preprocess_input_tensor_info_set_color_format"),
        .ov_preprocess_input_info_get_preprocess_steps = try loadSym(*const fn (*const OvInputInfo, *?*OvSteps) callconv(.c) i32, dll, "ov_preprocess_input_info_get_preprocess_steps"),
        .ov_preprocess_preprocess_steps_free = try loadSym(*const fn (*OvSteps) callconv(.c) void, dll, "ov_preprocess_preprocess_steps_free"),
        .ov_preprocess_preprocess_steps_convert_element_type = try loadSym(*const fn (*OvSteps, i32) callconv(.c) i32, dll, "ov_preprocess_preprocess_steps_convert_element_type"),
        .ov_preprocess_preprocess_steps_convert_color = try loadSym(*const fn (*OvSteps, i32) callconv(.c) i32, dll, "ov_preprocess_preprocess_steps_convert_color"),
        .ov_preprocess_preprocess_steps_scale = try loadSym(*const fn (*OvSteps, f32) callconv(.c) i32, dll, "ov_preprocess_preprocess_steps_scale"),
        .ov_preprocess_input_info_get_model_info = try loadSym(*const fn (*const OvInputInfo, *?*OvInputModelInfo) callconv(.c) i32, dll, "ov_preprocess_input_info_get_model_info"),
        .ov_preprocess_input_model_info_free = try loadSym(*const fn (*OvInputModelInfo) callconv(.c) void, dll, "ov_preprocess_input_model_info_free"),
        .ov_preprocess_input_model_info_set_layout = try loadSym(*const fn (*OvInputModelInfo, *OvLayout) callconv(.c) i32, dll, "ov_preprocess_input_model_info_set_layout"),
        .ov_preprocess_prepostprocessor_build = try loadSym(*const fn (*const OvPrePostProcessor, *?*OvModel) callconv(.c) i32, dll, "ov_preprocess_prepostprocessor_build"),
        .ov_compiled_model_free = try loadSym(*const fn (*OvCompiledModel) callconv(.c) void, dll, "ov_compiled_model_free"),
        .ov_compiled_model_outputs_size = try loadSym(*const fn (*const OvCompiledModel, *usize) callconv(.c) i32, dll, "ov_compiled_model_outputs_size"),
        .ov_compiled_model_output_by_index = try loadSym(*const fn (*const OvCompiledModel, usize, *?*OvConstPort) callconv(.c) i32, dll, "ov_compiled_model_output_by_index"),
        .ov_compiled_model_create_infer_request = try loadSym(*const fn (*const OvCompiledModel, *?*OvInferRequest) callconv(.c) i32, dll, "ov_compiled_model_create_infer_request"),
        .ov_compiled_model_get_property = try loadSym(*const fn (*const OvCompiledModel, [*:0]const u8, *?[*:0]u8) callconv(.c) i32, dll, "ov_compiled_model_get_property"),
        .ov_infer_request_free = try loadSym(*const fn (*OvInferRequest) callconv(.c) void, dll, "ov_infer_request_free"),
        .ov_infer_request_start_async = try loadSym(*const fn (*OvInferRequest) callconv(.c) i32, dll, "ov_infer_request_start_async"),
        .ov_infer_request_wait = try loadSym(*const fn (*OvInferRequest) callconv(.c) i32, dll, "ov_infer_request_wait"),
        .ov_infer_request_get_input_tensor_by_index = try loadSym(*const fn (*const OvInferRequest, usize, *?*OvTensor) callconv(.c) i32, dll, "ov_infer_request_get_input_tensor_by_index"),
        .ov_infer_request_get_output_tensor_by_index = try loadSym(*const fn (*const OvInferRequest, usize, *?*OvTensor) callconv(.c) i32, dll, "ov_infer_request_get_output_tensor_by_index"),
        .ov_tensor_free = try loadSym(*const fn (*OvTensor) callconv(.c) void, dll, "ov_tensor_free"),
        .ov_tensor_data = try loadSym(*const fn (*const OvTensor, *?*anyopaque) callconv(.c) i32, dll, "ov_tensor_data"),
        .ov_tensor_get_byte_size = try loadSym(*const fn (*const OvTensor, *usize) callconv(.c) i32, dll, "ov_tensor_get_byte_size"),
        .ov_tensor_get_shape = try loadSym(*const fn (*const OvTensor, *OvShape) callconv(.c) i32, dll, "ov_tensor_get_shape"),
        .ov_get_error_info = try loadSym(*const fn (i32) callconv(.c) ?[*:0]const u8, dll, "ov_get_error_info"),
        .ov_free = try loadSym(*const fn ([*:0]u8) callconv(.c) void, dll, "ov_free"),
    };
    g_api_init = true;

    var core_ptr: ?*OvCore = null;
    try g_api.check(g_api.ov_core_create(&core_ptr), "ov_core_create");
    const prop = [_]OvProperty{.{ .key = "CACHE_DIR", .value = @ptrCast(cache_dir_z) }};
    _ = g_api.ov_core_set_properties(core_ptr.?, null, 1, &prop);
    g_core = core_ptr;

    return .{ .api = &g_api, .core = core_ptr.? };
}

pub const Engine = struct {
    device: [8]u8,
    device_len: usize,
    compiled: *OvCompiledModel,
    n_ireq: usize,
};

pub fn readModelU8BgrPpp(api: *const Api, core: *const OvCore, xml_z: [*:0]const u8) !struct { model: *OvModel, h: usize, w: usize } {
    var raw_m: ?*OvModel = null;
    try api.check(api.ov_core_read_model(core, xml_z, null, &raw_m), "read_model");
    defer api.ov_model_free(raw_m.?);

    var port: ?*OvConstPort = null;
    try api.check(api.ov_model_const_input_by_index(raw_m.?, 0, &port), "const_input");
    var sh = OvShape{ .rank = 0, .dims = null };
    const st = api.ov_const_port_get_shape(port.?, &sh);
    api.ov_output_const_port_free(port.?);
    try api.check(st, "input_shape");
    if (sh.rank < 4 or sh.dims == null) {
        api.ov_shape_free(&sh);
        return error.BadInputShape;
    }
    const img_h: usize = @intCast(sh.dims.?[2]);
    const img_w: usize = @intCast(sh.dims.?[3]);
    api.ov_shape_free(&sh);

    var ppp: ?*OvPrePostProcessor = null;
    try api.check(api.ov_preprocess_prepostprocessor_create(raw_m.?, &ppp), "ppp_create");
    defer api.ov_preprocess_prepostprocessor_free(ppp.?);

    var in_info: ?*OvInputInfo = null;
    try api.check(api.ov_preprocess_prepostprocessor_get_input_info_by_index(ppp.?, 0, &in_info), "ppp_in");
    defer api.ov_preprocess_input_info_free(in_info.?);

    var t_info: ?*OvInputTensorInfo = null;
    try api.check(api.ov_preprocess_input_info_get_tensor_info(in_info.?, &t_info), "ppp_tinfo");
    defer api.ov_preprocess_input_tensor_info_free(t_info.?);

    var nhwc: ?*OvLayout = null;
    try api.check(api.ov_layout_create("NHWC", &nhwc), "layout_nhwc");
    defer api.ov_layout_free(nhwc.?);

    try api.check(api.ov_preprocess_input_tensor_info_set_element_type(t_info.?, OV_U8), "set_u8");
    try api.check(api.ov_preprocess_input_tensor_info_set_layout(t_info.?, nhwc.?), "set_nhwc");
    try api.check(api.ov_preprocess_input_tensor_info_set_color_format(t_info.?, OV_BGR), "set_bgr");

    var steps: ?*OvSteps = null;
    try api.check(api.ov_preprocess_input_info_get_preprocess_steps(in_info.?, &steps), "ppp_steps");
    defer api.ov_preprocess_preprocess_steps_free(steps.?);
    try api.check(api.ov_preprocess_preprocess_steps_convert_element_type(steps.?, OV_F32), "to_f32");
    try api.check(api.ov_preprocess_preprocess_steps_convert_color(steps.?, OV_RGB), "to_rgb");
    try api.check(api.ov_preprocess_preprocess_steps_scale(steps.?, 255.0), "scale255");

    var m_info: ?*OvInputModelInfo = null;
    try api.check(api.ov_preprocess_input_info_get_model_info(in_info.?, &m_info), "ppp_minfo");
    defer api.ov_preprocess_input_model_info_free(m_info.?);
    var nchw: ?*OvLayout = null;
    try api.check(api.ov_layout_create("NCHW", &nchw), "layout_nchw");
    defer api.ov_layout_free(nchw.?);
    try api.check(api.ov_preprocess_input_model_info_set_layout(m_info.?, nchw.?), "set_nchw");

    var built: ?*OvModel = null;
    try api.check(api.ov_preprocess_prepostprocessor_build(ppp.?, &built), "ppp_build");
    return .{ .model = built.?, .h = img_h, .w = img_w };
}

pub fn compileDualEngines(api: *const Api, core: *const OvCore, model: *const OvModel, out_engines: *[2]Engine) !usize {
    var devs = OvAvailableDevices{ .devices = null, .size = 0 };
    try api.check(api.ov_core_get_available_devices(core, &devs), "available_devices");
    defer api.ov_available_devices_free(&devs);

    var has_gpu = false;
    var has_npu = false;
    if (devs.devices) |arr| {
        for (0..devs.size) |i| {
            const name = std.mem.span(arr[i]);
            if (std.mem.eql(u8, name, "GPU")) has_gpu = true;
            if (std.mem.eql(u8, name, "NPU")) has_npu = true;
        }
    }

    var count: usize = 0;
    if (has_gpu) {
        const prop = [_]OvProperty{.{ .key = "PERFORMANCE_HINT", .value = @ptrCast("LATENCY") }};
        var cm: ?*OvCompiledModel = null;
        if (api.ov_core_compile_model_props(core, model, "GPU", 1, &prop, &cm) == OV_OK and cm != null) {
            var e: Engine = undefined;
            @memcpy(e.device[0..3], "GPU");
            e.device_len = 3;
            e.compiled = cm.?;
            e.n_ireq = 4;
            out_engines[count] = e;
            count += 1;
        }
    }
    if (has_npu) {
        const prop = [_]OvProperty{.{ .key = "PERFORMANCE_HINT", .value = @ptrCast("THROUGHPUT") }};
        var cm: ?*OvCompiledModel = null;
        if (api.ov_core_compile_model_props(core, model, "NPU", 1, &prop, &cm) == OV_OK and cm != null) {
            var val_p: ?[*:0]u8 = null;
            var opt_n: usize = 6;
            if (api.ov_compiled_model_get_property(cm.?, "OPTIMAL_NUMBER_OF_INFER_REQUESTS", &val_p) == OV_OK and val_p != null) {
                const s = std.mem.span(val_p.?);
                opt_n = std.fmt.parseInt(usize, s, 10) catch 6;
                api.ov_free(val_p.?);
            }
            if (opt_n < 4) opt_n = 4;
            if (opt_n > 8) opt_n = 8;
            var e: Engine = undefined;
            @memcpy(e.device[0..3], "NPU");
            e.device_len = 3;
            e.compiled = cm.?;
            e.n_ireq = opt_n;
            out_engines[count] = e;
            count += 1;
        }
    }
    if (count == 0) {
        const prop = [_]OvProperty{.{ .key = "PERFORMANCE_HINT", .value = @ptrCast("THROUGHPUT") }};
        var cm: ?*OvCompiledModel = null;
        try api.check(api.ov_core_compile_model_props(core, model, "CPU", 1, &prop, &cm), "compile_cpu");
        var e: Engine = undefined;
        @memcpy(e.device[0..3], "CPU");
        e.device_len = 3;
        e.compiled = cm.?;
        e.n_ireq = 4;
        out_engines[0] = e;
        count = 1;
    }
    return count;
}
