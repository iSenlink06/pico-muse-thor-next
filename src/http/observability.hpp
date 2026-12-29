#pragma once

#include <cctype>
#include <cstdint>
#include <dlfcn.h>
#include <string>
#include <string_view>
#include <vector>

namespace pico_obs {

struct NvmlSample {
    bool   ok            = false;
    double power_w       = -1.0;
    double power_limit_w = -1.0;
    double temp_c        = -1.0;
    double util_pct      = -1.0;
    int    sm_clock_mhz  = 0;
    int    pcie_gen      = 0;
    int    pcie_gen_max  = 0;
    int    pcie_width    = 0;
    int    pcie_width_max = 0;
};

// Optional runtime NVML loader via dlopen("libnvidia-ml.so.1").
// Works on x86_64/aarch64 discrete GPUs (A100/RTX3090) and silently no-ops on DRIVE Thor.
class NvmlProbe {
public:
    NvmlProbe() = default;
    ~NvmlProbe() { shutdown(); }

    NvmlProbe(const NvmlProbe&) = delete;
    NvmlProbe& operator=(const NvmlProbe&) = delete;

    void init(const std::string& pci_bus_id) {
        if (tried_init_) return;
        tried_init_ = true;

        lib_ = ::dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!lib_) return;

        auto fn_init = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlInit_v2"));
        if (!fn_init) fn_init = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlInit"));
        fn_shutdown_ = reinterpret_cast<int(*)()>(::dlsym(lib_, "nvmlShutdown"));
        if (!fn_init || fn_init() != 0) {
            ::dlclose(lib_);
            lib_ = nullptr;
            return;
        }
        inited_ = true;

        using ByBusFn = int(*)(const char*, void**);
        using ByIdxFn = int(*)(unsigned int, void**);
        auto fn_by_bus = reinterpret_cast<ByBusFn>(::dlsym(lib_, "nvmlDeviceGetHandleByPciBusId_v2"));
        if (!fn_by_bus) fn_by_bus = reinterpret_cast<ByBusFn>(::dlsym(lib_, "nvmlDeviceGetHandleByPciBusId"));
        auto fn_by_idx = reinterpret_cast<ByIdxFn>(::dlsym(lib_, "nvmlDeviceGetHandleByIndex_v2"));
        if (!fn_by_idx) fn_by_idx = reinterpret_cast<ByIdxFn>(::dlsym(lib_, "nvmlDeviceGetHandleByIndex"));

        if (!pci_bus_id.empty() && fn_by_bus) {
            if (fn_by_bus(pci_bus_id.c_str(), &dev_) != 0) dev_ = nullptr;
        }
        if (!dev_ && fn_by_idx) {
            if (fn_by_idx(0, &dev_) != 0) dev_ = nullptr;
        }
        if (!dev_) {
            shutdown();
            return;
        }

        fn_power_       = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetPowerUsage"));
        fn_power_lim_   = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetEnforcedPowerLimit"));
        if (!fn_power_lim_) {
            fn_power_lim_ = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetPowerManagementLimit"));
        }
        fn_temp_        = reinterpret_cast<int(*)(void*, int, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetTemperature"));
        fn_util_        = reinterpret_cast<int(*)(void*, NvmlUtil*)>(::dlsym(lib_, "nvmlDeviceGetUtilizationRates"));
        fn_clock_       = reinterpret_cast<int(*)(void*, int, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetClockInfo"));
        fn_pcie_gen_    = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetCurrPcieLinkGeneration"));
        fn_pcie_gen_mx_ = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetMaxPcieLinkGeneration"));
        fn_pcie_w_      = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetCurrPcieLinkWidth"));
        fn_pcie_w_mx_   = reinterpret_cast<int(*)(void*, unsigned int*)>(::dlsym(lib_, "nvmlDeviceGetMaxPcieLinkWidth"));
    }

    bool available() const { return inited_ && dev_ != nullptr; }

    NvmlSample sample() const {
        NvmlSample s;
        if (!available()) return s;
        s.ok = true;
        unsigned int v = 0;
        if (fn_power_ && fn_power_(dev_, &v) == 0) {
            s.power_w = static_cast<double>(v) / 1000.0;
        }
        if (fn_power_lim_ && fn_power_lim_(dev_, &v) == 0 && v > 0) {
            s.power_limit_w = static_cast<double>(v) / 1000.0;
        }
        if (fn_temp_ && fn_temp_(dev_, 0 /*NVML_TEMPERATURE_GPU*/, &v) == 0) {
            s.temp_c = static_cast<double>(v);
        }
        NvmlUtil u{};
        if (fn_util_ && fn_util_(dev_, &u) == 0) {
            s.util_pct = static_cast<double>(u.gpu);
        }
        if (fn_clock_ && fn_clock_(dev_, 1 /*NVML_CLOCK_SM*/, &v) == 0) {
            s.sm_clock_mhz = static_cast<int>(v);
        }
        if (fn_pcie_gen_ && fn_pcie_gen_(dev_, &v) == 0) s.pcie_gen = static_cast<int>(v);
        if (fn_pcie_gen_mx_ && fn_pcie_gen_mx_(dev_, &v) == 0) s.pcie_gen_max = static_cast<int>(v);
        if (fn_pcie_w_ && fn_pcie_w_(dev_, &v) == 0) s.pcie_width = static_cast<int>(v);
        if (fn_pcie_w_mx_ && fn_pcie_w_mx_(dev_, &v) == 0) s.pcie_width_max = static_cast<int>(v);
        return s;
    }

    void shutdown() {
        if (inited_ && fn_shutdown_) {
            fn_shutdown_();
        }
        inited_ = false;
        dev_ = nullptr;
        if (lib_) {
            ::dlclose(lib_);
            lib_ = nullptr;
        }
    }

private:
    struct NvmlUtil {
        unsigned int gpu;
        unsigned int memory;
    };

    bool  tried_init_ = false;
    bool  inited_     = false;
    void* lib_        = nullptr;
    void* dev_        = nullptr;

    int (*fn_shutdown_)()                             = nullptr;
    int (*fn_power_)(void*, unsigned int*)            = nullptr;
    int (*fn_power_lim_)(void*, unsigned int*)        = nullptr;
    int (*fn_temp_)(void*, int, unsigned int*)        = nullptr;
    int (*fn_util_)(void*, NvmlUtil*)                 = nullptr;
    int (*fn_clock_)(void*, int, unsigned int*)       = nullptr;
    int (*fn_pcie_gen_)(void*, unsigned int*)         = nullptr;
    int (*fn_pcie_gen_mx_)(void*, unsigned int*)      = nullptr;
    int (*fn_pcie_w_)(void*, unsigned int*)           = nullptr;
    int (*fn_pcie_w_mx_)(void*, unsigned int*)        = nullptr;
};

// Cold-path repair for slightly damaged tool-call JSON values (trailing commas,
// truncated string quotes, or missing closing braces/brackets).
inline bool try_repair_json_string(std::string_view raw, std::string& out_repaired) {
    size_t b = 0, e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    if (b >= e) return false;
    std::string_view s = raw.substr(b, e - b);
    if (s.front() != '{' && s.front() != '[') return false;

    out_repaired.clear();
    out_repaired.reserve(s.size() + 8);
    std::vector<char> stack;
    bool in_str = false;
    bool esc = false;

    for (size_t i = 0; i < s.size(); ++i) {
        char c = s[i];
        if (in_str) {
            out_repaired.push_back(c);
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
            out_repaired.push_back(c);
        } else if (c == '{') {
            stack.push_back('}');
            out_repaired.push_back(c);
        } else if (c == '[') {
            stack.push_back(']');
            out_repaired.push_back(c);
        } else if (c == '}' || c == ']') {
            // Strip trailing comma immediately preceding a closer
            size_t k = out_repaired.size();
            while (k > 0 && std::isspace(static_cast<unsigned char>(out_repaired[k - 1]))) --k;
            if (k > 0 && out_repaired[k - 1] == ',') {
                out_repaired.erase(k - 1, 1);
            }
            if (!stack.empty() && stack.back() == c) {
                stack.pop_back();
            }
            out_repaired.push_back(c);
        } else {
            out_repaired.push_back(c);
        }
    }

    if (in_str) {
        if (esc && !out_repaired.empty()) out_repaired.pop_back();
        out_repaired.push_back('"');
    }

    if (!stack.empty()) {
        // Strip dangling trailing comma or colon at EOF before closing containers
        while (!out_repaired.empty() && std::isspace(static_cast<unsigned char>(out_repaired.back()))) {
            out_repaired.pop_back();
        }
        if (!out_repaired.empty() && out_repaired.back() == ',') {
            out_repaired.pop_back();
        }
        while (!stack.empty()) {
            out_repaired.push_back(stack.back());
            stack.pop_back();
        }
    }

    return out_repaired != s;
}

}  // namespace pico_obs
