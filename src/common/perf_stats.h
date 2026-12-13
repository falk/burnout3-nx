#pragma once

#include <cstdlib>
#include <cstring>

namespace perfstats {

// Read after launch arguments have been installed. Existing diagnostic runs
// still request their counters, including dedicated ROI measurement builds.
inline bool Enabled() {
#if !defined(__SWITCH__) || defined(B3_ROI_BUILD) || defined(B3_RENDER_DIAGNOSTICS)
    return true;
#else
    static const bool enabled = [] {
        auto on = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::strcmp(value, "1") == 0;
        };
        return on("XBE_PERF_STATS") || on("B3_PERF_DIAG") || on("B3_RENDER_DIAG") || on("B3_DRAW_DUMP");
    }();
    return enabled;
#endif
}

}  // namespace perfstats
