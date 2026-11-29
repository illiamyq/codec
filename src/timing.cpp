#include "timing.hpp"
#include <cstdio>
#include <sstream>

std::string to_json(const std::vector<StageRecord>& records) {
    std::ostringstream out;
    out << "[\n";
    for (size_t i = 0; i < records.size(); i++) {
        const StageRecord& r = records[i];
        char time_buf[64];
        std::snprintf(time_buf, sizeof(time_buf), "%.3f", r.time_ms);
        out << "  {\"etap\": \"" << r.stage << "\", \"czas_ms\": " << time_buf
            << ", \"bajty\": " << r.bytes << ", \"urzadzenie\": \"" << r.device
            << "\", \"rozdzielczosc\": \"" << r.width << "x" << r.height
            << "\", \"klatki\": " << r.frames << ", \"watki\": " << r.threads << "}";
        out << (i + 1 < records.size() ? ",\n" : "\n");
    }
    out << "]\n";
    return out.str();
}