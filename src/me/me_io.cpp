#include "me/me.hpp"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace me {

void pad_luma(const uint8_t* src, int width, int height, Plane& out) {
    out.width = (width + kBlock - 1) / kBlock * kBlock;
    out.height = (height + kBlock - 1) / kBlock * kBlock;
    out.data.resize(static_cast<size_t>(out.width) * out.height);
    for (int y = 0; y < out.height; y++) {
        const uint8_t* row = src + static_cast<size_t>(std::min(y, height - 1)) * width;
        uint8_t* dst = out.data.data() + static_cast<size_t>(y) * out.width;
        std::memcpy(dst, row, width);
        std::fill(dst + width, dst + out.width, row[width - 1]);
    }
}

MvHeader make_header(int width, int height, int radius, int frames) {
    MvHeader h{};
    std::memcpy(h.magic, "MEMV", 4);
    h.version = 1;
    h.block = kBlock;
    h.width = static_cast<uint32_t>(width);
    h.height = static_cast<uint32_t>(height);
    h.mb_cols = static_cast<uint32_t>((width + kBlock - 1) / kBlock);
    h.mb_rows = static_cast<uint32_t>((height + kBlock - 1) / kBlock);
    h.radius = static_cast<uint32_t>(radius);
    h.frames = static_cast<uint32_t>(frames);
    return h;
}

std::string stats_json(const std::vector<Stat>& stats, const RunInfo& info) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "[\n";
    for (size_t i = 0; i < stats.size(); i++) {
        const Stat& s = stats[i];
        out << "  {\"etap\": \"" << s.stage << "\", \"czas_ms\": " << s.time_ms
            << ", \"kandydaci\": " << s.candidates << ", \"psnr_y\": ";
        if (s.psnr_y < 0.0) out << "null";
        else out << s.psnr_y;
        out << ", \"urzadzenie\": \"" << info.device << "\", \"rozdzielczosc\": \"" << info.width << "x"
            << info.height << "\", \"klatki\": " << info.frames << ", \"watki\": " << info.threads << "}";
        out << (i + 1 < stats.size() ? ",\n" : "\n");
    }
    out << "]\n";
    return out.str();
}

}
