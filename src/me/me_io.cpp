#include "me/me.hpp"
#include <algorithm>
#include <cmath>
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

void residual_to_luma(const std::vector<int16_t>& res, int width, int height, Plane& out) {
    out.width = width;
    out.height = height;
    out.data.resize(res.size());
    for (size_t i = 0; i < res.size(); i++) {
        out.data[i] = static_cast<uint8_t>(std::min(255, std::max(0, res[i] + 128)));
    }
}

void write_y4m_header(std::ostream& out, int width, int height, int fps_num, int fps_den) {
    out << "YUV4MPEG2 W" << width << " H" << height << " F" << fps_num << ":" << fps_den << " Ip A1:1 C420jpeg\n";
}

void write_y4m_luma(std::ostream& out, const Plane& plane, int width, int height) {
    out << "FRAME\n";
    for (int y = 0; y < height; y++) {
        out.write(reinterpret_cast<const char*>(plane.data.data() + static_cast<size_t>(y) * plane.width), width);
    }
    const std::vector<char> chroma(2 * static_cast<size_t>((width + 1) / 2) * ((height + 1) / 2), static_cast<char>(128));
    out.write(chroma.data(), static_cast<std::streamsize>(chroma.size()));
}

std::string stats_json(const std::vector<Stat>& stats, const RunInfo& info) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(3) << "[\n";
    for (size_t i = 0; i < stats.size(); i++) {
        const Stat& s = stats[i];
        out << "  {\"etap\": \"" << s.stage << "\", \"czas_ms\": " << s.time_ms
            << ", \"kandydaci\": " << s.candidates << ", \"psnr_y\": ";
        if (s.psnr_y < 0.0) out << "null";
        else if (std::isinf(s.psnr_y)) out << "\"Infinity\"";
        else out << std::setprecision(6) << s.psnr_y << std::setprecision(3);
        out << ", \"urzadzenie\": \"" << info.device << "\", \"rozdzielczosc\": \"" << info.width << "x"
            << info.height << "\", \"klatki\": " << info.frames << ", \"watki\": " << info.threads
            << ", \"wariant\": \"" << info.simd << "\"}";
        out << (i + 1 < stats.size() ? ",\n" : "\n");
    }
    out << "]\n";
    return out.str();
}

}
