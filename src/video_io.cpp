#include "video_io.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <sstream>

namespace {

bool has_extension(const std::string& path, const std::string& extension) {
    if (path.size() < extension.size()) return false;
    std::string tail = path.substr(path.size() - extension.size());
    std::transform(tail.begin(), tail.end(), tail.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return tail == extension;
}

}

bool VideoReader::open(const std::string& path, int width, int height, int fps, std::string& error) {
    file_.open(path, std::ios::binary);
    if (!file_) {
        error = "nie mozna otworzyc pliku: " + path;
        return false;
    }
    if (has_extension(path, ".y4m")) {
        y4m_ = true;
        return parse_y4m_header(error);
    }
    if (width <= 0 || height <= 0) {
        error = "dla surowego RGB24 wymagane --size WxH";
        return false;
    }
    info_.width = width;
    info_.height = height;
    info_.fps_num = fps > 0 ? fps : 30;
    info_.fps_den = 1;
    info_.format = PixelFormat::RGB24;
    frame_bytes_ = static_cast<size_t>(width) * height * 3;
    return true;
}

bool VideoReader::parse_y4m_header(std::string& error) {
    std::string line;
    std::getline(file_, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream tokens(line);
    std::string token;
    tokens >> token;
    if (token != "YUV4MPEG2") {
        error = "to nie jest plik Y4M";
        return false;
    }
    std::string chroma = "420jpeg";
    while (tokens >> token) {
        const std::string value = token.substr(1);
        switch (token[0]) {
        case 'W':
            info_.width = std::atoi(value.c_str());
            break;
        case 'H':
            info_.height = std::atoi(value.c_str());
            break;
        case 'C':
            chroma = value;
            break;
        case 'F': {
            const size_t colon = value.find(':');
            if (colon != std::string::npos) {
                info_.fps_num = std::atoi(value.substr(0, colon).c_str());
                info_.fps_den = std::atoi(value.substr(colon + 1).c_str());
            }
            break;
        }
        default:
            break;
        }
    }
    if (info_.width <= 0 || info_.height <= 0 || info_.fps_den <= 0) {
        error = "bledny naglowek Y4M";
        return false;
    }
    const size_t luma = static_cast<size_t>(info_.width) * info_.height;
    if (chroma == "420" || chroma == "420jpeg" || chroma == "420mpeg2" || chroma == "420paldv") {
        info_.format = PixelFormat::YUV420;
        const size_t cw = (static_cast<size_t>(info_.width) + 1) / 2;
        const size_t ch = (static_cast<size_t>(info_.height) + 1) / 2;
        frame_bytes_ = luma + 2 * cw * ch;
    } else if (chroma == "444") {
        info_.format = PixelFormat::YUV444;
        frame_bytes_ = 3 * luma;
    } else {
        error = "nieobslugiony format chroma: C" + chroma;
        return false;
    }
    return true;
}

FrameReadStatus VideoReader::next_into(uint8_t* dst, std::string& error) {
    error.clear();
    if (y4m_) {
        std::string line;
        if (!std::getline(file_, line)) {
            if (file_.eof() && !file_.bad()) return FrameReadStatus::end;
            error = "blad odczytu naglowka klatki Y4M";
            return FrameReadStatus::error;
        }
        if (file_.eof()) {
            error = "niepelny naglowek klatki Y4M";
            return FrameReadStatus::error;
        }
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const bool valid_marker =
            line == "FRAME" ||
            (line.size() > 5 && line.compare(0, 5, "FRAME") == 0 &&
             std::isspace(static_cast<unsigned char>(line[5])));
        if (!valid_marker) {
            error = "bledny naglowek klatki Y4M";
            return FrameReadStatus::error;
        }
    }
    file_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(frame_bytes_));
    const size_t bytes_read = static_cast<size_t>(file_.gcount());
    if (bytes_read == frame_bytes_) return FrameReadStatus::frame;
    if (!y4m_ && bytes_read == 0 && file_.eof() && !file_.bad()) {
        return FrameReadStatus::end;
    }
    if (file_.bad()) {
        error = "blad odczytu danych klatki";
    } else {
        error = "niepelna klatka: odczytano " + std::to_string(bytes_read) +
                " z " + std::to_string(frame_bytes_) + " bajtow";
    }
    return FrameReadStatus::error;
}

FrameReadStatus VideoReader::next(Frame& frame, std::string& error) {
    frame.data.resize(frame_bytes_);
    const FrameReadStatus status = next_into(frame.data.data(), error);
    if (status != FrameReadStatus::frame) frame.data.clear();
    return status;
}