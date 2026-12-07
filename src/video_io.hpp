#pragma once
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

enum class PixelFormat { RGB24, YUV420, YUV444 };

struct VideoInfo {
    int width = 0;
    int height = 0;
    int fps_num = 30;
    int fps_den = 1;
    PixelFormat format = PixelFormat::RGB24;
};

struct Frame {
    std::vector<uint8_t> data;
};

enum class FrameReadStatus { frame, end, error };

class VideoReader {
public:
    bool open(const std::string& path, int width, int height, int fps, std::string& error);
    FrameReadStatus next(Frame& frame, std::string& error);
    FrameReadStatus next_into(uint8_t* dst, std::string& error);
    const VideoInfo& info() const { return info_; }
    size_t frame_bytes() const { return frame_bytes_; }

private:
    bool parse_y4m_header(std::string& error);

    std::ifstream file_;
    VideoInfo info_;
    size_t frame_bytes_ = 0;
    bool y4m_ = false;
};