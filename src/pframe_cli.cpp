#include "pframe_cli.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "jpeg_writer.hpp"
#include "layout.hpp"
#include "me/me.hpp"
#include "parallel.hpp"
#include "stages_cpu.hpp"
#include "tables.hpp"
#include "video_io.hpp"

namespace {

struct EncodedFrame {
    std::vector<uint8_t> jpeg;
    std::vector<uint8_t> reconstructed;
};

class PackageCleanup {
public:
    explicit PackageCleanup(std::filesystem::path path) : path_(std::move(path)) {}

    ~PackageCleanup() {
        if (!committed_) {
            std::error_code error;
            std::filesystem::remove_all(path_, error);
            if (error) {
                std::cerr << "nie mozna usunac niepelnego pakietu " << path_ << ": "
                          << error.message() << "\n";
            }
        }
    }

    void commit() { committed_ = true; }

private:
    std::filesystem::path path_;
    bool committed_ = false;
};

uint8_t clamp_sample(int value) {
    return static_cast<uint8_t>(std::min(255, std::max(0, value)));
}

uint8_t encode_residual(int current, int prediction) {
    const int difference = current - prediction;
    const int half = difference >= 0 ? (difference + 1) / 2 : (difference - 1) / 2;
    return clamp_sample(half + 128);
}

int decode_residual(uint8_t encoded) {
    return (static_cast<int>(encoded) - 128) * 2;
}

void reconstruct_block(
    const int16_t* coefficients,
    const uint8_t* quantization,
    const float* dct,
    uint8_t* output,
    int stride,
    int x0,
    int y0) {
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            float value = 0.0f;
            for (int u = 0; u < 8; ++u) {
                for (int v = 0; v < 8; ++v) {
                    const int index = u * 8 + v;
                    const float coefficient =
                        static_cast<float>(coefficients[index]) * quantization[index];
                    value += dct[u * 8 + y] * coefficient * dct[v * 8 + x];
                }
            }
            output[static_cast<size_t>(y0 + y) * stride + x0 + x] =
                clamp_sample(static_cast<int>(std::lround(value + 128.0f)));
        }
    }
}

std::vector<uint8_t> reconstruct_quantized(
    const std::vector<int16_t>& coefficients,
    const Layout& layout,
    const QuantTables& tables) {
    std::vector<uint8_t> y(static_cast<size_t>(layout.pw) * layout.ph);
    std::vector<uint8_t> cb(static_cast<size_t>(layout.cw) * layout.ch);
    std::vector<uint8_t> cr(cb.size());
    const float* dct = dct_matrix();

    for (int mcu = 0; mcu < layout.mcus; ++mcu) {
        const int mcu_x = mcu % layout.mcu_cols;
        const int mcu_y = mcu / layout.mcu_cols;
        for (int block = 0; block < 6; ++block) {
            const int16_t* block_coefficients =
                coefficients.data() + (static_cast<size_t>(mcu) * 6 + block) * 64;
            if (block < 4) {
                reconstruct_block(
                    block_coefficients,
                    tables.luma,
                    dct,
                    y.data(),
                    layout.pw,
                    mcu_x * 16 + (block & 1) * 8,
                    mcu_y * 16 + (block >> 1) * 8);
            } else {
                std::vector<uint8_t>& plane = block == 4 ? cb : cr;
                reconstruct_block(
                    block_coefficients,
                    tables.chroma,
                    dct,
                    plane.data(),
                    layout.cw,
                    mcu_x * 8,
                    mcu_y * 8);
            }
        }
    }

    const int chroma_width = (layout.width + 1) / 2;
    const int chroma_height = (layout.height + 1) / 2;
    const size_t luma_size = static_cast<size_t>(layout.width) * layout.height;
    const size_t chroma_size = static_cast<size_t>(chroma_width) * chroma_height;
    std::vector<uint8_t> frame(luma_size + 2 * chroma_size);
    for (int row = 0; row < layout.height; ++row) {
        std::copy_n(
            y.data() + static_cast<size_t>(row) * layout.pw,
            layout.width,
            frame.data() + static_cast<size_t>(row) * layout.width);
    }
    for (int row = 0; row < chroma_height; ++row) {
        std::copy_n(
            cb.data() + static_cast<size_t>(row) * layout.cw,
            chroma_width,
            frame.data() + luma_size + static_cast<size_t>(row) * chroma_width);
        std::copy_n(
            cr.data() + static_cast<size_t>(row) * layout.cw,
            chroma_width,
            frame.data() + luma_size + chroma_size + static_cast<size_t>(row) * chroma_width);
    }
    return frame;
}

EncodedFrame encode_jpeg_frame(
    const std::vector<uint8_t>& input,
    const Layout& layout,
    const QuantTables& tables) {
    std::vector<uint8_t> y;
    std::vector<uint8_t> cb;
    std::vector<uint8_t> cr;
    std::vector<float> blocks;
    std::vector<int16_t> quantized;
    std::vector<int16_t> entropy_coefficients;
    std::vector<RleSymbol> symbols;
    std::vector<uint8_t> counts;
    cpu::pad_yuv420(input.data(), layout, y, cb, cr);
    cpu::split_blocks(y, cb, cr, layout, blocks);
    cpu::dct_blocks(blocks, layout.blocks);
    cpu::quantize(blocks, layout, tables, quantized);

    EncodedFrame result;
    result.reconstructed = reconstruct_quantized(quantized, layout, tables);

    entropy_coefficients = quantized;
    cpu::zigzag(entropy_coefficients, layout.blocks);
    cpu::dpcm_dc(entropy_coefficients, layout, layout.mcu_cols);
    cpu::rle(entropy_coefficients, layout.blocks, symbols, counts);
    write_headers(result.jpeg, layout, tables, layout.mcu_cols);
    encode_scan(result.jpeg, symbols, counts, layout, layout.mcu_cols);
    write_eoi(result.jpeg);
    return result;
}

std::vector<uint8_t> make_residual_frame(
    const std::vector<uint8_t>& current,
    const std::vector<uint8_t>& reference,
    const std::vector<uint8_t>& prediction_y,
    int width,
    int height) {
    const int chroma_width = (width + 1) / 2;
    const int chroma_height = (height + 1) / 2;
    const size_t luma_size = static_cast<size_t>(width) * height;
    const size_t chroma_size = static_cast<size_t>(chroma_width) * chroma_height;
    std::vector<uint8_t> residual(current.size());

    for (size_t i = 0; i < luma_size; ++i) {
        residual[i] = encode_residual(current[i], prediction_y[i]);
    }
    for (size_t i = 0; i < 2 * chroma_size; ++i) {
        residual[luma_size + i] =
            encode_residual(current[luma_size + i], reference[luma_size + i]);
    }
    return residual;
}

std::vector<uint8_t> reconstruct_p_frame(
    const std::vector<uint8_t>& reference,
    const std::vector<uint8_t>& prediction_y,
    const std::vector<uint8_t>& encoded_residual,
    int width,
    int height) {
    const int chroma_width = (width + 1) / 2;
    const int chroma_height = (height + 1) / 2;
    const size_t luma_size = static_cast<size_t>(width) * height;
    const size_t chroma_size = static_cast<size_t>(chroma_width) * chroma_height;
    std::vector<uint8_t> reconstructed(reference.size());

    for (size_t i = 0; i < luma_size; ++i) {
        reconstructed[i] = clamp_sample(prediction_y[i] + decode_residual(encoded_residual[i]));
    }
    for (size_t i = 0; i < 2 * chroma_size; ++i) {
        reconstructed[luma_size + i] =
            clamp_sample(reference[luma_size + i] + decode_residual(encoded_residual[luma_size + i]));
    }
    return reconstructed;
}

std::vector<uint8_t> crop_prediction(const me::Plane& padded, int width, int height) {
    std::vector<uint8_t> prediction(static_cast<size_t>(width) * height);
    for (int row = 0; row < height; ++row) {
        std::copy_n(
            padded.data.data() + static_cast<size_t>(row) * padded.width,
            width,
            prediction.data() + static_cast<size_t>(row) * width);
    }
    return prediction;
}

double luma_psnr(
    const std::vector<uint8_t>& current,
    const std::vector<uint8_t>& reconstructed,
    int width,
    int height) {
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t sse = me::sse_region(
        current.data(),
        width,
        reconstructed.data(),
        width,
        width,
        height);
    return me::psnr_from_sse(sse, pixels);
}

std::string frame_filename(int index, char type) {
    std::ostringstream name;
    name << "frame-" << std::setw(6) << std::setfill('0') << index
         << (type == 'I' ? "-i.jpg" : "-p-residual.jpg");
    return name.str();
}

void write_jpeg(const std::filesystem::path& path, const std::vector<uint8_t>& jpeg) {
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
    if (!output) {
        throw std::runtime_error("blad zapisu pliku JPEG: " + path.string());
    }
}

void write_y4m_frame(std::ostream& output, const std::vector<uint8_t>& frame) {
    output << "FRAME\n";
    output.write(reinterpret_cast<const char*>(frame.data()), static_cast<std::streamsize>(frame.size()));
    if (!output) {
        throw std::runtime_error("blad zapisu rekonstrukcji Y4M");
    }
}

}

namespace pframe {

Result encode_gop(const Config& config) {
    set_threads(1);
    if (config.quality < 1 || config.quality > 100) {
        throw std::invalid_argument("quality must be in the range 1..100");
    }
    if (config.radius < 1 || config.radius > 128) {
        throw std::invalid_argument("radius must be in the range 1..128");
    }
    std::string input_extension = config.input_path.extension().string();
    std::transform(
        input_extension.begin(),
        input_extension.end(),
        input_extension.begin(),
        [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (input_extension != ".y4m") {
        throw std::invalid_argument("P-frame input must be a Y4M file");
    }
    if (config.output_dir.empty()) {
        throw std::invalid_argument("output directory must not be empty");
    }

    std::string error;
    VideoReader reader;
    if (!reader.open(config.input_path.string(), 0, 0, 0, error)) {
        throw std::runtime_error(error);
    }
    const VideoInfo info = reader.info();
    if (info.format != PixelFormat::YUV420) {
        throw std::invalid_argument("P-frame prototype supports Y4M 4:2:0 only");
    }
    if (info.width > 65535 || info.height > 65535) {
        throw std::invalid_argument("P-frame dimensions must be <= 65535");
    }
    if (info.fps_num <= 0 || info.fps_den <= 0) {
        throw std::invalid_argument("P-frame input must have a positive frame rate");
    }

    const std::filesystem::path output_dir = config.output_dir;
    if (!output_dir.parent_path().empty()) {
        std::filesystem::create_directories(output_dir.parent_path());
    }
    if (std::filesystem::exists(output_dir)) {
        throw std::runtime_error("output directory already exists: " + output_dir.string());
    }
    if (!std::filesystem::create_directory(output_dir)) {
        throw std::runtime_error("could not create output directory: " + output_dir.string());
    }
    PackageCleanup cleanup(output_dir);

    const Layout layout = make_layout(info.width, info.height);
    const QuantTables tables = make_quant_tables(config.quality);
    const size_t luma_size = static_cast<size_t>(info.width) * info.height;

    std::ofstream reconstruction(output_dir / "reconstruction.y4m", std::ios::binary);
    if (!reconstruction) {
        throw std::runtime_error("could not create reconstructed Y4M");
    }
    reconstruction << "YUV4MPEG2 W" << info.width << " H" << info.height
                   << " F" << info.fps_num << ":" << info.fps_den
                   << " Ip A1:1 C420jpeg\n";

    std::ofstream quality(output_dir / "quality.csv");
    if (!quality) {
        throw std::runtime_error("could not create quality.csv");
    }
    quality << "frame,type,prediction_psnr_y,reconstructed_psnr_y\n";

    std::vector<me::MotionVector> all_motion_vectors;
    std::vector<uint8_t> reference;
    Frame frame;
    int frame_count = 0;
    int p_frame_count = 0;

    while (true) {
        const FrameReadStatus status = reader.next(frame, error);
        if (status == FrameReadStatus::error) {
            throw std::runtime_error(error);
        }
        if (status == FrameReadStatus::end) {
            break;
        }
        const char frame_type = frame_count == 0 ? 'I' : 'P';
        const std::string jpeg_file = frame_filename(frame_count, frame_type);
        double prediction_psnr = 0.0;
        double reconstructed_psnr = 0.0;
        if (frame_count == 0) {
            EncodedFrame encoded = encode_jpeg_frame(frame.data, layout, tables);
            write_jpeg(output_dir / jpeg_file, encoded.jpeg);
            reference = std::move(encoded.reconstructed);
            reconstructed_psnr = luma_psnr(
                frame.data,
                reference,
                info.width,
                info.height);
        } else {
            me::Plane reference_luma;
            me::Plane current_luma;
            me::Plane predicted_luma;
            me::pad_luma(reference.data(), info.width, info.height, reference_luma);
            me::pad_luma(frame.data.data(), info.width, info.height, current_luma);
            std::vector<me::MotionVector> motion_vectors;
            me::full_search(
                reference_luma,
                current_luma,
                config.radius,
                motion_vectors,
                1,
                me::Simd::Scalar);
            me::compensate(reference_luma, motion_vectors, predicted_luma);
            std::vector<uint8_t> prediction =
                crop_prediction(predicted_luma, info.width, info.height);

            prediction_psnr = luma_psnr(frame.data, prediction, info.width, info.height);
            std::vector<uint8_t> residual_frame = make_residual_frame(
                frame.data,
                reference,
                prediction,
                info.width,
                info.height);
            EncodedFrame encoded = encode_jpeg_frame(residual_frame, layout, tables);
            write_jpeg(output_dir / jpeg_file, encoded.jpeg);
            reference = reconstruct_p_frame(
                reference,
                prediction,
                encoded.reconstructed,
                info.width,
                info.height);
            reconstructed_psnr = luma_psnr(frame.data, reference, info.width, info.height);
            all_motion_vectors.insert(
                all_motion_vectors.end(),
                motion_vectors.begin(),
                motion_vectors.end());
            ++p_frame_count;
        }

        quality << frame_count << ',' << frame_type << ',';
        if (frame_type == 'P') {
            quality << prediction_psnr;
        }
        quality << ',' << reconstructed_psnr << '\n';
        write_y4m_frame(reconstruction, reference);
        ++frame_count;
    }

    if (frame_count == 0) {
        throw std::runtime_error("input Y4M contains no frames");
    }
    reconstruction.close();
    if (!reconstruction) {
        throw std::runtime_error("could not finish reconstructed Y4M");
    }
    quality.close();
    if (!quality) {
        throw std::runtime_error("could not finish quality.csv");
    }

    {
        std::ofstream motion_output(output_dir / "motion_vectors.mv.bin", std::ios::binary);
        if (!motion_output) {
            throw std::runtime_error("could not create motion-vector file");
        }
        const me::MvHeader header =
            me::make_header(info.width, info.height, config.radius, p_frame_count);
        motion_output.write(
            reinterpret_cast<const char*>(&header),
            sizeof(header));
        if (!all_motion_vectors.empty()) {
            motion_output.write(
                reinterpret_cast<const char*>(all_motion_vectors.data()),
                static_cast<std::streamsize>(
                    all_motion_vectors.size() * sizeof(me::MotionVector)));
        }
        if (!motion_output) {
            throw std::runtime_error("could not write motion-vector file");
        }
    }

    cleanup.commit();
    return Result{frame_count, p_frame_count, output_dir};
}

}

int run_pframe(int argc, char** argv) {
    pframe::Config config;
    std::vector<std::string> positional;
    for (int i = 2; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--quality" || argument == "--radius") {
            if (i + 1 >= argc) {
                std::cerr << "brak wartosci dla " << argument << "\n";
                return 2;
            }
            char* end = nullptr;
            const long value = std::strtol(argv[++i], &end, 10);
            if (*end != '\0') {
                std::cerr << "nieprawidlowa wartosc dla " << argument << "\n";
                return 2;
            }
            if (argument == "--quality") {
                if (value < 1 || value > 100) {
                    std::cerr << "--quality musi byc w zakresie 1..100\n";
                    return 2;
                }
                config.quality = static_cast<int>(value);
            } else {
                if (value < 1 || value > 128) {
                    std::cerr << "--radius musi byc w zakresie 1..128\n";
                    return 2;
                }
                config.radius = static_cast<int>(value);
            }
        } else if (argument.rfind("--", 0) == 0) {
            std::cerr << "nieznana opcja: " << argument << "\n";
            return 2;
        } else {
            positional.push_back(argument);
        }
    }
    if (positional.size() != 2) {
        std::cerr << "uzycie: mycodec pframe [--quality N] [--radius N] wejscie.y4m katalog_wynikowy\n";
        return 2;
    }
    config.input_path = positional[0];
    config.output_dir = positional[1];
    try {
        const pframe::Result result = pframe::encode_gop(config);
        std::cout << "Zakodowano GOP: " << result.frames << " klatek, "
                  << result.p_frames << " klatek P.\n"
                  << "Wyniki: " << result.output_dir.string() << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "blad P-frame: " << error.what() << "\n";
        return 1;
    }
}
