from pathlib import Path

import pytest

from mycodec_cluster.profile_codecs import (
    _build_command,
    _iqr,
    _read_y4m_dimensions,
)


def test_y4m_header_dimensions_and_crlf(tmp_path: Path) -> None:
    source = tmp_path / "input.y4m"
    source.write_bytes(b"YUV4MPEG2 W1920 H1080 F30:1 C420jpeg\r\n")

    assert _read_y4m_dimensions(source) == (1920, 1080)


def test_y4m_header_rejects_chroma_not_supported_by_mycodec(tmp_path: Path) -> None:
    source = tmp_path / "input.y4m"
    source.write_bytes(b"YUV4MPEG2 W64 H48 C444\n")

    with pytest.raises(ValueError, match="4:2:0"):
        _read_y4m_dimensions(source)


def test_mycodec_commands_use_cpu_or_openmp_thread_options(tmp_path: Path) -> None:
    common = {
        "mycodec": tmp_path / "mycodec.exe",
        "ffmpeg": "ffmpeg",
        "input_path": tmp_path / "input.y4m",
        "output_path": tmp_path / "output.mjpeg",
        "stats_path": tmp_path / "timings.json",
        "width": 64,
        "height": 48,
        "quality": 90,
        "x264_crf": 23,
        "nvenc_cq": 23,
        "threads": 8,
    }

    cpu = _build_command("mycodec-cpu", **common)
    omp = _build_command("mycodec-omp", **common)

    assert cpu[cpu.index("--device") + 1] == "cpu"
    assert "--threads" not in cpu
    assert omp[omp.index("--device") + 1] == "omp"
    assert omp[omp.index("--threads") + 1] == "8"


def test_ffmpeg_commands_keep_encoder_quality_options_explicit(tmp_path: Path) -> None:
    common = {
        "mycodec": tmp_path / "mycodec.exe",
        "ffmpeg": "ffmpeg",
        "input_path": tmp_path / "input.y4m",
        "output_path": tmp_path / "output.mp4",
        "stats_path": tmp_path / "timings.json",
        "width": 64,
        "height": 48,
        "quality": 90,
        "x264_crf": 23,
        "nvenc_cq": 21,
        "threads": 8,
    }

    x264 = _build_command("x264", **common)
    nvenc = _build_command("nvenc", **common)

    assert x264[x264.index("-c:v") + 1] == "libx264"
    assert x264[x264.index("-crf") + 1] == "23"
    assert nvenc[nvenc.index("-c:v") + 1] == "h264_nvenc"
    assert nvenc[nvenc.index("-cq") + 1] == "21"


def test_iqr_handles_single_run_and_repeated_runs() -> None:
    assert _iqr([2.0]) == 0.0
    assert _iqr([1.0, 2.0, 3.0, 4.0]) == pytest.approx(1.5)
