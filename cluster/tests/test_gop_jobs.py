from __future__ import annotations

import struct
from pathlib import Path

import pytest

from mycodec_cluster.gop_jobs import (
    MV_HEADER,
    estimate_me_work_units,
    estimate_pframe_work_units,
    merge_motion_vectors,
    split_y4m_sequence,
    split_y4m_pair,
)


def _write_y4m(path: Path, frames: list[bytes], width: int = 2, height: int = 2) -> None:
    frame_bytes = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
    with path.open("wb") as output:
        output.write(f"YUV4MPEG2 W{width} H{height} F30:1 C420jpeg\n".encode("ascii"))
        for index, frame in enumerate(frames):
            assert len(frame) == frame_bytes
            output.write(f"FRAME X={index}\n".encode("ascii"))
            output.write(frame)


def _read_frames(path: Path) -> list[tuple[bytes, bytes]]:
    with path.open("rb") as source:
        header = source.readline()
        fields = {token[0]: token[1:] for token in header.decode().split()[1:]}
        width, height = int(fields["W"]), int(fields["H"])
        frame_bytes = width * height + 2 * ((width + 1) // 2) * ((height + 1) // 2)
        frames = []
        while marker := source.readline():
            frames.append((marker, source.read(frame_bytes)))
    return frames


def _write_mv(path: Path, frame_count: int, marker: int, radius: int = 4) -> bytes:
    header = MV_HEADER.pack(b"MEMV", 1, 16, 32, 16, 2, 1, radius, frame_count)
    payload = bytes([marker]) * (frame_count * 2 * 8)
    path.write_bytes(header + payload)
    return payload


def test_split_y4m_pair_preserves_aligned_frames_and_final_short_gop(tmp_path: Path) -> None:
    reference = tmp_path / "reference.y4m"
    current = tmp_path / "current.y4m"
    shared = tmp_path / "shared"
    reference_frames = [bytes([index]) * 6 for index in range(5)]
    current_frames = [bytes([index + 10]) * 6 for index in range(5)]
    _write_y4m(reference, reference_frames)
    _write_y4m(current, current_frames)

    run_dir, gops = split_y4m_pair(reference, current, shared, gop_frames=2)

    assert len(gops) == 3
    assert [(gop.start_frame, gop.frame_count) for gop in gops] == [(0, 2), (2, 2), (4, 1)]
    assert all(gop.reference_path.parent == run_dir for gop in gops)
    for gop in gops:
        start, end = gop.start_frame, gop.start_frame + gop.frame_count
        reference_chunk = _read_frames(gop.reference_path)
        current_chunk = _read_frames(gop.current_path)
        assert [frame for _, frame in reference_chunk] == reference_frames[start:end]
        assert [frame for _, frame in current_chunk] == current_frames[start:end]


def test_split_y4m_pair_rejects_mismatched_frame_counts(tmp_path: Path) -> None:
    reference = tmp_path / "reference.y4m"
    current = tmp_path / "current.y4m"
    _write_y4m(reference, [bytes(6), bytes([1]) * 6])
    _write_y4m(current, [bytes(6)])

    with pytest.raises(ValueError, match="different frame counts"):
        split_y4m_pair(reference, current, tmp_path / "shared", gop_frames=1)


def test_split_y4m_pair_rejects_truncated_frames(tmp_path: Path) -> None:
    reference = tmp_path / "reference.y4m"
    current = tmp_path / "current.y4m"
    _write_y4m(reference, [bytes(6)])
    current.write_bytes(b"YUV4MPEG2 W2 H2 F30:1 C420jpeg\nFRAME\n123")

    with pytest.raises(ValueError, match="truncated Y4M frame"):
        split_y4m_pair(reference, current, tmp_path / "shared", gop_frames=1)


def test_split_y4m_pair_rejects_different_dimensions(tmp_path: Path) -> None:
    reference = tmp_path / "reference.y4m"
    current = tmp_path / "current.y4m"
    _write_y4m(reference, [bytes(6)])
    _write_y4m(current, [bytes(12)], width=4, height=2)

    with pytest.raises(ValueError, match="matching video formats"):
        split_y4m_pair(reference, current, tmp_path / "shared", gop_frames=1)


def test_split_y4m_sequence_creates_nonduplicated_pframe_gops(tmp_path: Path) -> None:
    source = tmp_path / "source.y4m"
    frames = [bytes([index]) * 6 for index in range(5)]
    _write_y4m(source, frames)

    run_dir, gops = split_y4m_sequence(source, tmp_path / "shared", gop_frames=2)

    assert len(gops) == 3
    assert [(gop.start_frame, gop.frame_count) for gop in gops] == [(0, 2), (2, 2), (4, 1)]
    assert all(gop.input_path.parent == run_dir for gop in gops)
    for gop in gops:
        start, end = gop.start_frame, gop.start_frame + gop.frame_count
        assert [frame for _, frame in _read_frames(gop.input_path)] == frames[start:end]


def test_estimated_me_work_counts_candidates_for_each_frame() -> None:
    assert estimate_me_work_units(32, 16, frames=1, radius=1) == 4 * 256
    assert estimate_me_work_units(32, 16, frames=3, radius=2) == 6 * 256 * 3


def test_estimated_pframe_work_includes_me_for_every_p_frame_only() -> None:
    assert estimate_pframe_work_units(32, 16, frames=1, radius=1) == 32 * 16
    assert estimate_pframe_work_units(32, 16, frames=2, radius=1) == 2 * 32 * 16 + 4 * 256


def test_merge_motion_vectors_updates_header_and_concatenates_gop_data(tmp_path: Path) -> None:
    first = tmp_path / "first.mv.bin"
    second = tmp_path / "second.mv.bin"
    first_payload = _write_mv(first, frame_count=2, marker=1)
    second_payload = _write_mv(second, frame_count=1, marker=2)
    output = tmp_path / "merged.mv.bin"

    frame_count = merge_motion_vectors([first, second], output)

    data = output.read_bytes()
    header = MV_HEADER.unpack(data[: MV_HEADER.size])
    assert frame_count == 3
    assert header == (b"MEMV", 1, 16, 32, 16, 2, 1, 4, 3)
    assert data[MV_HEADER.size :] == first_payload + second_payload


def test_merge_motion_vectors_rejects_incompatible_gop_outputs(tmp_path: Path) -> None:
    first = tmp_path / "first.mv.bin"
    second = tmp_path / "second.mv.bin"
    _write_mv(first, frame_count=1, marker=1)
    _write_mv(second, frame_count=1, marker=2, radius=8)

    with pytest.raises(ValueError, match="headers do not match"):
        merge_motion_vectors([first, second], tmp_path / "merged.mv.bin")


def test_merge_motion_vectors_rejects_truncated_output(tmp_path: Path) -> None:
    output = tmp_path / "broken.mv.bin"
    output.write_bytes(struct.pack("<4sHH6I", b"MEMV", 1, 16, 32, 16, 2, 1, 4, 1))

    with pytest.raises(ValueError, match="invalid size"):
        merge_motion_vectors([output], tmp_path / "merged.mv.bin")
