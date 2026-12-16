"""Encoded container/header information only. No waveform decoding libraries.

MP3 duration is obtained from MPEG Layer III frames/Xing, not file-size/bitrate
estimation. Unknown encodings fail instead of silently assuming metadata is true.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct


def wav_info(path):
    """Parse RIFF chunks, check PCM data extent, never read the data payload."""
    size = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        initial = stream.read(12)
        if len(initial) != 12 or initial[:4] != b"RIFF" or initial[8:] != b"WAVE":
            raise ValueError("expected RIFF/WAVE")
        if int.from_bytes(initial[4:8], "little") + 8 > size:
            raise ValueError("truncated RIFF extent")
        fmt, data = None, None
        h = hashlib.sha256(initial)
        while stream.tell() + 8 <= size:
            chunk = stream.read(8)
            kind, count = chunk[:4], int.from_bytes(chunk[4:], "little")
            start = stream.tell()
            if start + count > size:
                raise ValueError("WAV chunk extends beyond file")
            h.update(chunk)
            if kind == b"fmt ":
                content = stream.read(min(count, 64))
                h.update(content)
                if len(content) < 16:
                    raise ValueError("short WAV fmt chunk")
                code, channels, rate, byte_rate, alignment, bits = struct.unpack("<HHIIHH", content[:16])
                if code != 1 or channels <= 0 or rate <= 0 or bits not in (8, 16, 24, 32):
                    raise ValueError("only integer PCM WAV is admitted")
                if alignment != channels * (bits // 8) or byte_rate != rate * alignment:
                    raise ValueError("invalid PCM frame alignment/rate")
                fmt = channels, rate, bits, alignment
            elif kind == b"data":
                if data is not None:
                    raise ValueError("multiple WAV data chunks")
                data = (start, count)
            stream.seek(start + count + (count & 1))
            if fmt and data:
                break
        if fmt is None or data is None or data[1] <= 0 or data[1] % fmt[3]:
            raise ValueError("missing/empty/unaligned WAV data")
        channels, rate, bits, alignment = fmt
        frames = data[1] // alignment
        return {"format": "pcm_wav", "sample_rate": rate, "channels": channels,
                "bits_per_sample": bits, "total_frames": frames, "duration_seconds": frames / rate,
                "data_offset": data[0], "data_bytes": data[1], "block_align": alignment,
                "header_sha256": h.hexdigest(), "duration_method": "riff_pcm_frame_count"}


def mpeg_header(data):
    if len(data) != 4:
        raise ValueError("short MPEG frame header")
    word = int.from_bytes(data, "big")
    version, layer = (word >> 19) & 3, (word >> 17) & 3
    bitrate, rate_index = (word >> 12) & 15, (word >> 10) & 3
    if word >> 21 != 2047 or version == 1 or layer != 1 or bitrate in (0, 15) or rate_index == 3:
        raise ValueError("unsupported MPEG Layer III header")
    rates = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
    rates_kbps = ((0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
                  if version == 3 else (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160))
    rate = rates[version][rate_index]
    length = ((144 if version == 3 else 72) * rates_kbps[bitrate] * 1000 // rate) + ((word >> 9) & 1)
    return {"sample_rate": rate, "channels": 1 if ((word >> 6) & 3) == 3 else 2,
            "samples_per_frame": 1152 if version == 3 else 576, "frame_bytes": length,
            "version_bits": version}


def mp3_info(path):
    size = Path(path).stat().st_size
    with Path(path).open("rb") as stream:
        start = 0
        while True:
            stream.seek(start)
            header = stream.read(10)
            if header[:3] != b"ID3":
                break
            if len(header) != 10 or any(x & 128 for x in header[6:10]):
                raise ValueError("invalid ID3 size")
            count = sum(x << (7 * (3 - i)) for i, x in enumerate(header[6:10]))
            start += 10 + count + (10 if header[5] & 16 else 0)
            if start >= size:
                raise ValueError("ID3 occupies entire file")
        stream.seek(start)
        initial = stream.read(min(65536, size - start))
        first = None
        for offset in range(max(0, len(initial) - 3)):
            try:
                info = mpeg_header(initial[offset:offset+4])
                next_start = start + offset + info["frame_bytes"]
                if next_start + 4 > size:
                    continue
                stream.seek(next_start)
                second = mpeg_header(stream.read(4))
                if any(info[k] != second[k] for k in ("sample_rate", "version_bits", "channels")):
                    continue
                first = start + offset
                break
            except ValueError:
                continue
        if first is None:
            raise ValueError("no two consistent MPEG frames found")
        stream.seek(first)
        frame = stream.read(info["frame_bytes"])
        # Xing/Info is located after the side information; some CRC encoders
        # include the two protection bytes, others retain the unprotected offset.
        side = (17 if info["channels"] == 1 else 32) if info["version_bits"] == 3 else (9 if info["channels"] == 1 else 17)
        xing = next((x for x in (4 + side, 6 + side) if frame[x:x+4] in (b"Xing", b"Info")), None)
        frames, trim, method = None, 0, "mpeg_frame_scan"
        if xing is not None and xing + 12 <= len(frame):
            flags = int.from_bytes(frame[xing+4:xing+8], "big")
            pos = xing + 8
            if flags & 1:
                frames = int.from_bytes(frame[pos:pos+4], "big")
                pos += 4
            if flags & 2:
                declared = int.from_bytes(frame[pos:pos+4], "big")
                if declared > size - first or declared < info["frame_bytes"]:
                    raise ValueError("Xing byte extent is invalid/truncated")
                pos += 4
            if flags & 4:
                pos += 100
            if flags & 8:
                pos += 4
            if frames:
                method = "xing_frame_count_including_encoder_padding"
                # Standard 9-byte encoder identification followed by 12 bytes,
                # then 12-bit encoder delay and 12-bit trailing padding.
                if frame[pos:pos+4] in (b"LAME", b"Lavc") and pos + 24 <= len(frame):
                    packed = int.from_bytes(frame[pos+21:pos+24], "big")
                    trim = (packed >> 12) + (packed & 4095)
                    method = "xing_frames_minus_encoder_delay_padding"
        if not frames:
            frames, pos = 0, first
            while pos + 4 <= size:
                stream.seek(pos)
                header = stream.read(4)
                if header[:3] == b"TAG" or header[:3] == b"ID3" or header == b"\0\0\0\0":
                    break
                current = mpeg_header(header)
                if any(current[k] != info[k] for k in ("sample_rate", "version_bits", "channels")):
                    raise ValueError("MPEG format changed within file")
                if pos + current["frame_bytes"] > size:
                    raise ValueError("truncated MPEG frame")
                frames += 1
                pos += current["frame_bytes"]
            if xing is not None:
                frames -= 1  # Xing's own frame does not contain speech samples.
        samples = frames * info["samples_per_frame"] - trim
        if samples <= 0:
            raise ValueError("empty or invalid MPEG duration")
        return {"format": "mp3", "sample_rate": info["sample_rate"], "channels": info["channels"],
                "total_frames": samples, "duration_seconds": samples / info["sample_rate"],
                "duration_method": method, "encoder_trim_samples": trim,
                "header_sha256": hashlib.sha256(frame).hexdigest()}
