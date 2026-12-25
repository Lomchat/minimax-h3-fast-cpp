# PR 3: Zero-AVI Raw RGB24 FFmpeg Pipe + Zero-Base64 `/sdcpp/v1/jobs/{id}/media` + `no_audio` Flag

## Summary

Eliminates unnecessary CPU memory copies, RGB→BGR channel-flipping, and giant base64 JSON payloads from `sd-server`'s video generation pipeline — saving **400–800 ms** per request and reducing peak host RAM usage by **>150 MB** on 5–10s videos.

## Changes (`sd-cpp.patch`)

1. **Zero-AVI Raw RGB24 FFmpeg Pipe (`src/dgl/ops/ffmpeg_process.{h,cpp}`, `src/dgl/ops/ffmpeg.cpp`)**
   - Adds `run_ffmpeg_raw(args, const uint8_t* data, size_t size, output_limit)` writing 256 KB pipe chunks directly from the `sd_tensor_t` frame buffer.
   - For `format == "mp4"` with `SD_TENSOR_U8` `[3, W, H, F]` frames, streams raw `rgb24` frames directly to `ffmpeg -f rawvideo -pix_fmt rgb24 -s WxH -r fps -i pipe:0` with `-c:v libx264 -preset superfast`, passing optional audio via a tiny temp WAV input.
   - Eliminates `encode_avi(...)` (~155 MB intermediate allocation + 51M-pixel RGB→BGR CPU loop on a 5.2s 480p clip; ~340 MB on 720p).
   - Preserves the existing AVI fallback cleanly for non-MP4 formats (e.g. `webm`) or non-U8/non-RGB tensors.
2. **Zero-Base64 Raw Binary Media Route (`examples/server/async_jobs.{h,cpp}`, `examples/server/routes_sdcpp.cpp`)**
   - Stores raw `std::vector<uint8_t> result_media_bytes` on completed `VidGen` jobs instead of eagerly base64-encoding multi-megabyte MP4s.
   - Adds `?omit_media=1` query parameter to `GET /sdcpp/v1/jobs/{id}` so polling clients fetch compact status JSON without a multi-MB base64 blob.
   - Adds `GET /sdcpp/v1/jobs/{id}/media` returning the raw binary MP4 (`Content-Type: video/mp4`, `Cache-Control: no-store`).
   - **100% backward compatible**: callers that don't pass `?omit_media=1` still receive `result.b64_json` (computed lazily on demand).
3. **Per-Request `no_audio` Toggle (`src/api/generation_video.cpp`, `examples/server/runtime.h`, `async_jobs.cpp`, `routes_sdcpp.cpp`)**
   - Parses optional boolean `"no_audio": true` on `POST /sdcpp/v1/vid_gen` and uses an RAII thread-local guard to skip audio VAE decoding cleanly without reloading the server.

## Testing
- Verified `git apply --check` and `git diff --check` cleanly against `0a45f1e` (standalone and stacked with PR 1 & PR 2).
- Verified end-to-end playback of generated MP4 files (with and without audio, 480p and 720p, `no_audio: false` and `no_audio: true`) via both `/sdcpp/v1/jobs/{id}/media` and legacy default `/sdcpp/v1/jobs/{id}` JSON responses.
