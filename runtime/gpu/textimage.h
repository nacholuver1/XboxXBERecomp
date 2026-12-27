#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

// A title may supply a sharper picture for a surface it painted on the CPU (a line of text): the renderer asks when
// the surface's bytes change and draws the picture in the surface's place.
namespace gpu {

// data: guest address; bytes: the surface as it is now; true: out holds width x height BGRA, rows packed
using TextImageFn = bool (*)(uint32_t data, const uint8_t* bytes, uint32_t width, uint32_t height, uint32_t pitch,
                             std::vector<uint8_t>& out, uint32_t& out_width, uint32_t& out_height);
inline std::atomic<TextImageFn> text_image{nullptr};  // set by the title's thread, read by the renderer's

}  // namespace gpu
