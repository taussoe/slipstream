// Vision tower (tests): patches from a raw float32 file ([t * gh * gw][patch dim], ref/*_vision.py order)
// -> embeddings as raw bf16 ([VisionTower::out_rows][out dim]: t * gh * gw / 4 rows; DeepSeek an image's span).
//   vision_run <vision dir> <patches.f32> <t> <gh> <gw> <out.bf16> [reps]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "core/check.h"
#include "models/vision_tower.h"

using namespace ve;

int main(int argc, char** argv) {
  VE_CHECK(argc >= 7, "usage: vision_run <vision dir> <patches.f32> <t> <gh> <gw> <out.bf16> [reps]");
  const int t = std::atoi(argv[3]), gh = std::atoi(argv[4]), gw = std::atoi(argv[5]), reps = argc > 7 ? std::atoi(argv[7]) : 1;
  const int N = t * gh * gw;
  Arena arena((size_t)8e9);
  Loader loader;
  VisionTower v(argv[1], arena, loader, std::getenv("VE_VISION_MAX_TOKENS") ? std::atoi(std::getenv("VE_VISION_MAX_TOKENS")) : 8000);
  std::vector<float> p((size_t)N * v.patch_dim());
  FILE* f = std::fopen(argv[2], "rb");
  VE_CHECK(f && std::fread(p.data(), 4, p.size(), f) == p.size(), "read %s", argv[2]);
  std::fclose(f);
  const int rows = t * v.out_rows(gh, gw);
  std::vector<uint16_t> out((size_t)rows * v.out_dim());
  for (int r = 0; r < reps; r++) {
    const auto t0 = std::chrono::steady_clock::now();
    VE_CHECK(v.encode(p.data(), t, gh, gw, out.data()), "encode failed");
    std::printf("%d rows in %.1f ms\n", rows, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  f = std::fopen(argv[6], "wb");
  std::fwrite(out.data(), 2, out.size(), f);
  std::fclose(f);
  return 0;
}
