// vgen: generate with the production Generator (prefill chunks, MTP / prompt-lookup drafting, sampling).
//   vgen <weights_dir> <ids_file> [--gen N] [--no-draft] [--no-mtp] [--temp T --top-k K --top-p P --seed S]
// Prints throughput, acceptance stats and the generated ids (for exactness checks against --no-draft).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "models/qwen4exp.h"
#include "runtime/generator.h"

using namespace ve;

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s weights_dir ids_file [options]\n", argv[0]); return 1; }
  GenParams p;
  p.max_new = 128; p.ignore_eos = true;
  for (int i = 3; i < argc; i++) {
    if (!std::strcmp(argv[i], "--gen")) p.max_new = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--no-draft")) p.draft = false;
    else if (!std::strcmp(argv[i], "--no-mtp")) p.use_mtp = false;
    else if (!std::strcmp(argv[i], "--temp")) p.temperature = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--top-k")) p.top_k = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--top-p")) p.top_p = std::atof(argv[++i]);
    else if (!std::strcmp(argv[i], "--seed")) p.seed = std::strtoull(argv[++i], nullptr, 10);
  }
  std::vector<int> ids;
  { std::ifstream f(argv[2]); int t; while (f >> t) ids.push_back(t); }
  Qwen4Exp m(argv[1], 110.0);
  m.wait_host_prefetch();
  Generator g(m);
  g.calibrate();
  std::printf("calibrated step ms:");
  for (int R = 1; R <= 8; R++) std::printf(" %.2f", g.planner().step_ms[R]);
  std::printf("; MTP step %.2f ms\n", g.planner().mtp_step_ms);
  std::vector<int> out;
  // warm-up run (graph capture) so the measured run reflects steady state
  g.generate(ids, p, [&](const std::vector<int>&) { return true; });
  GenStats st = g.generate(ids, p, [&](const std::vector<int>& t) { out.insert(out.end(), t.begin(), t.end()); return true; });
  std::printf("prefill %d tok %.3f s (%.0f tok/s); decode %d tok %.3f s (%.1f tok/s); %d steps, %.2f tok/step, drafted %d accepted %d (%.0f%%)\n",
              st.prompt_tokens, st.prefill_s, st.prompt_tokens / st.prefill_s, st.new_tokens, st.decode_s,
              st.new_tokens / st.decode_s, st.steps, (double)st.new_tokens / st.steps, st.drafted, st.accepted,
              st.drafted ? 100.0 * st.accepted / st.drafted : 0.0);
  std::printf("time split: main %.1f ms (%.2f ms/step), MTP catch-up %.1f ms (%.2f ms/step), MTP chain %.1f ms (%.2f ms/step x %d)\n",
              st.main_ms, st.main_ms / st.steps, st.catchup_ms, st.catchup_ms / st.steps, st.chain_ms,
              st.chain_steps ? st.chain_ms / st.chain_steps : 0.0, st.chain_steps);
  {
    const DraftPlanner& pl = g.planner();
    std::printf("planner after run: step ms");
    for (int R = 1; R <= 8; R++) std::printf(" %.1f", pl.step_ms[R]);
    std::printf(" | p_mtp");
    for (int i = 0; i < 6; i++) std::printf(" %.2f", pl.p_mtp[i]);
    std::printf(" | p_lookup");
    for (int i = 1; i <= 4; i++) std::printf(" %.2f", pl.p_accept[i]);
    std::printf("\n");
  }
  std::printf("host_prep: %.3f ms/call (of which waiting for GPU %.3f) over %d calls\n",
              m.host_prep_ms_total / std::max(1, m.host_prep_calls), m.host_sync_ms_total / std::max(1, m.host_prep_calls),
              m.host_prep_calls);
  std::printf("ids:");
  for (int t : out) std::printf(" %d", t);
  std::printf("\n");
  return 0;
}
