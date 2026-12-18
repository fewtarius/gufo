// oracle DIR PROMPTS OUT [bench]: prompts ("name id id ...") -> per-token
// top-20 logprobs and 16 greedy tokens, as the vLLM reference writes them; then
// checks that drafting gives the same text, and with `bench` measures speed.
// oracle DIR PROMPTS OUT profile N DRAFTS TOKENS: no checks; decodes TOKENS
// tokens after an N-token prompt and prints the CLOCK_MONOTONIC and
// CLOCK_BOOTTIME window around it, for a kernel trace (rocprofv3
// --kernel-trace) of decode alone. NEMOCHONK_CONTEXT sets the engine's context
// (default 16384); a profile prompt must fit in it. NEMOCHONK_CHUNK sets the
// prompt chunk (default 2048), to test prompts that end in a chunk of 1 to 4
// tokens.
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <numeric>
#include <sstream>
#include <string>

#include "../engine.hpp"

using namespace gufo::models::nemochonk;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point a) {
  return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}
static int Best(const float* x, int n) {
  return std::max_element(x, x + n) - x;
}

static std::string Row(const float* x, int n, int want) {
  const float top = *std::max_element(x, x + n);
  double z = 0;
  for (int i = 0; i < n; ++i)
    z += std::exp((double)x[i] - top);
  const double lz = std::log(z) + top;
  std::vector<int> id(n);
  std::iota(id.begin(), id.end(), 0);
  std::partial_sort(id.begin(), id.begin() + 20, id.end(),
                    [&](int a, int b) { return x[a] > x[b]; });
  id.resize(20);
  if (want >= 0 && std::find(id.begin(), id.end(), want) == id.end())
    id.push_back(want);
  std::string s = "{";
  char b[64];
  for (int i : id) {
    std::snprintf(b, sizeof b, "%s\"%d\": %.6f", s.size() > 1 ? ", " : "", i,
                  x[i] - lz);
    s += b;
  }
  return s + "}";
}
static void Prompt(Engine& e, Session* s, const std::vector<int>& ids,
                   Engine::Logits* l,
                   const std::function<void(int, const float*)>& each = {}) {
  e.Reset(s);
  for (std::size_t o = 0; o < ids.size(); o += e.chunk()) {
    const std::size_t n = std::min<std::size_t>(e.chunk(), ids.size() - o);
    e.Append(s, std::span(ids).subspan(o, n), l,
             each ? [&, o](int i, const float* x) { each(o + i, x); }
                  : std::function<void(int, const float*)>{});
  }
}
// Greedy text with `drafts` drafts per step; returns steps.
static int Greedy(Engine& e, Session* s, Engine::Logits l, int n, int drafts,
                  std::vector<int>& out) {
  const int V = e.vocab();
  int next = Best(l.data(), V), steps = 0;
  out = {next};
  while ((int)out.size() < n) {
    ++steps;
    if (!drafts) {
      const int t[1] = {next};
      e.Append(s, t, &l);
      next = Best(l.data(), V);
      out.push_back(next);
      continue;
    }
    const auto d = e.Verify(s, next, drafts, &l);
    int k = 0;
    while (true) {
      next = Best(l.data() + (std::size_t)k * V, V);
      out.push_back(next);
      if (k < (int)d.size() && d[k] == next)
        ++k;
      else
        break;
    }
    e.Commit(s, k);
  }
  return steps;
}
int main(int argc, char** argv) try {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const bool bench = argc > 4;
  auto t0 = Clock::now();
  Engine e(argv[1],
           std::getenv("NEMOCHONK_CONTEXT")
               ? std::atoi(std::getenv("NEMOCHONK_CONTEXT"))
               : 16384,
           std::getenv("NEMOCHONK_CHUNK")
               ? std::atoi(std::getenv("NEMOCHONK_CHUNK"))
               : 2048);
  std::printf(
      "loaded in %.1f s: weights %.2f GB, scratch %.2f GB, session %.3f GB\n",
      Ms(t0) / 1e3, e.weight_bytes() / 1e9, e.scratch_bytes() / 1e9,
      e.session_bytes() / 1e9);
  Session* s = e.Create();
  std::ifstream in(argv[2]);
  std::ofstream out(argv[3]);
  std::string line;
  bool first = true;
  const int V = e.vocab();
  std::vector<int> longest;
  if (argc > 7 && std::string(argv[4]) == "profile") {
    while (std::getline(in, line)) {
      std::istringstream is(line);
      std::string name;
      is >> name;
      std::vector<int> ids;
      for (int i; is >> i;)
        ids.push_back(i);
      if (ids.size() > longest.size())
        longest = ids;
    }
    const int n = std::stoi(argv[5]), d = std::stoi(argv[6]),
              tokens = std::stoi(argv[7]);
    std::vector<int> ids, g;
    Engine::Logits l;
    while ((int)ids.size() < n)
      ids.insert(ids.end(), longest.begin(), longest.end());
    ids.resize(n);
    Prompt(e, s, ids, &l);
    Greedy(e, s, l, 32, d, g);
    Prompt(e, s, ids, &l);  // warm up
    const auto ns = [](clockid_t c) {
      timespec x;
      clock_gettime(c, &x);
      return (long long)x.tv_sec * 1000000000LL + x.tv_nsec;
    };
    const long long m0 = ns(CLOCK_MONOTONIC), b0 = ns(CLOCK_BOOTTIME);
    t0 = Clock::now();
    const int steps = Greedy(e, s, l, tokens, d, g);
    const double ms = Ms(t0);
    const long long m1 = ns(CLOCK_MONOTONIC), b1 = ns(CLOCK_BOOTTIME);
    std::printf(
        "profile prompt %d drafts %d: %d tokens in %d steps, %.1f ms (%.1f "
        "tok/s, %.2f ms/step)\nwindow monotonic %lld %lld boottime %lld %lld\n",
        n, d, tokens, steps, ms, tokens / ms * 1e3, ms / steps, m0, m1, b0, b1);
    e.Destroy(s);
    return 0;
  }
  out << "{";
  while (std::getline(in, line)) {
    std::istringstream is(line);
    std::string name;
    is >> name;
    std::vector<int> ids;
    for (int i; is >> i;)
      ids.push_back(i);
    if (ids.size() > longest.size())
      longest = ids;
    Engine::Logits l;
    std::vector<std::string> lp{"null"};
    double nll = 0;
    t0 = Clock::now();
    Prompt(e, s, ids, &l, [&](int i, const float* x) {
      const int want = i + 1 < (int)ids.size() ? ids[i + 1] : -1;
      if (want < 0)
        return;
      lp.push_back(Row(x, V, want));
      const auto& r = lp.back();
      const std::string key = "\"" + std::to_string(want) + "\": ";
      nll -= std::atof(r.c_str() + r.find(key) + key.size());
    });
    std::vector<int> gen;
    std::vector<std::string> glp;
    int next = Best(l.data(), V);
    for (int i = 0; i < 16; ++i) {
      gen.push_back(next);
      glp.push_back(Row(l.data(), V, -1));
      const int t[1] = {next};
      e.Append(s, t, &l);
      next = Best(l.data(), V);
    }
    std::printf("%s: %zu tokens, perplexity %.4f, %.1f s\n", name.c_str(),
                ids.size(), std::exp(nll / (ids.size() - 1)), Ms(t0) / 1e3);
    const auto list = [&](const auto& v, auto f) {
      std::string r = "[";
      for (const auto& x : v)
        r += (r.size() > 1 ? ", " : "") + f(x);
      return r + "]";
    };
    const auto num = [](int i) { return std::to_string(i); };
    const auto str = [](const std::string& x) { return x; };
    out << (first ? "" : ", ") << "\"" << name
        << "\": {\"ids\": " << list(ids, num) << ", \"gen\": " << list(gen, num)
        << ", \"prompt_lp\": " << list(lp, str)
        << ", \"gen_lp\": " << list(glp, str) << "}";
    first = false;
    std::vector<int> plain, with;
    Prompt(e, s, ids, &l);
    Greedy(e, s, l, 64, 0, plain);
    for (int d = 1; d <= kMaxDrafts; ++d) {
      Prompt(e, s, ids, &l);
      const int steps = Greedy(e, s, l, 64, d, with);
      with.resize(64);
      int same = 0;
      while (same < 64 && with[same] == plain[same])
        ++same;
      std::printf("  %d drafts: %d steps, same text for %d/64\n", d, steps,
                  same);
    }
  }
  out << "}\n";
  out.close();
  if (bench)
    for (int n : {128, 1024, 4096, 12000}) {
      std::vector<int> ids;
      while ((int)ids.size() < n)
        ids.insert(ids.end(), longest.begin(), longest.end());
      ids.resize(n);
      Engine::Logits l;
      Prompt(e, s, ids, &l);
      t0 = Clock::now();
      Prompt(e, s, ids, &l);
      const double p = Ms(t0);
      std::printf("bench %d: prompt %.0f ms (%.0f tok/s)", n, p, n / p * 1e3);
      for (int d = 0; d <= kMaxDrafts; ++d) {
        if (d)
          Prompt(e, s, ids, &l);
        std::vector<int> g;
        t0 = Clock::now();
        const int steps = Greedy(e, s, l, 128, d, g);
        const double t = Ms(t0);
        std::printf("; %d drafts %.1f tok/s (%.1f ms/step, %.2f tok/step)", d,
                    (g.size() - 1) / t * 1e3, t / steps,
                    double(g.size() - 1) / steps);
      }
      std::printf("\n");
    }
  e.Destroy(s);
  return 0;
} catch (const std::exception& x) {
  std::fprintf(stderr, "%s\n", x.what());
  return 1;
}
