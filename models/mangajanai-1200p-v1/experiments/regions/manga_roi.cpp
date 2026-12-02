#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>
#include <mindspore/context.h>
#include <mindspore/model.h>
#include <mindspore/tensor.h>
#include <mutex>
#include <napi/native_api.h>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
static void ck(bool ok, const char *error) {
  if (!ok)
    throw std::runtime_error(error);
}
constexpr int tile = 160, halo = 10, input = 180, output = 360;
struct Runtime {
  OH_AI_ContextHandle ctx = nullptr;
  OH_AI_ModelHandle model = nullptr;
  OH_AI_TensorHandleArray ins{}, outs{};
  std::vector<uint8_t> weights;
  ~Runtime() {
    if (model)
      OH_AI_ModelDestroy(&model);
    if (ctx)
      OH_AI_ContextDestroy(&ctx);
  }
  void open(const void *data, size_t bytes) {
    const auto *p = (const uint8_t *)data;
    weights.assign(p, p + bytes);
    size_t count = 0;
    auto ds = OH_AI_GetAllNNRTDeviceDescs(&count);
    ck(ds, "NNRT missing");
    std::string n;
    for (size_t i = 0; i < count; i++) {
      auto d = OH_AI_GetElementOfNNRTDeviceDescs(ds, i);
      if (d &&
          OH_AI_GetTypeFromNNRTDeviceDesc(d) == OH_AI_NNRTDEVICE_ACCELERATOR) {
        auto s = OH_AI_GetNameFromNNRTDeviceDesc(d);
        if (s && std::string(s).find("NPU") == 0) {
          n = s;
          break;
        }
      }
    }
    OH_AI_DestroyAllNNRTDeviceDescs(&ds);
    ck(!n.empty(), "Kirin NPU missing");
    ctx = OH_AI_ContextCreate();
    model = OH_AI_ModelCreate();
    auto device = OH_AI_CreateNNRTDeviceInfoByName(n.c_str());
    ck(ctx && model && device, "NPU context");
    OH_AI_DeviceInfoSetPerformanceMode(device, OH_AI_PERFORMANCE_HIGH);
    OH_AI_DeviceInfoSetPriority(device, OH_AI_PRIORITY_LOW);
    OH_AI_ContextAddDeviceInfo(ctx, device);
    ck(OH_AI_ModelBuild(model, weights.data(), weights.size(),
                        OH_AI_MODELTYPE_MINDIR, ctx) == OH_AI_STATUS_SUCCESS,
       "NNRT build");
    ins = OH_AI_ModelGetInputs(model);
    ck(ins.handle_num == 1, "input count");
    size_t rank = 0;
    auto shape = OH_AI_TensorGetShape(ins.handle_list[0], &rank);
    ck(rank == 4 && shape[1] == 3 && shape[2] == input && shape[3] == input,
       "shape");
  }
  const float *predict(const uint8_t *rgba, int w, int h, int x, int y) {
    auto src = (float *)OH_AI_TensorGetMutableData(ins.handle_list[0]);
    ck(src, "input map");
    for (int r = 0; r < input; r++) {
      auto row = rgba + 4 * w * std::clamp(y + r - halo, 0, h - 1);
      for (int c = 0; c < input; c++) {
        auto p = row + 4 * std::clamp(x + c - halo, 0, w - 1);
        int k = r * input + c;
        for (int a = 0; a < 3; a++)
          src[k + a * input * input] = p[a] * (1.f / 255.f);
      }
    }
    ck(OH_AI_ModelPredict(model, ins, &outs, nullptr, nullptr) ==
               OH_AI_STATUS_SUCCESS &&
           outs.handle_num == 1,
       "NPU prediction");
    size_t rank = 0;
    auto shape = OH_AI_TensorGetShape(outs.handle_list[0], &rank);
    ck(rank == 4 && shape[1] == 3 && shape[2] == output && shape[3] == output,
       "output shape");
    auto dst = (const float *)OH_AI_TensorGetData(outs.handle_list[0]);
    ck(dst, "output map");
    return dst;
  }
};
static std::mutex mutex;
static std::unique_ptr<Runtime> light, heavy;
static void ensure(std::unique_ptr<Runtime> &runtime, const char *file) {
  if (runtime)
    return;
  std::ifstream inputFile(file, std::ios::binary);
  ck(bool(inputFile), "model file missing");
  std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(inputFile), {}};
  ck(bytes.size() > 10000 && bytes.size() < 40000000, "model size");
  auto trial = std::make_unique<Runtime>();
  trial->open(bytes.data(), bytes.size());
  runtime = std::move(trial);
}
static int luminance(const uint8_t *p) {
  return (77 * p[0] + 150 * p[1] + 29 * p[2] + 128) >> 8;
}
static int score(const uint8_t *in, int w, int h, int x, int y) {
  // Rank tiles by the amount of textured midtone paper. Exclude high-contrast
  // text edges, clean whites and flat ink.
  int mass = 0;
  for (int r = std::max(y, 2); r < std::min(y + tile, h - 2); r += 2)
    for (int c = std::max(x, 2); c < std::min(x + tile, w - 2); c += 2) {
      int lo = 255, hi = 0, sum = 0;
      for (int yy = -2; yy <= 2; yy += 2)
        for (int xx = -2; xx <= 2; xx += 2) {
          int v = luminance(in + 4 * ((r + yy) * w + c + xx));
          lo = std::min(lo, v);
          hi = std::max(hi, v);
          sum += v;
        }
      int range = hi - lo;
      if (sum > 9 * 28 && sum < 9 * 239 && range >= 4 && range <= 110)
        mass++;
    }
  return mass;
}
struct Plan {
  int w, h, nx, ny;
  std::vector<int> mask;
};
static Plan selectTiles(const uint8_t *in, int w, int h, int budget) {
  Plan p{w, h, (w + tile - 1) / tile, (h + tile - 1) / tile, {}};
  int n = p.nx * p.ny;
  p.mask.resize(n, budget == 100 ? 1 : 0);
  if (budget == 100 || budget == 0)
    return p;
  std::vector<std::pair<int, int>> scores;
  for (int j = 0; j < n; j++)
    scores.push_back(
        {score(in, w, h, (j % p.nx) * tile, (j / p.nx) * tile), j});
  std::stable_sort(
      scores.begin(), scores.end(),
      [](const auto &a, const auto &b) { return a.first > b.first; });
  for (int i = 0; i < (n * budget + 99) / 100 && scores[i].first >= 24; i++)
    p.mask[scores[i].second] = 1;
  return p;
}
static void render(Runtime &g, const uint8_t *in, uint8_t *dst, const Plan &p,
                   bool detail, bool blend) {
  for (int ty = 0; ty < p.ny; ty++)
    for (int tx = 0; tx < p.nx; tx++) {
      const int j = ty * p.nx + tx;
      if (detail && !p.mask[j])
        continue;
      // A light tile surrounded entirely by selected neighbours will be fully
      // overwritten.
      if (!detail && blend && p.mask[j]) {
        bool boundary = false;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            int xx = tx + dx, yy = ty + dy;
            if (xx >= 0 && xx < p.nx && yy >= 0 && yy < p.ny &&
                !p.mask[yy * p.nx + xx])
              boundary = true;
          }
        if (!boundary)
          continue;
      }
      int x = tx * tile, y = ty * tile, cw = 2 * std::min(tile, p.w - x),
          ch = 2 * std::min(tile, p.h - y);
      auto v = g.predict(in, p.w, p.h, x, y);
      for (int r = 0; r < ch; r++)
        for (int c = 0; c < cw; c++) {
          int weight = 24;
          if (detail && blend) {
            if (tx > 0 && !p.mask[j - 1])
              weight = std::min(weight, c + 1);
            if (tx + 1 < p.nx && !p.mask[j + 1])
              weight = std::min(weight, cw - c);
            if (ty > 0 && !p.mask[j - p.nx])
              weight = std::min(weight, r + 1);
            if (ty + 1 < p.ny && !p.mask[j + p.nx])
              weight = std::min(weight, ch - r);
          }
          auto pixel = dst + 4 * ((2 * y + r) * 2 * p.w + 2 * x + c);
          int k = (r + 2 * halo) * output + c + 2 * halo;
          for (int a = 0; a < 3; a++) {
            int value = std::clamp(
                int(v[k + a * output * output] * 255.f + .5f), 0, 255);
            pixel[a] =
                weight == 24
                    ? value
                    : (weight * value + (24 - weight) * pixel[a] + 12) / 24;
          }
          pixel[3] = 255;
        }
    }
}
static napi_value run(napi_env env, napi_callback_info info) {
  try {
    size_t argc = 6, bytes, ln, hn;
    void *rgba, *data;
    char lw[512] = {}, hw[512] = {};
    napi_value args[6], pixels, obj, v;
    int32_t w, h, budget;
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    ck(argc == 6, "arguments");
    napi_get_arraybuffer_info(env, args[0], &rgba, &bytes);
    napi_get_value_int32(env, args[1], &w);
    napi_get_value_int32(env, args[2], &h);
    napi_get_value_string_utf8(env, args[3], lw, sizeof(lw), &ln);
    napi_get_value_string_utf8(env, args[4], hw, sizeof(hw), &hn);
    napi_get_value_int32(env, args[5], &budget);
    ck(w > 0 && h > 0 && w <= 2400 && h <= 3000 && bytes == size_t(w * h * 4) &&
           ln > 0 && ln < 511 && hn > 0 && hn < 511 &&
           (budget == 0 || budget == 40 || budget == 100),
       "invalid trial");
    std::lock_guard<std::mutex> lock(mutex);
    auto t = Clock::now();
    if (budget < 100)
      ensure(light, lw);
    if (budget > 0)
      ensure(heavy, hw);
    double init = ms(t);
    t = Clock::now();
    auto in = (const uint8_t *)rgba;
    auto p = selectTiles(in, w, h, budget);
    double gating = ms(t);
    ck(napi_create_arraybuffer(env, bytes * 4, &data, &pixels) == napi_ok,
       "output allocation");
    auto out = (uint8_t *)data;
    if (budget < 100)
      render(*light, in, out, p, false, budget > 0);
    if (budget > 0)
      render(*heavy, in, out, p, true, budget < 100);
    double elapsed = ms(t);
    napi_create_object(env, &obj);
    napi_set_named_property(env, obj, "pixels", pixels);
    auto set = [&](const char *key, double value) {
      napi_create_double(env, value, &v);
      napi_set_named_property(env, obj, key, v);
    };
    set("init", init);
    set("native", elapsed);
    set("gating", gating);
    std::string mask;
    for (auto flag : p.mask)
      mask += flag ? '1' : '0';
    napi_create_string_utf8(env, mask.c_str(), mask.size(), &v);
    napi_set_named_property(env, obj, "mask", v);
    return obj;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}
static napi_value warm(napi_env env, napi_callback_info info) {
  try {
    size_t argc = 2, ln = 0, hn = 0;
    napi_value args[2], res;
    char lw[512] = {}, hw[512] = {};
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
    ck(argc == 2, "warm arguments");
    napi_get_value_string_utf8(env, args[0], lw, sizeof(lw), &ln);
    napi_get_value_string_utf8(env, args[1], hw, sizeof(hw), &hn);
    ck(ln > 0 && ln < 511 && hn > 0 && hn < 511, "model paths");
    std::lock_guard<std::mutex> lock(mutex);
    ensure(light, lw);
    ensure(heavy, hw);
    napi_get_boolean(env, true, &res);
    return res;
  } catch (const std::exception &e) {
    napi_throw_error(env, nullptr, e.what());
    return nullptr;
  }
}
static napi_value init(napi_env e, napi_value o) {
  napi_value f;
  napi_create_function(e, "process", 7, run, nullptr, &f);
  napi_set_named_property(e, o, "process", f);
  napi_create_function(e, "prepare", 7, warm, nullptr, &f);
  napi_set_named_property(e, o, "prepare", f);
  return o;
}
static napi_module mod = {1, 0, nullptr, init, "manga_roi", nullptr, {0}};
__attribute__((constructor)) static void reg() { napi_module_register(&mod); }
