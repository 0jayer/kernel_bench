#pragma once

#include <cstdint>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace kv_trace {

struct LoadedTrace {
  std::string mode;
  uint32_t num_layers = 0;
  uint32_t num_rows = 0;
  std::vector<std::vector<int32_t>> layers;
};

inline LoadedTrace LoadTraceFile(const std::string& rel_path) {
  std::ifstream fin(rel_path);
  if (!fin.is_open()) {
    fin.open("../" + rel_path);
  }
  if (!fin.is_open()) {
    throw std::runtime_error("Could not open trace file: " + rel_path);
  }

  LoadedTrace tr;
  std::string line;
  while (std::getline(fin, line)) {
    if (line.empty() || line[0] == '#') continue;
    if (line.rfind("mode=", 0) == 0) {
      tr.mode = line.substr(5);
      continue;
    }
    if (line.rfind("layers=", 0) == 0) {
      std::istringstream iss(line);
      std::string tok;
      while (iss >> tok) {
        if (tok.rfind("layers=", 0) == 0) {
          tr.num_layers = static_cast<uint32_t>(std::stoul(tok.substr(7)));
        } else if (tok.rfind("rows=", 0) == 0) {
          tr.num_rows = static_cast<uint32_t>(std::stoul(tok.substr(5)));
        }
      }
      continue;
    }
    std::istringstream iss(line);
    std::vector<int32_t> vals;
    int32_t v = 0;
    while (iss >> v) vals.push_back(v);
    if (!vals.empty()) tr.layers.push_back(std::move(vals));
  }

  if (tr.layers.empty()) {
    throw std::runtime_error("Empty trace file: " + rel_path);
  }
  return tr;
}

inline std::vector<int32_t> SliceRequestTrace(const LoadedTrace& tr, uint32_t B) {
  const auto& src = tr.layers[0];
  std::vector<int32_t> out(B);
  for (uint32_t b = 0; b < B; ++b) {
    out[b] = src[b % src.size()];
  }
  return out;
}

inline std::vector<int32_t> SliceGroupVarlenTrace(
    const LoadedTrace& tr, uint32_t B, uint32_t h_kv,
    const std::vector<uint32_t>& layer_pool,
    std::vector<double>& head_ratios_out) {
  const uint32_t R = B * h_kv;
  std::vector<int32_t> out(R);
  const uint32_t prompts_per_layer =
      static_cast<uint32_t>(tr.layers[layer_pool[0]].size()) / h_kv;
  const uint32_t half_p = prompts_per_layer / 2U;

  for (uint32_t b = 0; b < B; ++b) {
    const uint32_t l_idx = layer_pool[(b / prompts_per_layer) % layer_pool.size()];
    const uint32_t local_b = b % prompts_per_layer;
    const uint32_t p_idx =
        (half_p > 0) ? ((local_b / 2U) + (local_b & 1U) * half_p) % prompts_per_layer
                     : local_b;
    const auto& lvec = tr.layers[l_idx];
    for (uint32_t h = 0; h < h_kv; ++h) {
      out[b * h_kv + h] = lvec[p_idx * h_kv + h];
    }
  }

  head_ratios_out.assign(h_kv, 0.0);
  const auto& ref_layer = tr.layers[layer_pool[0]];
  double global_mean = 0.0;
  for (uint32_t h = 0; h < h_kv; ++h) {
    double s = 0.0;
    for (uint32_t p = 0; p < prompts_per_layer; ++p) {
      s += static_cast<double>(ref_layer[p * h_kv + h]);
    }
    head_ratios_out[h] = s / static_cast<double>(prompts_per_layer);
    global_mean += head_ratios_out[h];
  }
  global_mean /= static_cast<double>(h_kv);
  if (global_mean > 0.0) {
    for (uint32_t h = 0; h < h_kv; ++h) head_ratios_out[h] /= global_mean;
  } else {
    head_ratios_out.assign(h_kv, 1.0);
  }
  return out;
}

}  // namespace kv_trace