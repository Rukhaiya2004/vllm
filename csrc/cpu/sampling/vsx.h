#pragma once

#include "common.h"

#include <altivec.h>
#include <torch/types.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace cpu_sampling::vsx {

using f32x4 = __vector float;
using u32x4 = __vector unsigned int;

struct F32x4x2 {
  f32x4 val[2];
};

FORCE_INLINE u32x4 splat_u32(uint32_t value) { return vec_splats(value); }

FORCE_INLINE u32x4 murmur3_hash32x4(u32x4 hash, u32x4 token_ids) {
  // `hash` contains the seed/position prefix. Mix four token IDs and finalize
  // four independent hashes, lane-for-lane matching murmur3_hash32().
  token_ids = token_ids * splat_u32(0xcc9e2d51);
  token_ids = vec_rl(token_ids, splat_u32(15));
  token_ids = token_ids * splat_u32(0x1b873593);
  hash = vec_xor(hash, token_ids);
  hash = vec_rl(hash, splat_u32(13));
  hash = hash * splat_u32(5) + splat_u32(0xe6546b64);
  hash = vec_xor(hash, splat_u32(16));
  hash = vec_xor(hash, vec_sr(hash, splat_u32(16)));
  hash = hash * splat_u32(0x85ebca6b);
  hash = vec_xor(hash, vec_sr(hash, splat_u32(13)));
  hash = hash * splat_u32(0xc2b2ae35);
  return vec_xor(hash, vec_sr(hash, splat_u32(16)));
}

FORCE_INLINE f32x4 murmur3_uniform32x4(u32x4 hash, u32x4 token_ids) {
  const u32x4 random = murmur3_hash32x4(hash, token_ids);
  // Evaluate u = round_fp32((random + 0.5) / 2^32) without first rounding the
  // entire 32-bit integer to FP32. Both scale factors are powers of two, so
  // the products are exact and fused/unfused evaluation agree.
  const u32x4 high = vec_sr(random, splat_u32(16));
  const u32x4 low = vec_and(random, splat_u32(0xffff));
  return vec_madd(vec_add(vec_ctf(low, 0), vec_splats(0.5f)),
                  vec_splats(2.3283064365386963e-10f),
                  vec_mul(vec_ctf(high, 0), vec_splats(1.52587890625e-05f)));
}

// Adapted from data and inline_logf in Arm Optimized Routines:
// math/aarch64/advsimd/logf.c at commit
// 59afb6fed4275e2fc249df49fce43ee5e75af178.
// https://github.com/ARM-software/optimized-routines
//
// The midpoint conversion produces u = round_fp32((hash + 0.5) / 2^32), so
// 2^-33 <= u <= 1. The direct inner call is clamped to [2^-24, 1], and the
// value passed to the outer call is either the positive series result or
// -log(max(1-u, 2^-24)), approximately in [2^-33, 24*ln(2)]. Both inputs are
// therefore finite positive normal FP32 values, so no special-value path is
// needed.
FORCE_INLINE f32x4 positive_normal_log(f32x4 value) {
  const f32x4 c2 = vec_splats(-0x1.4f9934p-3f);
  const f32x4 c4 = vec_splats(-0x1.00187cp-2f);
  const f32x4 c6 = vec_splats(-0x1.ffffc8p-2f);
  const f32x4 ln2 = vec_splats(0x1.62e43p-1f);
  const f32x4 odd0 = vec_splats(0x1.5a9aa2p-3f);
  const f32x4 odd1 = vec_splats(0x1.961348p-3f);
  const f32x4 odd2 = vec_splats(0x1.555d7cp-2f);
  const f32x4 odd3 = vec_splats(-0x1.3e737cp-3f);
  const u32x4 offset = splat_u32(0x3f2aaaab);

  // Reduce x to x = 2^n * (1+r), evaluate the log1p polynomial in r, then
  // reconstruct log(x) = n*log(2) + log1p(r).
  const u32x4 offset_value = vec_sub((u32x4)value, offset);
  const f32x4 exponent =
      vec_ctf(vec_sra((__vector signed int)offset_value, splat_u32(23)), 0);
  const u32x4 mantissa =
      vec_add(vec_and(offset_value, splat_u32(0x007fffff)), offset);
  const f32x4 reduced = vec_sub((f32x4)mantissa, vec_splats(1.0f));
  const f32x4 reduced_squared = vec_mul(reduced, reduced);

  f32x4 first = vec_madd(reduced, odd0, c2);
  f32x4 second = vec_madd(reduced, odd1, c4);
  f32x4 third = vec_madd(reduced, odd2, c6);
  first = vec_madd(reduced_squared, odd3, first);
  second = vec_madd(first, reduced_squared, second);
  third = vec_madd(second, reduced_squared, third);
  const f32x4 leading = vec_madd(ln2, exponent, reduced);
  return vec_madd(third, reduced_squared, leading);
}

FORCE_INLINE f32x4 log1p_neg_stable(f32x4 value) {
  // Each lane evaluates log(1-x). Use the degree-8 series near zero and the
  // direct logarithm elsewhere; vec_sel selects per lane without branches.
  f32x4 polynomial = vec_splats(1.0f / 8.0f);
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 7.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 6.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 5.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 4.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 3.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f / 2.0f));
  polynomial = vec_madd(value, polynomial, vec_splats(1.0f));
  const f32x4 series = -vec_mul(value, polynomial);
  const f32x4 direct = positive_normal_log(vec_max(
      vec_sub(vec_splats(1.0f), value), vec_splats(5.960464477539063e-08f)));
  return vec_sel(direct, series, vec_cmplt(value, vec_splats(0.25f)));
}

// Exact FP16 -> FP32 widening of four values held in the low 16 bits of each
// 32-bit lane. Scaling by 2^112 handles zeros, subnormals and normals; the
// threshold fix-up below maps Inf/NaN to the FP32 exponent 0xff.
FORCE_INLINE f32x4 half_bits_to_float(u32x4 half) {
  const u32x4 sign = vec_sl(vec_and(half, splat_u32(0x8000)), splat_u32(16));
  const u32x4 magnitude =
      vec_sl(vec_and(half, splat_u32(0x7fff)), splat_u32(13));
  const f32x4 value = vec_mul((f32x4)magnitude, vec_splats(0x1.0p+112f));
  const u32x4 bits = (u32x4)value;
  const u32x4 inf_nan_bits = vec_or(bits, splat_u32(0x7f800000));
  const u32x4 fixed = vec_sel(bits, inf_nan_bits,
                              vec_cmpge(value, vec_splats(65536.0f)));
  return (f32x4)vec_or(fixed, sign);
}

FORCE_INLINE F32x4x2 load_logits(const float* logits) {
  return {{vec_xl(0, logits), vec_xl(0, logits + 4)}};
}

FORCE_INLINE F32x4x2 load_logits(const c10::Half* logits) {
  const __vector unsigned short values =
      vec_xl(0, reinterpret_cast<const unsigned short*>(logits));
  const __vector unsigned short zero = vec_splats((unsigned short)0);
  // Interleaving with zero in element order zero-extends each halfword.
  return {{half_bits_to_float((u32x4)vec_mergeh(values, zero)),
           half_bits_to_float((u32x4)vec_mergel(values, zero))}};
}

FORCE_INLINE F32x4x2 load_logits(const c10::BFloat16* logits) {
  const __vector unsigned short values =
      vec_xl(0, reinterpret_cast<const unsigned short*>(logits));
  const __vector unsigned short zero = vec_splats((unsigned short)0);
  // BF16 is the upper half of FP32: placing each halfword above a zero
  // halfword widens it exactly.
  return {{(f32x4)vec_mergeh(zero, values), (f32x4)vec_mergel(zero, values)}};
}

FORCE_INLINE void update_winners(f32x4 scores, u32x4 token_ids, f32x4& best,
                                 u32x4& best_ids) {
  // Strict comparison keeps the first token of a lane on ties; token IDs only
  // grow along a lane.
  const auto update = vec_cmpgt(scores, best);
  best = vec_sel(best, scores, update);
  best_ids = vec_sel(best_ids, token_ids, update);
}

// Folds per-lane winners into the row winner. The smallest token ID wins ties
// to preserve first-occurrence argmax semantics.
template <int N>
FORCE_INLINE void reduce_winners(const f32x4 (&scores)[N],
                                 const u32x4 (&token_ids)[N],
                                 float& best_score, int64_t& best_idx) {
  // Spill to memory instead of vec_extract: GCC 13 hits an internal compiler
  // error on POWER10 when extracting lanes here.
  alignas(16) float lane_scores[4];
  alignas(16) uint32_t lane_ids[4];
  for (int i = 0; i < N; ++i) {
    vec_xst(scores[i], 0, lane_scores);
    vec_xst(token_ids[i], 0, lane_ids);
    for (int lane = 0; lane < 4; ++lane) {
      const float score = lane_scores[lane];
      const int64_t idx = lane_ids[lane];
      if (score > best_score || (score == best_score && idx < best_idx)) {
        best_score = score;
        best_idx = idx;
      }
    }
  }
}

FORCE_INLINE u32x4 token_id_vector(int64_t token_id) {
  const u32x4 lanes = {0, 1, 2, 3};
  return vec_add(splat_u32(static_cast<uint32_t>(token_id)), lanes);
}

template <typename scalar_t>
FORCE_INLINE void greedy_argmax(const scalar_t* logits, int64_t token_begin,
                                int64_t token_end, float& best_score,
                                int64_t& best_idx) {
  constexpr int64_t VEC_SIZE = 8;
  const f32x4 negative_infinity =
      vec_splats(-std::numeric_limits<float>::infinity());
  f32x4 best[2] = {negative_infinity, negative_infinity};
  u32x4 best_ids[2] = {splat_u32(static_cast<uint32_t>(token_begin)),
                       splat_u32(static_cast<uint32_t>(token_begin))};

  int64_t token_id = token_begin;
  for (; token_id + VEC_SIZE <= token_end; token_id += VEC_SIZE) {
    const F32x4x2 values = load_logits(logits + token_id);
    const u32x4 first_ids = token_id_vector(token_id);
    update_winners(values.val[0], first_ids, best[0], best_ids[0]);
    update_winners(values.val[1], vec_add(first_ids, splat_u32(4)), best[1],
                   best_ids[1]);
  }

  best_score = -std::numeric_limits<float>::infinity();
  best_idx = token_begin;
  reduce_winners(best, best_ids, best_score, best_idx);

  for (; token_id < token_end; ++token_id) {
    const float score = static_cast<float>(logits[token_id]);
    if (score > best_score) {
      best_score = score;
      best_idx = token_id;
    }
  }
}

template <typename scalar_t, bool APPLY_TEMPERATURE>
FORCE_INLINE void score_gumbel_block(const scalar_t* logits, int64_t token_id,
                                     u32x4 hash, f32x4 temperature,
                                     f32x4 (&best)[2], u32x4 (&best_ids)[2]) {
  // For each of eight tokens, compute
  //
  //   u = (Murmur3(seed, position, token) + 0.5) / 2^32
  //   g = -log(-log(1-u))
  //   scaled_logit = APPLY_TEMPERATURE ? logit / temperature : logit
  //   score = scaled_logit + g
  //
  // and fold it into the per-lane running winners.
  const u32x4 first_ids = token_id_vector(token_id);
  const u32x4 second_ids = vec_add(first_ids, splat_u32(4));
  const f32x4 inner_log0 =
      -log1p_neg_stable(murmur3_uniform32x4(hash, first_ids));
  const f32x4 inner_log1 =
      -log1p_neg_stable(murmur3_uniform32x4(hash, second_ids));
  const f32x4 noise0 = -positive_normal_log(inner_log0);
  const f32x4 noise1 = -positive_normal_log(inner_log1);

  F32x4x2 logit = load_logits(logits + token_id);
  if constexpr (APPLY_TEMPERATURE) {
    // Match Triton's temperature division bitwise: divide, don't multiply by
    // the reciprocal.
    logit.val[0] = vec_div(logit.val[0], temperature);
    logit.val[1] = vec_div(logit.val[1], temperature);
  }
  update_winners(vec_add(logit.val[0], noise0), first_ids, best[0],
                 best_ids[0]);
  update_winners(vec_add(logit.val[1], noise1), second_ids, best[1],
                 best_ids[1]);
}

template <typename scalar_t, bool APPLY_TEMPERATURE>
void gumbel_argmax(const scalar_t* logits, int64_t token_begin,
                   int64_t token_end, int64_t seed, int64_t position,
                   float temperature, float& best_score, int64_t& best_idx) {
  constexpr int64_t VEC_SIZE = 8;
  constexpr int64_t UNROLLED_SIZE = VEC_SIZE * 4;
  const int64_t vector_end =
      token_end - (token_end - token_begin) % UNROLLED_SIZE;
  const u32x4 hash = splat_u32(murmur3_hash32_prefix(seed, position, 0));
  const f32x4 temperature_vector = vec_splats(temperature);

  const f32x4 negative_infinity =
      vec_splats(-std::numeric_limits<float>::infinity());
  f32x4 best[2] = {negative_infinity, negative_infinity};
  u32x4 best_ids[2] = {splat_u32(static_cast<uint32_t>(token_begin)),
                       splat_u32(static_cast<uint32_t>(token_begin))};

  int64_t token_id = token_begin;
  for (; token_id < vector_end; token_id += UNROLLED_SIZE) {
    // Four independent eight-token blocks hide the log latency; they update
    // the running winners in increasing token order.
    score_gumbel_block<scalar_t, APPLY_TEMPERATURE>(
        logits, token_id, hash, temperature_vector, best, best_ids);
    score_gumbel_block<scalar_t, APPLY_TEMPERATURE>(
        logits, token_id + VEC_SIZE, hash, temperature_vector, best, best_ids);
    score_gumbel_block<scalar_t, APPLY_TEMPERATURE>(
        logits, token_id + 2 * VEC_SIZE, hash, temperature_vector, best,
        best_ids);
    score_gumbel_block<scalar_t, APPLY_TEMPERATURE>(
        logits, token_id + 3 * VEC_SIZE, hash, temperature_vector, best,
        best_ids);
  }

  const int64_t vector_tail_end = token_end - (token_end - token_id) % VEC_SIZE;
  for (; token_id < vector_tail_end; token_id += VEC_SIZE) {
    score_gumbel_block<scalar_t, APPLY_TEMPERATURE>(
        logits, token_id, hash, temperature_vector, best, best_ids);
  }

  best_score = -std::numeric_limits<float>::infinity();
  best_idx = token_begin;
  reduce_winners(best, best_ids, best_score, best_idx);

  for (; token_id < token_end; ++token_id) {
    float logit = static_cast<float>(logits[token_id]);
    if constexpr (APPLY_TEMPERATURE) logit /= temperature;
    const float score = logit + gumbel_noise32(seed, position, token_id);
    if (score > best_score) {
      best_score = score;
      best_idx = token_id;
    }
  }
}

}  // namespace cpu_sampling::vsx

namespace cpu_sampling {

template <typename scalar_t>
class SamplingImpl<cpu_utils::ISA::VSX, scalar_t> {
 public:
  using scalar_type = scalar_t;
  static constexpr int64_t RangeAlignment = 32;

  void greedy_argmax(const scalar_t* logits, int64_t token_begin,
                     int64_t token_end, float& best_score,
                     int64_t& best_idx) const {
    vsx::greedy_argmax(logits, token_begin, token_end, best_score, best_idx);
  }

  template <typename score_t, bool APPLY_TEMPERATURE>
  void gumbel_argmax(const scalar_t* logits, int64_t token_begin,
                     int64_t token_end, int64_t seed, int64_t position,
                     float temperature, score_t& best_score,
                     int64_t& best_idx) const {
    if constexpr (std::is_same_v<score_t, double>) {
      scalar_gumbel_argmax<scalar_t, double, APPLY_TEMPERATURE>(
          logits, token_begin, token_end, seed, position, temperature,
          best_score, best_idx);
    } else {
      vsx::gumbel_argmax<scalar_t, APPLY_TEMPERATURE>(
          logits, token_begin, token_end, seed, position, temperature,
          best_score, best_idx);
    }
  }
};

}  // namespace cpu_sampling
