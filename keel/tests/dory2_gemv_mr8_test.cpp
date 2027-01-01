// SPDX-License-Identifier: Apache-2.0
//
// Copyright 2026 KPS Contributors
//
// Parity, threadblock simulator, and bandwidth benchmark for Dory 2.0 Pillar 1:
//   1. k_dory2_gemv_i8_mr8
//   2. k_dory2_gemv_fitq2_t5p5_mr8
//   3. k_dory2_cond_lora256_mr8

#include "kps/keel/dory2_gemv_mr8.hpp"

#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

using namespace kps::keel::dory2_mr8;

struct ErrStats {
    double max_abs = 0.0;
    double rmse = 0.0;
    double cos = 1.0;
    uint32_t bit_mismatches = 0u;
};

ErrStats compare_f32(const std::vector<float>& ref,
                     const std::vector<float>& got) {
    ErrStats st;
    if (ref.size() != got.size() || ref.empty()) {
        st.max_abs = 1e9;
        st.cos = 0.0;
        return st;
    }
    double sum_sq = 0.0, dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t u0 = 0u, u1 = 0u;
        std::memcpy(&u0, &ref[i], 4);
        std::memcpy(&u1, &got[i], 4);
        if (u0 != u1) st.bit_mismatches++;
        double a = ref[i], b = got[i];
        double d = std::abs(a - b);
        if (d > st.max_abs) st.max_abs = d;
        sum_sq += d * d;
        dot += a * b;
        n0 += a * a;
        n1 += b * b;
    }
    st.rmse = std::sqrt(sum_sq / static_cast<double>(ref.size()));
    st.cos = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 1.0;
    return st;
}

ErrStats compare_f64(const std::vector<double>& ref,
                     const std::vector<float>& got) {
    ErrStats st;
    double sum_sq = 0.0, dot = 0.0, n0 = 0.0, n1 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = got[i];
        double d = std::abs(a - b);
        if (d > st.max_abs) st.max_abs = d;
        sum_sq += d * d;
        dot += a * b;
        n0 += a * a;
        n1 += b * b;
    }
    st.rmse = std::sqrt(sum_sq / static_cast<double>(ref.size()));
    st.cos = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 1.0;
    return st;
}

// Simulated 128-thread GPU block runner for k_dory2_gemv_i8_mr8
void sim_gpu_gemv_i8_mr8(const Dory2GemmI8Mr8Args& args) {
    const uint32_t n_ksup = args.K_pad >> 7u;
    const uint32_t gx = (args.rows + 7u) / 8u;
    const uint32_t gy = (args.batch + 7u) / 8u;
    for (uint32_t by = 0u; by < gy; ++by) {
        const uint32_t m_base = by * 8u;
        const uint32_t m_cnt = std::min(8u, args.batch - m_base);
        for (uint32_t bx = 0u; bx < gx; ++bx) {
            float s_red[4][2][8][32]{};
            std::barrier sync(128);
            std::vector<std::thread> threads;
            threads.reserve(128);
            for (uint32_t tid = 0u; tid < 128u; ++tid) {
                threads.emplace_back([&, tid]() {
                    const uint32_t sg = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    const uint32_t sub = lane & 7u;
                    const uint32_t ks_start = lane >> 3u;
                    const uint32_t r_base = bx * 8u + sg * 2u;
                    for (uint32_t rl = 0u; rl < 2u; ++rl) {
                        const uint32_t r = r_base + rl;
                        float acc[8]{};
                        if (r < args.rows) {
                            const int8_t* w_row =
                                args.w_i8 + static_cast<size_t>(r) * args.K_pad;
                            for (uint32_t ks = ks_start; ks < n_ksup; ks += 4u) {
                                const float se =
                                    args.s_eff[static_cast<size_t>(r) * n_ksup + ks];
                                const uint32_t k_off = (ks << 7u) + (sub << 4u);
                                uint32_t wv[4];
                                for (uint32_t q = 0u; q < 4u; ++q)
                                    wv[q] = load_u32_le(w_row + k_off + q * 4u);
                                for (uint32_t mi = 0u; mi < 8u; ++mi) {
                                    const uint32_t m =
                                        std::min(m_base + mi, args.batch - 1u);
                                    const int8_t* xp =
                                        args.x_q8 +
                                        static_cast<size_t>(m) * args.K_pad + k_off;
                                    uint32_t xv[4];
                                    for (uint32_t q = 0u; q < 4u; ++q)
                                        xv[q] = load_u32_le(xp + q * 4u);
                                    const float dx =
                                        args.x_ds[(static_cast<size_t>(m) * n_ksup + ks) * 2u];
                                    acc[mi] += static_cast<float>(sdot16_u32x4(wv, xv)) *
                                               (dx * se);
                                }
                            }
                        }
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            s_red[sg][rl][mi][lane] = acc[mi];
                        }
                    }
                    sync.arrive_and_wait();
                    if (lane < 2u) {
                        const uint32_t rl = lane;
                        const uint32_t r = r_base + rl;
                        if (r < args.rows) {
                            const float bv =
                                (args.bias != nullptr) ? args.bias[r] : 0.0f;
                            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                                float total = 0.0f;
                                for (uint32_t b = 0u; b < 4u; ++b) {
                                    float ls = 0.0f;
                                    for (uint32_t s = 0u; s < 8u; ++s)
                                        ls += s_red[sg][rl][mi][b * 8u + s];
                                    total += ls;
                                }
                                total += bv;
                                float& dst =
                                    args.y[static_cast<size_t>(m_base + mi) *
                                               args.out_stride +
                                           args.col_offset + r];
                                dst = args.add_mode ? (dst + total) : total;
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
    }
}

// Simulated 128-thread GPU block runner for k_dory2_gemv_fitq2_t5p5_mr8
void sim_gpu_gemv_t5p5_mr8(const Dory2GemvFitq2T5p5Mr8Args& args) {
    const uint32_t n_ksup = args.K_pad >> 7u;
    const uint32_t gx = (args.rows + 31u) / 32u;
    const uint32_t gy = (args.batch + 7u) / 8u;
    for (uint32_t by = 0u; by < gy; ++by) {
        const uint32_t m_base = by * 8u;
        const uint32_t m_cnt = std::min(8u, args.batch - m_base);
        for (uint32_t bx = 0u; bx < gx; ++bx) {
            const uint32_t rt_base = bx * 2u;
            uint32_t s_w[2][8][kFitq2T5p5SuperWords]{};
            std::barrier sync(128);
            std::vector<std::thread> threads;
            threads.reserve(128);
            for (uint32_t tid = 0u; tid < 128u; ++tid) {
                threads.emplace_back([&, tid]() {
                    const uint32_t wg_k = (tid >> 4u) & 7u;
                    const uint32_t r_loc = tid & 15u;
                    float acc[2][8]{};
                    for (uint32_t ks_base = 0u; ks_base < n_ksup; ks_base += 8u) {
                        const uint32_t ks = ks_base + wg_k;
                        for (uint32_t t = 0u; t < 2u; ++t) {
                            const uint32_t rt = rt_base + t;
                            if ((rt << 4u) < args.rows && ks < n_ksup) {
                                const uint32_t* src =
                                    args.tiles +
                                    (static_cast<size_t>(rt) * n_ksup + ks) *
                                        kFitq2T5p5SuperWords;
                                for (uint32_t i = r_loc; i < kFitq2T5p5SuperWords;
                                     i += 16u) {
                                    s_w[t][wg_k][i] = src[i];
                                }
                            }
                        }
                        sync.arrive_and_wait();
                        if (ks < n_ksup) {
                            for (uint32_t t = 0u; t < 2u; ++t) {
                                const uint32_t r = ((rt_base + t) << 4u) + r_loc;
                                if (r < args.rows) {
                                    const float se =
                                        args.s_eff[static_cast<size_t>(r) * n_ksup + ks];
                                    int32_t row_dot[8]{};
                                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                                        uint32_t wv[4];
                                        decode_t5p5_tile_row(
                                            s_w[t][wg_k] + ti * kFitq2T5p5TileWords,
                                            r_loc, wv);
                                        const uint32_t k_off = (ks << 7u) + (ti << 4u);
                                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                                            const uint32_t m =
                                                std::min(m_base + mi, args.batch - 1u);
                                            const int8_t* xp =
                                                args.x_q8 +
                                                static_cast<size_t>(m) * args.K_pad +
                                                k_off;
                                            uint32_t xv[4];
                                            for (uint32_t q = 0u; q < 4u; ++q)
                                                xv[q] = load_u32_le(xp + q * 4u);
                                            row_dot[mi] += sdot16_u32x4(wv, xv);
                                        }
                                    }
                                    for (uint32_t mi = 0u; mi < 8u; ++mi) {
                                        const uint32_t m =
                                            std::min(m_base + mi, args.batch - 1u);
                                        const float dx =
                                            args.x_ds[(static_cast<size_t>(m) * n_ksup +
                                                       ks) * 2u];
                                        acc[t][mi] +=
                                            static_cast<float>(row_dot[mi]) * (dx * se);
                                    }
                                }
                            }
                        }
                        sync.arrive_and_wait();
                    }
                    float* s_red = reinterpret_cast<float*>(&s_w[0][0][0]);
                    for (uint32_t t = 0u; t < 2u; ++t) {
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            s_red[((t * 8u + mi) * 8u + wg_k) * 16u + r_loc] =
                                acc[t][mi];
                        }
                    }
                    sync.arrive_and_wait();
                    if (wg_k < 2u) {
                        const uint32_t t = wg_k;
                        const uint32_t r = ((rt_base + t) << 4u) + r_loc;
                        if (r < args.rows) {
                            const float bv =
                                (args.bias != nullptr) ? args.bias[r] : 0.0f;
                            for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                                float total = 0.0f;
                                for (uint32_t b = 0u; b < 8u; ++b) {
                                    total +=
                                        s_red[((t * 8u + mi) * 8u + b) * 16u + r_loc];
                                }
                                total += bv;
                                float& dst =
                                    args.y[static_cast<size_t>(m_base + mi) *
                                               args.out_stride +
                                           args.col_offset + r];
                                dst = args.add_mode ? (dst + total) : total;
                            }
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
        }
    }
}

// Simulated 256-thread GPU block runner for k_dory2_cond_lora256_mr8
void sim_gpu_cond_lora256_mr8(const Dory2CondLora256Mr8Args& args) {
    const uint32_t H = args.hidden;
    const uint32_t R = args.rank;
    const uint32_t gx = (args.batch + 7u) / 8u;
    for (uint32_t bx = 0u; bx < gx; ++bx) {
        const uint32_t m_base = bx * 8u;
        const uint32_t m_cnt = std::min(8u, args.batch - m_base);
        float s_z[8][kLoraMaxRank]{};
        std::barrier sync(256);
        std::vector<std::thread> threads;
        threads.reserve(256);
        for (uint32_t tid = 0u; tid < 256u; ++tid) {
            threads.emplace_back([&, tid]() {
                if (tid < R) {
                    const uint16_t* wd_row =
                        args.w_down_bf16 + static_cast<size_t>(tid) * H;
                    const float g = args.adapter_gate[tid];
                    float dot_acc[8]{};
                    for (uint32_t h = 0u; h < H; ++h) {
                        const float w = bf16_to_f32(wd_row[h]);
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            const uint32_t m = std::min(m_base + mi, args.batch - 1u);
                            dot_acc[mi] += w * args.x_in[static_cast<size_t>(m) * H + h];
                        }
                    }
                    for (uint32_t mi = 0u; mi < 8u; ++mi) {
                        s_z[mi][tid] = dot_acc[mi] * g;
                    }
                }
                sync.arrive_and_wait();
                for (uint32_t j = tid; j < H; j += 256u) {
                    const uint16_t* wu_row =
                        args.w_up_bf16 + static_cast<size_t>(j) * R;
                    float dot_acc[8]{};
                    for (uint32_t r = 0u; r < R; ++r) {
                        const float w = bf16_to_f32(wu_row[r]);
                        for (uint32_t mi = 0u; mi < 8u; ++mi) {
                            dot_acc[mi] += w * s_z[mi][r];
                        }
                    }
                    for (uint32_t mi = 0u; mi < m_cnt; ++mi) {
                        args.x_hat_io[static_cast<size_t>(m_base + mi) * H + j] +=
                            dot_acc[mi];
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
    }
}

}  // namespace

int main() {
    std::mt19937 rng(0xD0274101u);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> s_dist(0.005f, 0.03f);

    uint32_t gates_pass = 0u;
    uint32_t gates_total = 0u;
    auto check = [&](bool ok, const char* msg) {
        ++gates_total;
        if (ok) ++gates_pass;
        std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", msg);
    };

    // -----------------------------------------------------------------------
    // 1. k_dory2_gemv_i8_mr8: bit-exact M=1..8 vs M=1 serial & 128-thread GPU sim
    // -----------------------------------------------------------------------
    const uint32_t i8_rows = 35u;  // non-multiple of 8 tail check
    const uint32_t i8_K = 640u;    // 5 K-superblocks (tests non-multiple of 4)
    const uint32_t i8_nks = i8_K >> 7u;
    std::vector<int8_t> w_i8(size_t(i8_rows) * i8_K);
    std::vector<float> s_eff_i8(size_t(i8_rows) * i8_nks);
    std::vector<float> bias_i8(i8_rows);
    for (auto& v : w_i8) v = static_cast<int8_t>(i8_dist(rng));
    for (auto& v : s_eff_i8) v = s_dist(rng);
    for (auto& v : bias_i8) v = f_dist(rng);

    for (uint32_t M : {1u, 2u, 4u, 5u, 7u, 8u}) {
        std::vector<int8_t> x_q8(size_t(M) * i8_K);
        std::vector<float> x_ds(size_t(M) * i8_nks * 2u);
        for (auto& v : x_q8) v = static_cast<int8_t>(i8_dist(rng));
        for (size_t i = 0; i < size_t(M) * i8_nks; ++i) {
            x_ds[i * 2u] = s_dist(rng);
            x_ds[i * 2u + 1u] = 0.0f;
        }
        std::vector<float> y_serial(size_t(M) * i8_rows, 0.25f);
        for (uint32_t m = 0u; m < M; ++m) {
            Dory2GemmI8Mr8Args a1{
                w_i8.data(), s_eff_i8.data(), x_q8.data() + size_t(m) * i8_K,
                x_ds.data() + size_t(m) * i8_nks * 2u, bias_i8.data(),
                y_serial.data() + size_t(m) * i8_rows, i8_rows, i8_K, 1u,
                i8_rows, 0u, 1u};
            ref_gemv_i8_mr8(a1);
        }
        std::vector<float> y_mr8(size_t(M) * i8_rows, 0.25f);
        Dory2GemmI8Mr8Args am{
            w_i8.data(), s_eff_i8.data(), x_q8.data(), x_ds.data(),
            bias_i8.data(), y_mr8.data(), i8_rows, i8_K, M, i8_rows, 0u, 1u};
        ref_gemv_i8_mr8(am);
        auto st = compare_f32(y_serial, y_mr8);
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "i8_mr8 M=%u vs M=1 serial: bit_mismatch=%u max_abs=%.3e cos=%.8f",
                      M, st.bit_mismatches, st.max_abs, st.cos);
        check(st.bit_mismatches == 0u, buf);

        if (M == 5u) {
            std::vector<float> y_sim(size_t(M) * i8_rows, 0.25f);
            Dory2GemmI8Mr8Args asim = am;
            asim.y = y_sim.data();
            sim_gpu_gemv_i8_mr8(asim);
            auto st_sim = compare_f32(y_mr8, y_sim);
            std::snprintf(
                buf, sizeof(buf),
                "i8_mr8 M=5 128t GPU block sim: bit_mismatch=%u max_abs=%.3e cos=%.8f",
                st_sim.bit_mismatches, st_sim.max_abs, st_sim.cos);
            check(st_sim.bit_mismatches == 0u, buf);
        }
    }

    // -----------------------------------------------------------------------
    // 2. k_dory2_gemv_fitq2_t5p5_mr8: bit-exact M=1..8 vs M=1 & 128t GPU sim
    // -----------------------------------------------------------------------
    const uint32_t t_rows = 37u;   // non-multiple of 16 and 32
    const uint32_t t_K = 1280u;    // 10 K-superblocks (tests 8+2 loop)
    const uint32_t t_nks = t_K >> 7u;
    const uint32_t t_nrt = (t_rows + 15u) >> 4u;
    std::vector<uint32_t> tiles(size_t(t_nrt) * t_nks * kFitq2T5p5SuperWords);
    std::vector<float> s_eff_t(size_t(t_rows) * t_nks);
    std::vector<float> bias_t(t_rows);
    for (auto& v : tiles) v = rng();
    for (auto& v : s_eff_t) v = s_dist(rng);
    for (auto& v : bias_t) v = f_dist(rng);

    for (uint32_t M : {1u, 3u, 5u, 8u, 11u}) {
        std::vector<int8_t> x_q8(size_t(M) * t_K);
        std::vector<float> x_ds(size_t(M) * t_nks * 2u);
        for (auto& v : x_q8) v = static_cast<int8_t>(i8_dist(rng));
        for (size_t i = 0; i < size_t(M) * t_nks; ++i) {
            x_ds[i * 2u] = s_dist(rng);
            x_ds[i * 2u + 1u] = 0.0f;
        }
        std::vector<float> y_serial(size_t(M) * t_rows, 0.0f);
        for (uint32_t m = 0u; m < M; ++m) {
            Dory2GemvFitq2T5p5Mr8Args a1{
                tiles.data(), s_eff_t.data(), x_q8.data() + size_t(m) * t_K,
                x_ds.data() + size_t(m) * t_nks * 2u, bias_t.data(),
                y_serial.data() + size_t(m) * t_rows, t_rows, t_K, 1u,
                t_rows, 0u, 0u};
            ref_gemv_fitq2_t5p5_mr8(a1);
        }
        std::vector<float> y_mr8(size_t(M) * t_rows, 0.0f);
        Dory2GemvFitq2T5p5Mr8Args am{
            tiles.data(), s_eff_t.data(), x_q8.data(), x_ds.data(),
            bias_t.data(), y_mr8.data(), t_rows, t_K, M, t_rows, 0u, 0u};
        ref_gemv_fitq2_t5p5_mr8(am);
        auto st = compare_f32(y_serial, y_mr8);
        char buf[170];
        std::snprintf(
            buf, sizeof(buf),
            "t5p5_mr8 M=%u vs M=1 serial: bit_mismatch=%u max_abs=%.3e cos=%.8f",
            M, st.bit_mismatches, st.max_abs, st.cos);
        check(st.bit_mismatches == 0u, buf);

        if (M == 5u) {
            std::vector<float> y_sim(size_t(M) * t_rows, 0.0f);
            Dory2GemvFitq2T5p5Mr8Args asim = am;
            asim.y = y_sim.data();
            sim_gpu_gemv_t5p5_mr8(asim);
            auto st_sim = compare_f32(y_mr8, y_sim);
            std::snprintf(
                buf, sizeof(buf),
                "t5p5_mr8 M=5 128t GPU block sim: bit_mismatch=%u max_abs=%.3e cos=%.8f",
                st_sim.bit_mismatches, st_sim.max_abs, st_sim.cos);
            check(st_sim.bit_mismatches == 0u, buf);
        }
    }

    // -----------------------------------------------------------------------
    // 3. k_dory2_cond_lora256_mr8: alias-safe fused vs FP64 oracle & 256t GPU sim
    // -----------------------------------------------------------------------
    const uint32_t H = 384u;  // exercises j += 256 loop
    const uint32_t R = 256u;
    std::vector<uint16_t> w_down(size_t(R) * H), w_up(size_t(H) * R);
    std::vector<float> gate(R);
    for (auto& v : w_down) v = f32_to_bf16_rne(f_dist(rng) * 0.1f);
    for (auto& v : w_up) v = f32_to_bf16_rne(f_dist(rng) * 0.1f);
    for (auto& v : gate) v = f_dist(rng);

    for (uint32_t M : {1u, 5u, 8u}) {
        std::vector<float> x_init(size_t(M) * H);
        for (auto& v : x_init) v = f_dist(rng);
        std::vector<double> oracle(size_t(M) * H);
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<double> z(R, 0.0);
            for (uint32_t r = 0u; r < R; ++r) {
                double d = 0.0;
                for (uint32_t h = 0u; h < H; ++h) {
                    d += static_cast<double>(bf16_to_f32(w_down[size_t(r) * H + h])) *
                         static_cast<double>(x_init[size_t(m) * H + h]);
                }
                z[r] = d * static_cast<double>(gate[r]);
            }
            for (uint32_t j = 0u; j < H; ++j) {
                double d = 0.0;
                for (uint32_t r = 0u; r < R; ++r) {
                    d += static_cast<double>(bf16_to_f32(w_up[size_t(j) * R + r])) * z[r];
                }
                oracle[size_t(m) * H + j] =
                    static_cast<double>(x_init[size_t(m) * H + j]) + d;
            }
        }
        // In-place alias-safe test (x_in == x_hat_io)
        std::vector<float> x_ref = x_init;
        Dory2CondLora256Mr8Args la{
            w_down.data(), w_up.data(), gate.data(), x_ref.data(), x_ref.data(),
            H, R, M};
        ref_cond_lora256_mr8(la);
        auto st64 = compare_f64(oracle, x_ref);
        char buf[170];
        std::snprintf(
            buf, sizeof(buf),
            "cond_lora256_mr8 M=%u in-place vs FP64: max_abs=%.3e rmse=%.3e cos=%.8f",
            M, st64.max_abs, st64.rmse, st64.cos);
        check(st64.max_abs < 1e-5 && st64.cos > 0.9999999, buf);

        if (M == 5u) {
            std::vector<float> x_sim = x_init;
            Dory2CondLora256Mr8Args lsim = la;
            lsim.x_in = x_sim.data();
            lsim.x_hat_io = x_sim.data();
            sim_gpu_cond_lora256_mr8(lsim);
            auto st_sim = compare_f32(x_ref, x_sim);
            std::snprintf(
                buf, sizeof(buf),
                "cond_lora256_mr8 M=5 256t GPU sim: bit_mismatch=%u max_abs=%.3e",
                st_sim.bit_mismatches, st_sim.max_abs);
            check(st_sim.bit_mismatches == 0u, buf);
        }
    }

    // -----------------------------------------------------------------------
    // 4. Analytical & CPU throughput check for Self-Spec M=5 (mr8 vs 2x mr4)
    // -----------------------------------------------------------------------
    const uint32_t bm_rows = 256u;
    const uint32_t bm_K = 2048u;  // 16 superblocks
    const uint32_t bm_nks = bm_K >> 7u;
    const uint32_t bm_nrt = (bm_rows + 15u) >> 4u;
    std::vector<uint32_t> bm_tiles(size_t(bm_nrt) * bm_nks * kFitq2T5p5SuperWords);
    std::vector<float> bm_se(size_t(bm_rows) * bm_nks, 0.01f);
    std::vector<int8_t> bm_x(5u * bm_K, 1);
    std::vector<float> bm_ds(5u * bm_nks * 2u, 0.01f);
    std::vector<float> bm_y(5u * bm_rows, 0.0f);
    for (auto& v : bm_tiles) v = rng();

    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        Dory2GemvFitq2T5p5Mr8Args a4{
            bm_tiles.data(), bm_se.data(), bm_x.data(), bm_ds.data(), nullptr,
            bm_y.data(), bm_rows, bm_K, 4u, bm_rows, 0u, 0u};
        Dory2GemvFitq2T5p5Mr8Args a1{
            bm_tiles.data(), bm_se.data(), bm_x.data() + 4u * bm_K,
            bm_ds.data() + 4u * bm_nks * 2u, nullptr,
            bm_y.data() + 4u * bm_rows, bm_rows, bm_K, 1u, bm_rows, 0u, 0u};
        ref_gemv_fitq2_t5p5_mr8(a4);
        ref_gemv_fitq2_t5p5_mr8(a1);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20; ++it) {
        Dory2GemvFitq2T5p5Mr8Args a5{
            bm_tiles.data(), bm_se.data(), bm_x.data(), bm_ds.data(), nullptr,
            bm_y.data(), bm_rows, bm_K, 5u, bm_rows, 0u, 0u};
        ref_gemv_fitq2_t5p5_mr8(a5);
    }
    auto t2 = std::chrono::steady_clock::now();
    const double ms_2pass =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_1pass =
        std::chrono::duration<double, std::milli>(t2 - t1).count();
    const double weight_bytes =
        double(bm_tiles.size()) * 4.0 + double(bm_se.size()) * 4.0;
    std::printf(
        "\n[BENCH] Self-Spec M=5 T5P5 (%ux%u, 20 iters): 2-pass(4+1)=%.2f ms "
        "(%.2f MiB wgt read) vs 1-pass mr8=%.2f ms (%.2f MiB wgt read) -> %.2fx faster\n",
        bm_rows, bm_K, ms_2pass, (weight_bytes * 2.0) / (1024.0 * 1024.0),
        ms_1pass, weight_bytes / (1024.0 * 1024.0), ms_2pass / ms_1pass);

    std::printf("\nSUMMARY: %u/%u gates PASS\n", gates_pass, gates_total);
    return (gates_pass == gates_total) ? 0 : 1;
}
