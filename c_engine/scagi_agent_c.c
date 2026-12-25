#include <stdint.h>

/* ScAGI Counts-Agent (SGC-Agent v1.0) — C11 -O3 -Werror Reference Engine.
 * Exact bit-for-bit parity mirror of Rattle `sgca_policy_admit` and `sgca_episode_score`.
 */

uint32_t sgca_policy_admit_c(uint32_t flags_4bit, uint32_t step, uint32_t max_steps) {
    if (flags_4bit > 15u || max_steps == 0u || max_steps > 16u) {
        return 196608u;
    }
    uint32_t eff = (step < max_steps) ? flags_4bit : (flags_4bit & 7u);
    if (eff == 15u) {
        return 65536u;
    }
    return 1u << eff;
}

uint32_t sgca_episode_score_c(uint32_t bm25_q8, uint32_t svd_cos_q8, uint32_t verified_count) {
    uint32_t b = (bm25_q8 > 4096u) ? 4096u : bm25_q8;
    uint32_t s = (svd_cos_q8 > 256u) ? 256u : svd_cos_q8;
    uint32_t v = (verified_count > 255u) ? 255u : verified_count;
    uint32_t bonus = (v >= 8u) ? 64u : (v * 8u);
    uint32_t raw = b * 2u + s * 6u + bonus;
    return (raw > 10000u) ? 10000u : raw;
}
