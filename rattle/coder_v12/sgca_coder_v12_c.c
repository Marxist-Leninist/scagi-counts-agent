#include <stdint.h>

uint64_t sgca_v12_budget_ok(uint64_t attempt, uint64_t max_attempts, uint64_t code_bytes) {
    if (max_attempts == 0 || max_attempts > 8 || code_bytes == 0 || code_bytes > 65536) return 0;
    return attempt < max_attempts ? 1 : 0;
}

uint64_t sgca_v12_sandbox_admit(uint64_t flags_8bit, uint64_t attempt, uint64_t max_attempts, uint64_t code_bytes) {
    if (flags_8bit > 255 || max_attempts == 0 || max_attempts > 8 || code_bytes == 0 || code_bytes > 65536) return 196608;
    if (attempt >= max_attempts) {
        if (flags_8bit >= 32) return (flags_8bit - 32) + 1;
        return flags_8bit + 1;
    }
    return flags_8bit == 255 ? 65536 : flags_8bit + 1;
}

uint64_t sgca_v12_signature_contract_ok(uint64_t fn_found, uint64_t arity_match, uint64_t has_non_none_return) {
    return (fn_found == 1 && arity_match == 1 && has_non_none_return == 1) ? 1 : 0;
}

uint64_t sgca_v12_selftest_contract_ok(uint64_t imports_target, uint64_t calls_target, uint64_t assert_count) {
    return (imports_target == 1 && calls_target == 1 && assert_count > 0) ? 1 : 0;
}

uint64_t sgca_v12_codet_score(uint64_t admitted, uint64_t pub_pass, uint64_t pub_total, uint64_t cluster_size, uint64_t tests_passed) {
    if (admitted != 1 || pub_pass > pub_total || pub_pass > 1000 || cluster_size > 32 || tests_passed > 1000) return 0;
    return pub_pass * 1000000ULL + cluster_size * tests_passed;
}

uint64_t sgca_v12_select_better(uint64_t admit_a, uint64_t score_a, uint64_t admit_b, uint64_t score_b) {
    if (admit_a != 1) return admit_b == 1 ? 2 : 0;
    if (admit_b != 1) return 1;
    return score_b > score_a ? 2 : 1;
}

uint64_t sgca_v12_counts_repair_priority(uint64_t exact_sig_match, uint64_t verified_hits, uint64_t diff_lines) {
    if (diff_lines == 0 || diff_lines > 64) return 0;
    uint64_t sig_bonus = (exact_sig_match == 1) ? 1000ULL : 0ULL;
    uint64_t capped_hits = (verified_hits > 100ULL) ? 100ULL : verified_hits;
    return sig_bonus + capped_hits * 100ULL + (65ULL - diff_lines);
}

uint64_t sgca_v12_dynamic_gpu_judge(uint64_t static_passed, uint64_t static_total, uint64_t finite_losses, uint64_t loss_dropped, uint64_t ckpt_reloaded, uint64_t causal_zero_leak) {
    if (static_total == 0 || static_passed < static_total) return 0;
    return (finite_losses == 1 && loss_dropped == 1 && ckpt_reloaded == 1 && causal_zero_leak == 1) ? 1 : 0;
}
