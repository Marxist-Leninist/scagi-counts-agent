#include <stdint.h>

uint64_t sgca_durable_artifact_commit_ok(
    uint64_t claim_epoch, uint64_t current_epoch,
    uint64_t token_ok, uint64_t phase_ok, uint64_t running,
    uint64_t now, uint64_t lease_until, uint64_t deadline,
    uint64_t source_ok, uint64_t verified_ok
) {
    if (claim_epoch != current_epoch) return 0;
    if (token_ok != 1) return 0;
    if (phase_ok != 1) return 0;
    if (running != 1) return 0;
    if (now >= lease_until) return 0;
    if (now >= deadline) return 0;
    if (source_ok != 1) return 0;
    if (verified_ok != 1) return 0;
    return 1;
}

uint64_t sgca_gpu_device_admit(
    uint64_t requested_policy, uint64_t allow_gpu,
    uint64_t gpu_count, uint64_t free_mib, uint64_t min_free_mib
) {
    if (requested_policy > 2) return 0;
    if (requested_policy == 0) return 1;
    if (allow_gpu == 1 && gpu_count == 1 && free_mib >= min_free_mib) return 2;
    return (requested_policy == 1) ? 1 : 0;
}

uint64_t sgca_gpu_fallback_ok(
    uint64_t state_paused, uint64_t current_device_cuda,
    uint64_t claim_epoch, uint64_t current_epoch,
    uint64_t has_ckpt, uint64_t ckpt_sha_ok
) {
    if (state_paused != 1) return 0;
    if (current_device_cuda != 1) return 0;
    if (claim_epoch != current_epoch) return 0;
    if (has_ckpt > 1) return 0;
    if (has_ckpt == 1 && ckpt_sha_ok != 1) return 0;
    return 1;
}

uint64_t sgca_train_step_transition_ok(
    uint64_t prev_step, uint64_t next_step, uint64_t target_steps,
    uint64_t chunk_steps, uint64_t next_is_verify,
    uint64_t ckpt_bytes, uint64_t max_ckpt_bytes, uint64_t gpu_conflict
) {
    if (gpu_conflict != 0) return 0;
    if (chunk_steps == 0) return 0;
    if (prev_step >= target_steps) return 0;
    if (ckpt_bytes > max_ckpt_bytes) return 0;
    if (next_is_verify > 1) return 0;
    uint64_t rem = target_steps - prev_step;
    uint64_t delta = (chunk_steps < rem) ? chunk_steps : rem;
    uint64_t expected = prev_step + delta;
    if (next_step != expected) return 0;
    uint64_t should_verify = (expected == target_steps) ? 1ULL : 0ULL;
    if (next_is_verify != should_verify) return 0;
    return 1;
}

uint64_t sgca_causal_mask_allow(uint64_t query_pos, uint64_t key_pos, uint64_t seq_len) {
    if (query_pos >= seq_len) return 0;
    if (key_pos >= seq_len) return 0;
    if (key_pos > query_pos) return 0;
    return 1;
}

uint64_t sgca_profile_spec_ok(
    uint64_t profile_id, uint64_t target_steps,
    uint64_t chunk_steps, uint64_t claims_budget
) {
    if (profile_id > 1) return 0;
    if (target_steps == 0 || chunk_steps == 0) return 0;
    if (claims_budget < 4 || claims_budget > 64) return 0;
    uint64_t max_t = (profile_id == 0) ? 256ULL : 2048ULL;
    uint64_t max_c = (profile_id == 0) ? 16ULL : 128ULL;
    if (target_steps > max_t) return 0;
    if (chunk_steps > max_c) return 0;
    uint64_t train_slots = claims_budget - 3;
    if (target_steps > train_slots * chunk_steps) return 0;
    return 1;
}
