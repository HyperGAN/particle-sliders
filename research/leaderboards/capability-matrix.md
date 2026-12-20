# Capability × Candidate Matrix

- **Total Capabilities:** `19`
- **Active-Suite Witnessed Covered:** `18/19`
- **Active-Suite Blind Spots:** `1` (cap_judge_ranking_stability)

| Capability | Track | Seat | Active Isolators | Diagnostic Isolators | Status | Verified Candidates |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cap_additive_interference_estimation` | `slider_seat` | `merge` | `probe_merge_overlap_interference` | — | `active_isolated` | UNMEASURED |
| `cap_background_preservation` | `slider_seat` | `targets` | `probe_identity_preservation` | — | `active_isolated` | `cand_joint2-tail_plus_anchor_pg018` (PASS) |
| `cap_catastrophic_goodhart_rejection` | `slider_seat` | `gate` | `probe_gate_goodhart_veto` | — | `active_isolated` | UNMEASURED |
| `cap_exact_adapter_suppression` | `slider_seat` | `removal` | `probe_removal_relearn` | — | `active_isolated` | UNMEASURED |
| `cap_foreground_target_recovery` | `slider_seat` | `targets` | `probe_targets_fg_matte` | — | `active_isolated` | UNMEASURED |
| `cap_high_branch_merge_floor_resilience` | `slider_seat` | `merge` | `probe_merge_v42_anima_224` | — | `active_isolated` | `iter211` (PASS), `iter212` (PASS), `iter213_combined` (PASS), `iter214` (PASS), `iter215` (PASS), `v4.2` (PASS) |
| `cap_inference_strength_calibration` | `slider_seat` | `strength` | `probe_strength_frontier` | — | `active_isolated` | UNMEASURED |
| `cap_judge_ranking_stability` | `slider_seat` | `judge` | — | `probe_judge_selection_churn` | `diagnostic_only_blind_spot` | UNMEASURED |
| `cap_memory_channel_visibility` | `core_architecture` | `core_critic` | `probe_core_paired_lb` | — | `active_isolated` | `cand_joint2_shared_net_r16_v1` (PASS), `particle-joint2-r16-v1` (PASS) |
| `cap_merged_slider_strength_rescaling` | `slider_seat` | `merge` | `probe_merge_v42_anima_224` | — | `active_isolated` | `iter211` (PASS), `iter212` (PASS), `iter213_combined` (PASS), `iter214` (PASS), `iter215` (PASS), `v4.2` (PASS) |
| `cap_multi_adapter_gain_retention` | `slider_seat` | `merge` | `probe_merge_rack_scale` | — | `active_isolated` | UNMEASURED |
| `cap_multi_slider_per_concept_retention` | `slider_seat` | `merge` | `probe_merge_v42_toy` | — | `active_isolated` | `cand_merge_iter000` (PASS), `iter211_minimax_ridge_cv` (PASS), `iter212_fp8_refit_and_group_scale` (PASS), `iter214_v43_guarded` (PASS), `iter215_v43_champion` (PASS) |
| `cap_nuisance_subspace_deflation` | `slider_seat` | `targets` | `probe_targets_nuisance_deflation` | — | `active_isolated` | UNMEASURED |
| `cap_paired_position_contrast` | `core_architecture` | `core_critic` | `probe_core_paired_lb` | — | `active_isolated` | `cand_joint2_shared_net_r16_v1` (PASS), `particle-joint2-r16-v1` (PASS) |
| `cap_shared_projection_capacity` | `core_architecture` | `core_adapter` | `probe_core_paired_lb` | — | `active_isolated` | `cand_joint2_shared_net_r16_v1` (PASS), `particle-joint2-r16-v1` (PASS) |
| `cap_sparse_sign_preservation` | `core_architecture` | `core_adapter` | `probe_identity_preservation` | — | `active_isolated` | `cand_joint2-tail_plus_anchor_pg018` (PASS) |
| `cap_subtle_identity_preservation` | `slider_seat` | `targets` | `probe_identity_preservation` | — | `active_isolated` | `cand_joint2-tail_plus_anchor_pg018` (PASS) |
| `cap_teacher_replay_ordering` | `slider_seat` | `collection` | `probe_collection_replay_order` | — | `active_isolated` | UNMEASURED |
| `cap_zero_residual_fixed_point` | `core_architecture` | `core_critic` | `probe_core_paired_lb` | — | `active_isolated` | `cand_joint2_shared_net_r16_v1` (PASS), `particle-joint2-r16-v1` (PASS) |
