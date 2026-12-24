// Copyright (C) 2026 IronBench Software, LLC
// SPDX-License-Identifier: AGPL-3.0-only

use soft_diode_wall::CompiledDiode;

fn main() {
    let policy_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "edge_test_policy.toml".to_string());
    let diode = CompiledDiode::load_from_file(&policy_path)
        .expect("CRITICAL: Cannot start diode without valid policy file");

    let valid_payload = r#"{
        "challenge_type": "query_optimization",
        "language_target": "rust",
        "synth_table_a": { "synth_col_id": 104, "synth_status": "PENDING" },
        "abstract_goal": "Resolve lock contention between synth_table_a and synth_table_b"
    }"#;

    let leak_payload = r#"{
        "challenge_type": "debug_trace",
        "abstract_goal": "Panic at /home/admin/private_db/records.sqlite row 9948210"
    }"#;

    println!("Valid test: {:?}", diode.inspect_outbound(valid_payload, false));
    println!("Leak test:  {:?}", diode.inspect_outbound(leak_payload, false));
}
