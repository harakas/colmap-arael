// SPDX-License-Identifier: BSD-3-Clause

use arael::simple_lm::SchurGrouping;
use serde_json::Value;

/// Cases saved before grouping was available always used separate blocks.
fn saved_grouping(sparse: &Value) -> SchurGrouping {
    match sparse.get("schur_grouping") {
        None => SchurGrouping::Off,
        Some(value) => match value.as_u64() {
            Some(0) => SchurGrouping::Off,
            Some(1) => SchurGrouping::Auto,
            _ => panic!("invalid saved schur_grouping: {value}"),
        },
    }
}

/// ARAEL_SCHUR_GROUPING overrides the saved option for a benchmark run.
pub fn grouping(sparse: &Value) -> SchurGrouping {
    match std::env::var("ARAEL_SCHUR_GROUPING") {
        Err(std::env::VarError::NotPresent) => saved_grouping(sparse),
        Ok(s) if s.eq_ignore_ascii_case("auto") => SchurGrouping::Auto,
        Ok(s) if s.eq_ignore_ascii_case("off") => SchurGrouping::Off,
        _ => panic!("ARAEL_SCHUR_GROUPING must be auto or off"),
    }
}

#[test]
fn reads_old_and_new_grouping_settings() {
    use serde_json::json;
    assert_eq!(saved_grouping(&json!({})), SchurGrouping::Off);
    assert_eq!(saved_grouping(&json!({"schur_grouping": 0})), SchurGrouping::Off);
    assert_eq!(saved_grouping(&json!({"schur_grouping": 1})), SchurGrouping::Auto);
}

#[test]
#[should_panic(expected = "invalid saved schur_grouping")]
fn rejects_unknown_grouping_settings() {
    saved_grouping(&serde_json::json!({"schur_grouping": 2}));
}
