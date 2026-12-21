//! Kernels for dense, row-major first-choice micro moment arrays.

use std::slice;

/// Return the demographic column, or `columns` if the values cannot be factored.
///
/// # Safety
/// `values` must address `rows * columns` aligned doubles and `selected` must address
/// `columns` writable bytes that do not overlap `values`. Both dimensions must be positive.
/// `values` must remain immutable during the call.
#[no_mangle]
pub unsafe extern "C" fn first_choice_category(
    values: *const f64,
    rows: usize,
    columns: usize,
    selected: *mut u8,
) -> usize {
    let values = unsafe { slice::from_raw_parts(values, rows * columns) };
    let selected = unsafe { slice::from_raw_parts_mut(selected, columns) };

    let Some((seed, column)) = values.chunks_exact(columns).find_map(|row| {
        row.iter().position(|&value| value != 0.0).map(|column| (row, column))
    }) else {
        selected.fill(0);
        return 0;
    };

    for (is_selected, &value) in selected.iter_mut().zip(seed) {
        *is_selected = u8::from(value != 0.0);
    }

    for row in values.chunks_exact(columns) {
        let demographic = row[column];
        if !demographic.is_finite() {
            return columns;
        }
        // Accumulate mismatches across each row so the compiler can vectorize the comparison.
        let mismatch = row.iter().zip(selected.iter()).fold(false, |mismatch, (&value, &is_selected)| {
            let expected = if is_selected == 0 { 0.0 } else { demographic };
            mismatch | (value != expected)
        });
        if mismatch {
            return columns;
        }
    }
    column
}

/// Return 2 for constant weights, 1 for weights that only vary across agents, and 0 otherwise.
///
/// # Safety
/// `weights` must address `rows * columns` aligned doubles. Both dimensions must be positive.
/// `weights` must remain immutable during the call.
#[no_mangle]
pub unsafe extern "C" fn classify_agent_weights(weights: *const f64, rows: usize, columns: usize) -> u8 {
    let weights = unsafe { slice::from_raw_parts(weights, rows * columns) };
    let first_weight = weights[0];
    let mut constant = true;

    for row in weights.chunks_exact(columns) {
        let weight = row[0];
        if !weight.is_finite() {
            return 0;
        }
        let mismatch = row.iter().fold(false, |mismatch, &value| mismatch | (weight != value));
        if mismatch {
            return 0;
        }
        constant &= weight == first_weight;
    }
    if constant {
        2
    } else {
        1
    }
}
