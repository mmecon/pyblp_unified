/* Validate the factorizations used by first-choice survey derivatives.
 * Read-only row-major double inputs. These routines do not sum or round data. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

size_t first_choice_category(const double *values, size_t rows, size_t columns, uint8_t *selected) {
    size_t first = 0;
    while (first < rows * columns && values[first] == 0.) ++first;
    if (first == rows * columns) {
        for (size_t j = 0; j < columns; ++j) selected[j] = 0;
        return 0;
    }
    const size_t column = first % columns;
    const double *seed = values + first - column;
    for (size_t j = 0; j < columns; ++j) selected[j] = seed[j] != 0.;
    for (size_t i = 0; i < rows; ++i) {
        const double *row = values + i * columns;
        double demographic = row[column];
        if (!isfinite(demographic)) return columns;
        int mismatch = 0;
        for (size_t j = 0; j < columns; ++j) {
            mismatch |= row[j] != (selected[j] ? demographic : 0.);
        }
        if (mismatch) return columns;
    }
    return column;
}

uint8_t classify_agent_weights(const double *weights, size_t rows, size_t columns) {
    int constant = 1;
    for (size_t i = 0; i < rows; ++i) {
        const double *row = weights + i * columns;
        if (!isfinite(row[0])) return 0;
        constant &= row[0] == weights[0];
        int mismatch = 0;
        for (size_t j = 1; j < columns; ++j) mismatch |= row[j] != row[0];
        if (mismatch) return 0;
    }
    return constant ? 2 : 1;
}
