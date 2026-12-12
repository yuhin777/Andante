#pragma once
#include <math.h>

// Inputs have had their maximum subtracted. Reduce to |r| <= log(2)/2;
// the degree-seven Taylor truncation is below 8e-9 on that interval.
static inline float stable_exp(float x) {
    if (x < -104.0f) return 0.0f;
    const int n = int(x * 1.4426950408889634f - 0.5f);
    float r = fmaf(float(n), -0.693145751953125f, x);
    r = fmaf(float(n), -1.428606765330187e-6f, r);
    float polynomial = 1.0f / 5040.0f;
    polynomial = fmaf(polynomial, r, 1.0f / 720.0f);
    polynomial = fmaf(polynomial, r, 1.0f / 120.0f);
    polynomial = fmaf(polynomial, r, 1.0f / 24.0f);
    polynomial = fmaf(polynomial, r, 1.0f / 6.0f);
    polynomial = fmaf(polynomial, r, 0.5f);
    polynomial = fmaf(polynomial, r, 1.0f);
    return ldexpf(fmaf(polynomial, r, 1.0f), n);
}
