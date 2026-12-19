#pragma once

// The synthetic file contains eight rows of FP32 scores per profile in this order.
struct Profile {
    const char* name;
    int heads, k, pool, window;
};

// Freeze the CUDA score file layout for the historical replay. New measurements
// use the E5 request's selector trace, including the 1 Mi contexts.
constexpr int max_visible = 524288;
constexpr Profile profiles[] = {
    {"GLM", 32, 512, 4, 0},
    {"DeepSeek", 64, 512, 4, 0},
    {"ERNIE", 64, 2048, 1, 128},
    {"Kimi", 32, 2048, 1, 0},
    {"Mistral", 32, 2048, 1, 0},
};
