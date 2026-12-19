#pragma once
#include <stdint.h>

static inline void rival_escape_ptr(const void* p) {
    __asm__ volatile("" : : "r"(p) : "memory");
}

static inline void rival_escape_u32(uint32_t v) {
    __asm__ volatile("" : : "r"(v) : "memory");
}
