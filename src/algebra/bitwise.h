#pragma once
#include <immintrin.h>
#include <cassert>
#include <span>

// Sets a = a xor b
inline void xor_avx2(std::span<uint8_t> a, std::span<uint8_t const> b)
{
    assert(a.size() == b.size());
    __m256i va, vb;
    auto pa = a.data();
    auto pb = b.data();
    size_t i = 0;
    for (; a.size() - i >= 32; i += 32)
    {
        va = _mm256_loadu_si256(reinterpret_cast<__m256i *>(pa + i));
        vb = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(pb + i));
        va = _mm256_xor_si256(va, vb);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pa + i), va);
    }
    for (; i < a.size(); i++)
    {
        pa[i] ^= pb[i];
    }
}

inline void xor_avx2(std::span<uint8_t> a, std::span<std::span<uint8_t const>> b)
{
    assert(b.size() > 0);
    assert(
        ([a, b]()
         {
            bool match = true;
            for (auto spb : b) {
                if (spb.size() != a.size()) match = false;
            }
            return match; }()));
    __m256i va1, va2, va3, va4, vb1, vb2, vb3, vb4;
    auto pa = a.data();
    size_t i = 0;
    for (; a.size() - i >= 128; i += 128)
    {
        va1 = _mm256_loadu_si256(reinterpret_cast<__m256i *>(pa + i));
        va2 = _mm256_loadu_si256(reinterpret_cast<__m256i *>(pa + i + 32));
        va3 = _mm256_loadu_si256(reinterpret_cast<__m256i *>(pa + i + 64));
        va4 = _mm256_loadu_si256(reinterpret_cast<__m256i *>(pa + i + 96));
        for (auto spb : b)
        {
            vb1 = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(spb.data() + i));
            vb2 = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(spb.data() + i + 32));
            vb3 = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(spb.data() + i + 64));
            vb4 = _mm256_loadu_si256(reinterpret_cast<__m256i const *>(spb.data() + i + 96));
            va1 = _mm256_xor_si256(va1, vb1);
            va2 = _mm256_xor_si256(va2, vb2);
            va3 = _mm256_xor_si256(va3, vb3);
            va4 = _mm256_xor_si256(va4, vb4);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pa + i), va1);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pa + i + 32), va2);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pa + i + 64), va3);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(pa + i + 96), va4);
    }
    for (; i < a.size(); i++)
    {
        for (auto spb : b)
        {
            pa[i] ^= spb[i];
        }
    }
}