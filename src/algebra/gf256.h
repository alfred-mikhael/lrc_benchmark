#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cassert>
#include <span>
#include <immintrin.h>

class GF256
{
    static constexpr size_t DEFAULT_BLOCK_SIZE = 4 * 1024;

    // GF(256): polynomial 0x11D, primitive element 0x02.
    inline static const __m256i fma_mask = _mm256_set1_epi8(0x0F);
    // Repeat the 255-element cycle to avoid modulo in multiplication and division.
    static constexpr std::uint8_t exp_table[510] = {
        0x01,
        0x02,
        0x04,
        0x08,
        0x10,
        0x20,
        0x40,
        0x80,
        0x1d,
        0x3a,
        0x74,
        0xe8,
        0xcd,
        0x87,
        0x13,
        0x26,
        0x4c,
        0x98,
        0x2d,
        0x5a,
        0xb4,
        0x75,
        0xea,
        0xc9,
        0x8f,
        0x03,
        0x06,
        0x0c,
        0x18,
        0x30,
        0x60,
        0xc0,
        0x9d,
        0x27,
        0x4e,
        0x9c,
        0x25,
        0x4a,
        0x94,
        0x35,
        0x6a,
        0xd4,
        0xb5,
        0x77,
        0xee,
        0xc1,
        0x9f,
        0x23,
        0x46,
        0x8c,
        0x05,
        0x0a,
        0x14,
        0x28,
        0x50,
        0xa0,
        0x5d,
        0xba,
        0x69,
        0xd2,
        0xb9,
        0x6f,
        0xde,
        0xa1,
        0x5f,
        0xbe,
        0x61,
        0xc2,
        0x99,
        0x2f,
        0x5e,
        0xbc,
        0x65,
        0xca,
        0x89,
        0x0f,
        0x1e,
        0x3c,
        0x78,
        0xf0,
        0xfd,
        0xe7,
        0xd3,
        0xbb,
        0x6b,
        0xd6,
        0xb1,
        0x7f,
        0xfe,
        0xe1,
        0xdf,
        0xa3,
        0x5b,
        0xb6,
        0x71,
        0xe2,
        0xd9,
        0xaf,
        0x43,
        0x86,
        0x11,
        0x22,
        0x44,
        0x88,
        0x0d,
        0x1a,
        0x34,
        0x68,
        0xd0,
        0xbd,
        0x67,
        0xce,
        0x81,
        0x1f,
        0x3e,
        0x7c,
        0xf8,
        0xed,
        0xc7,
        0x93,
        0x3b,
        0x76,
        0xec,
        0xc5,
        0x97,
        0x33,
        0x66,
        0xcc,
        0x85,
        0x17,
        0x2e,
        0x5c,
        0xb8,
        0x6d,
        0xda,
        0xa9,
        0x4f,
        0x9e,
        0x21,
        0x42,
        0x84,
        0x15,
        0x2a,
        0x54,
        0xa8,
        0x4d,
        0x9a,
        0x29,
        0x52,
        0xa4,
        0x55,
        0xaa,
        0x49,
        0x92,
        0x39,
        0x72,
        0xe4,
        0xd5,
        0xb7,
        0x73,
        0xe6,
        0xd1,
        0xbf,
        0x63,
        0xc6,
        0x91,
        0x3f,
        0x7e,
        0xfc,
        0xe5,
        0xd7,
        0xb3,
        0x7b,
        0xf6,
        0xf1,
        0xff,
        0xe3,
        0xdb,
        0xab,
        0x4b,
        0x96,
        0x31,
        0x62,
        0xc4,
        0x95,
        0x37,
        0x6e,
        0xdc,
        0xa5,
        0x57,
        0xae,
        0x41,
        0x82,
        0x19,
        0x32,
        0x64,
        0xc8,
        0x8d,
        0x07,
        0x0e,
        0x1c,
        0x38,
        0x70,
        0xe0,
        0xdd,
        0xa7,
        0x53,
        0xa6,
        0x51,
        0xa2,
        0x59,
        0xb2,
        0x79,
        0xf2,
        0xf9,
        0xef,
        0xc3,
        0x9b,
        0x2b,
        0x56,
        0xac,
        0x45,
        0x8a,
        0x09,
        0x12,
        0x24,
        0x48,
        0x90,
        0x3d,
        0x7a,
        0xf4,
        0xf5,
        0xf7,
        0xf3,
        0xfb,
        0xeb,
        0xcb,
        0x8b,
        0x0b,
        0x16,
        0x2c,
        0x58,
        0xb0,
        0x7d,
        0xfa,
        0xe9,
        0xcf,
        0x83,
        0x1b,
        0x36,
        0x6c,
        0xd8,
        0xad,
        0x47,
        0x8e,
        0x01,
        0x02,
        0x04,
        0x08,
        0x10,
        0x20,
        0x40,
        0x80,
        0x1d,
        0x3a,
        0x74,
        0xe8,
        0xcd,
        0x87,
        0x13,
        0x26,
        0x4c,
        0x98,
        0x2d,
        0x5a,
        0xb4,
        0x75,
        0xea,
        0xc9,
        0x8f,
        0x03,
        0x06,
        0x0c,
        0x18,
        0x30,
        0x60,
        0xc0,
        0x9d,
        0x27,
        0x4e,
        0x9c,
        0x25,
        0x4a,
        0x94,
        0x35,
        0x6a,
        0xd4,
        0xb5,
        0x77,
        0xee,
        0xc1,
        0x9f,
        0x23,
        0x46,
        0x8c,
        0x05,
        0x0a,
        0x14,
        0x28,
        0x50,
        0xa0,
        0x5d,
        0xba,
        0x69,
        0xd2,
        0xb9,
        0x6f,
        0xde,
        0xa1,
        0x5f,
        0xbe,
        0x61,
        0xc2,
        0x99,
        0x2f,
        0x5e,
        0xbc,
        0x65,
        0xca,
        0x89,
        0x0f,
        0x1e,
        0x3c,
        0x78,
        0xf0,
        0xfd,
        0xe7,
        0xd3,
        0xbb,
        0x6b,
        0xd6,
        0xb1,
        0x7f,
        0xfe,
        0xe1,
        0xdf,
        0xa3,
        0x5b,
        0xb6,
        0x71,
        0xe2,
        0xd9,
        0xaf,
        0x43,
        0x86,
        0x11,
        0x22,
        0x44,
        0x88,
        0x0d,
        0x1a,
        0x34,
        0x68,
        0xd0,
        0xbd,
        0x67,
        0xce,
        0x81,
        0x1f,
        0x3e,
        0x7c,
        0xf8,
        0xed,
        0xc7,
        0x93,
        0x3b,
        0x76,
        0xec,
        0xc5,
        0x97,
        0x33,
        0x66,
        0xcc,
        0x85,
        0x17,
        0x2e,
        0x5c,
        0xb8,
        0x6d,
        0xda,
        0xa9,
        0x4f,
        0x9e,
        0x21,
        0x42,
        0x84,
        0x15,
        0x2a,
        0x54,
        0xa8,
        0x4d,
        0x9a,
        0x29,
        0x52,
        0xa4,
        0x55,
        0xaa,
        0x49,
        0x92,
        0x39,
        0x72,
        0xe4,
        0xd5,
        0xb7,
        0x73,
        0xe6,
        0xd1,
        0xbf,
        0x63,
        0xc6,
        0x91,
        0x3f,
        0x7e,
        0xfc,
        0xe5,
        0xd7,
        0xb3,
        0x7b,
        0xf6,
        0xf1,
        0xff,
        0xe3,
        0xdb,
        0xab,
        0x4b,
        0x96,
        0x31,
        0x62,
        0xc4,
        0x95,
        0x37,
        0x6e,
        0xdc,
        0xa5,
        0x57,
        0xae,
        0x41,
        0x82,
        0x19,
        0x32,
        0x64,
        0xc8,
        0x8d,
        0x07,
        0x0e,
        0x1c,
        0x38,
        0x70,
        0xe0,
        0xdd,
        0xa7,
        0x53,
        0xa6,
        0x51,
        0xa2,
        0x59,
        0xb2,
        0x79,
        0xf2,
        0xf9,
        0xef,
        0xc3,
        0x9b,
        0x2b,
        0x56,
        0xac,
        0x45,
        0x8a,
        0x09,
        0x12,
        0x24,
        0x48,
        0x90,
        0x3d,
        0x7a,
        0xf4,
        0xf5,
        0xf7,
        0xf3,
        0xfb,
        0xeb,
        0xcb,
        0x8b,
        0x0b,
        0x16,
        0x2c,
        0x58,
        0xb0,
        0x7d,
        0xfa,
        0xe9,
        0xcf,
        0x83,
        0x1b,
        0x36,
        0x6c,
        0xd8,
        0xad,
        0x47,
        0x8e,
    };
    // log(0) is undefined; arithmetic handles zero before looking it up.
    static constexpr std::uint8_t log_table[256] = {
        0x00,
        0x00,
        0x01,
        0x19,
        0x02,
        0x32,
        0x1a,
        0xc6,
        0x03,
        0xdf,
        0x33,
        0xee,
        0x1b,
        0x68,
        0xc7,
        0x4b,
        0x04,
        0x64,
        0xe0,
        0x0e,
        0x34,
        0x8d,
        0xef,
        0x81,
        0x1c,
        0xc1,
        0x69,
        0xf8,
        0xc8,
        0x08,
        0x4c,
        0x71,
        0x05,
        0x8a,
        0x65,
        0x2f,
        0xe1,
        0x24,
        0x0f,
        0x21,
        0x35,
        0x93,
        0x8e,
        0xda,
        0xf0,
        0x12,
        0x82,
        0x45,
        0x1d,
        0xb5,
        0xc2,
        0x7d,
        0x6a,
        0x27,
        0xf9,
        0xb9,
        0xc9,
        0x9a,
        0x09,
        0x78,
        0x4d,
        0xe4,
        0x72,
        0xa6,
        0x06,
        0xbf,
        0x8b,
        0x62,
        0x66,
        0xdd,
        0x30,
        0xfd,
        0xe2,
        0x98,
        0x25,
        0xb3,
        0x10,
        0x91,
        0x22,
        0x88,
        0x36,
        0xd0,
        0x94,
        0xce,
        0x8f,
        0x96,
        0xdb,
        0xbd,
        0xf1,
        0xd2,
        0x13,
        0x5c,
        0x83,
        0x38,
        0x46,
        0x40,
        0x1e,
        0x42,
        0xb6,
        0xa3,
        0xc3,
        0x48,
        0x7e,
        0x6e,
        0x6b,
        0x3a,
        0x28,
        0x54,
        0xfa,
        0x85,
        0xba,
        0x3d,
        0xca,
        0x5e,
        0x9b,
        0x9f,
        0x0a,
        0x15,
        0x79,
        0x2b,
        0x4e,
        0xd4,
        0xe5,
        0xac,
        0x73,
        0xf3,
        0xa7,
        0x57,
        0x07,
        0x70,
        0xc0,
        0xf7,
        0x8c,
        0x80,
        0x63,
        0x0d,
        0x67,
        0x4a,
        0xde,
        0xed,
        0x31,
        0xc5,
        0xfe,
        0x18,
        0xe3,
        0xa5,
        0x99,
        0x77,
        0x26,
        0xb8,
        0xb4,
        0x7c,
        0x11,
        0x44,
        0x92,
        0xd9,
        0x23,
        0x20,
        0x89,
        0x2e,
        0x37,
        0x3f,
        0xd1,
        0x5b,
        0x95,
        0xbc,
        0xcf,
        0xcd,
        0x90,
        0x87,
        0x97,
        0xb2,
        0xdc,
        0xfc,
        0xbe,
        0x61,
        0xf2,
        0x56,
        0xd3,
        0xab,
        0x14,
        0x2a,
        0x5d,
        0x9e,
        0x84,
        0x3c,
        0x39,
        0x53,
        0x47,
        0x6d,
        0x41,
        0xa2,
        0x1f,
        0x2d,
        0x43,
        0xd8,
        0xb7,
        0x7b,
        0xa4,
        0x76,
        0xc4,
        0x17,
        0x49,
        0xec,
        0x7f,
        0x0c,
        0x6f,
        0xf6,
        0x6c,
        0xa1,
        0x3b,
        0x52,
        0x29,
        0x9d,
        0x55,
        0xaa,
        0xfb,
        0x60,
        0x86,
        0xb1,
        0xbb,
        0xcc,
        0x3e,
        0x5a,
        0xcb,
        0x59,
        0x5f,
        0xb0,
        0x9c,
        0xa9,
        0xa0,
        0x51,
        0x0b,
        0xf5,
        0x16,
        0xeb,
        0x7a,
        0x75,
        0x2c,
        0xd7,
        0x4f,
        0xae,
        0xd5,
        0xe9,
        0xe6,
        0xe7,
        0xad,
        0xe8,
        0x74,
        0xd6,
        0xf4,
        0xea,
        0xa8,
        0x50,
        0x58,
        0xaf,
    };

public:
    static constexpr uint8_t mult(uint8_t a, uint8_t b)
    {
        if (a == 0 || b == 0)
            return 0;
        return exp_table[log_table[a] + log_table[b]];
    }

    // All 256 constant multipliers occupy 64 KiB; a fixed-factor loop uses
    // just one 256-byte row. Generated at compile time, shared across callers.
    static const std::array<uint8_t, 256> &multiplication_table(uint8_t factor)
    {
        alignas(32) static constexpr auto tables = []
        {
            std::array<std::array<uint8_t, 256>, 256> result{};
            for (std::size_t a = 0; a < result.size(); ++a)
                for (std::size_t b = 0; b < result[a].size(); ++b)
                    result[a][b] = mult(static_cast<uint8_t>(a), static_cast<uint8_t>(b));
            return result;
        }();
        return tables[factor];
    }
    static inline uint8_t div(uint8_t a, uint8_t b)
    {
        assert(b != 0);
        if (a == 0)
            return 0;
        return exp_table[log_table[a] + 255 - log_table[b]];
    }
    static inline uint8_t inv(uint8_t a)
    {
        assert(a != 0);
        // can't use ~log_table[a] because of integer promotion
        // which interprets that as a signed integer.
        return exp_table[255 - log_table[a]];
    }
    static const __m256i lo_nib(uint8_t factor)
    {
        alignas(32) static constexpr auto tables = []
        {
            std::array<std::array<uint8_t, 32>, 256> result{};
            for (size_t i = 0; i < result.size(); ++i)
            {
                for (size_t j = 0; j < 16; ++j)
                {
                    result[i][j] = mult(static_cast<uint8_t>(i),
                                        static_cast<uint8_t>(j));
                    result[i][16 + j] = result[i][j];
                }
            }
            return result;
        }();

        return _mm256_load_si256(
            reinterpret_cast<const __m256i *>(tables[factor].data()));
    }
    static const __m256i hi_nib(uint8_t factor)
    {
        alignas(32) static constexpr auto tables = []
        {
            std::array<std::array<uint8_t, 32>, 256> result{};
            for (size_t i = 0; i < result.size(); ++i)
            {
                for (size_t j = 0; j < 16; ++j)
                {
                    result[i][j] = mult(static_cast<uint8_t>(i),
                                        16 * static_cast<uint8_t>(j));
                    result[i][16 + j] = result[i][j];
                }
            }
            return result;
        }();

        return _mm256_load_si256(
            reinterpret_cast<const __m256i *>(tables[factor].data()));
    }

    static inline constexpr void fma_avx2(__m256i &a, __m256i b, uint8_t c)
    {
        __m256i lo = lo_nib(c);
        __m256i hi = hi_nib(c);

        // split bytes into high / low nibbles
        lo = _mm256_shuffle_epi8(lo, _mm256_and_si256(b, GF256::fma_mask));
        hi = _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(b, 4), GF256::fma_mask));
        lo = _mm256_xor_si256(lo, hi);
        a = _mm256_xor_si256(a, lo);
    }
    static inline constexpr void fma_avx2(__m256i &a, __m256i b, __m256i lo, __m256i hi)
    {
        // split bytes into high / low nibbles
        lo = _mm256_shuffle_epi8(lo, _mm256_and_si256(b, GF256::fma_mask));
        hi = _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(b, 4), GF256::fma_mask));
        lo = _mm256_xor_si256(lo, hi);
        a = _mm256_xor_si256(a, lo);
    }

    // Accumulates the GF256 weighted sum into out; initialize out to zero for
    // just the sum. Each input must match out.size(), with one coefficient per
    // input. num_threads and block_size (in bytes) must both be positive.
    static inline constexpr void fma_avx2(std::span<uint8_t> out,
                                          std::span<const std::span<const uint8_t>> in,
                                          std::span<const uint8_t> coeff, uint16_t num_threads = 1,
                                          size_t block_size = DEFAULT_BLOCK_SIZE)
    {
        assert(in.size() == coeff.size());
        assert(num_threads > 0);
        assert(block_size > 0);
        assert(([&]
                {
            for (const auto input : in)
                if (input.size() != out.size())
                    return false;
            return true; }()));
        const size_t num_blocks = out.size() / block_size + (out.size() % block_size != 0);
#pragma omp parallel for num_threads(num_threads)
        for (size_t block = 0; block < num_blocks; ++block)
        {
            const size_t begin = block * block_size;
            const size_t end = begin + std::min(block_size, out.size() - begin);
            for (size_t j = 0; j < in.size(); ++j)
            {
                const auto lo = lo_nib(coeff[j]);
                const auto hi = hi_nib(coeff[j]);
                size_t i = begin;
                for (; end - i >= 64; i += 64)
                {
                    auto first = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(out.data() + i));
                    auto second = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(out.data() + i + 32));
                    const auto input_first = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in[j].data() + i));
                    const auto input_second = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in[j].data() + i + 32));
                    fma_avx2(first, input_first, lo, hi);
                    fma_avx2(second, input_second, lo, hi);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out.data() + i), first);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out.data() + i + 32), second);
                }
                for (; end - i >= 32; i += 32)
                {
                    auto value = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(out.data() + i));
                    const auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in[j].data() + i));
                    fma_avx2(value, input, lo, hi);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(out.data() + i), value);
                }
                for (; i < end; ++i)
                    out[i] ^= mult(in[j][i], coeff[j]);
            }
        }
    }

    static inline constexpr uint8_t reduce16(uint16_t poly)
    {
        for (int bit = 15; bit >= 8; --bit)
        {
            if (poly & (1 << bit))
            {
                poly ^= (0x11D << (bit - 8));
            }
        }
        return static_cast<uint8_t>(poly);
    }
    static inline uint8_t dot_avx2(std::span<uint8_t const> const a, std::span<uint8_t const> const b)
    {
        assert(a.size() == b.size());
        __m128i vaccum = _mm_setzero_si128();
        size_t i = 0;
        for (; a.size() - i >= 4; i += 4)
        {
            // Pack into the low 64 bits in opposite orders. The convolution's
            // coefficient at bits 48..63 is the XOR of four polynomial products.
            const __m128i va = _mm_set_epi16(0, 0, 0, 0, a[i + 3], a[i + 2], a[i + 1], a[i]);
            const __m128i vb = _mm_set_epi16(0, 0, 0, 0, b[i], b[i + 1], b[i + 2], b[i + 3]);
            const __m128i product = _mm_clmulepi64_si128(va, vb, 0x00);
            vaccum = _mm_xor_si128(vaccum, product);
        }
        uint8_t res = GF256::reduce16(static_cast<uint16_t>(_mm_extract_epi16(vaccum, 3)));
        for (; i < a.size(); i++)
        {
            res ^= GF256::mult(a[i], b[i]);
        }
        return res;
    }
};
