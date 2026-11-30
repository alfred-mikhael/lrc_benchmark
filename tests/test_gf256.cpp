#include "src/algebra/gf256.h"
#include <gtest/gtest.h>

namespace
{
    // Polynomial multiplication modulo x^8 + x^4 + x^3 + x^2 + 1,
    // independent of the production logarithm/exponent tables.
    uint8_t polynomial_product(uint8_t a, uint8_t b)
    {
        unsigned multiplicand = a;
        unsigned result = 0;
        for (; b != 0; b >>= 1)
        {
            if (b & 1)
                result ^= multiplicand;
            multiplicand <<= 1;
            if (multiplicand & 0x100)
                multiplicand ^= 0x11d;
        }
        return static_cast<uint8_t>(result);
    }
}

TEST(GF256Test, MultiplicationMatchesPolynomialReferenceForEveryPair)
{
    for (unsigned a = 0; a < 256; ++a)
        for (unsigned b = 0; b < 256; ++b)
            ASSERT_EQ(GF256::mult(a, b), polynomial_product(a, b))
                << "a=" << a << ", b=" << b;
}

TEST(GF256Test, DivisionReversesReferenceMultiplicationForEveryNonzeroDivisor)
{
    for (unsigned quotient = 0; quotient < 256; ++quotient)
        for (unsigned divisor = 1; divisor < 256; ++divisor)
            ASSERT_EQ(GF256::div(polynomial_product(quotient, divisor), divisor), quotient)
                << "quotient=" << quotient << ", divisor=" << divisor;
}

TEST(GF256Test, DivisionByZeroFails)
{
    EXPECT_DEATH(GF256::div(0, 0), "Assertion");
    EXPECT_DEATH(GF256::div(1, 0), "Assertion");
}

TEST(GF256Test, InverseMultipliesToOneUsingPolynomialReferenceForEveryNonzeroElement)
{
    for (unsigned value = 1; value < 256; ++value)
    {
        SCOPED_TRACE(value);
        const auto inverse = GF256::inv(value);
        ASSERT_NE(inverse, 0);
        EXPECT_EQ(polynomial_product(value, inverse), 1);
        EXPECT_EQ(polynomial_product(inverse, value), 1);
    }
}

TEST(GF256Test, InverseOfInverseReturnsEveryNonzeroElement)
{
    for (unsigned value = 1; value < 256; ++value)
    {
        SCOPED_TRACE(value);
        const auto inverse = GF256::inv(value);
        ASSERT_NE(inverse, 0);
        EXPECT_EQ(GF256::inv(inverse), value);
    }
}

TEST(GF256Test, InverseOfOneIsOne)
{
    EXPECT_EQ(GF256::inv(1), 1);
}

#ifndef NDEBUG
TEST(GF256Test, InverseOfZeroAsserts)
{
    EXPECT_DEATH(GF256::inv(0), "Assertion");
}
#endif
