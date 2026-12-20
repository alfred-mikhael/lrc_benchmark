#include "src/algebra/matrix.h"
#include <gtest/gtest.h>
#include <type_traits>

namespace
{
    TEST(MatrixGF256Test, ReductionSkipsDependentColumnsAndMovesZeroRowsLast)
    {
        MatrixGF256 base(3, 4);
        base(0, 3) = 2;
        base(2, 1) = base(2, 2) = 1;
        base(2, 3) = 2;
        EXPECT_EQ(base.row_reduce(), 2u);
        const uint8_t expected[][4] = {{0, 1, 1, 0}, {0, 0, 0, 1}, {0, 0, 0, 0}};
        for (size_t i = 0; i < 3; ++i)
            EXPECT_TRUE(std::ranges::equal(base.get_row(i), expected[i]));
        EXPECT_EQ(MatrixGF256(0, 2).row_reduce(), 0u);
        EXPECT_EQ(MatrixGF256(2, 0).row_reduce(), 0u);
    }

    TEST(MatrixGF256Test, ReductionUsesOnlyBasePivotsForBothAugmentedLayouts)
    {
        MatrixGF256 base(3, 2);
        base(1, 1) = 2;
        base(2, 1) = 1;
        auto transform = MatrixGF256::identity(3);
        EXPECT_EQ(MatrixGF256::row_reduce(base, transform), 1u);
        EXPECT_EQ(transform(0, 1), GF256::inv(2));
        EXPECT_EQ(transform(1, 0), 1);
        EXPECT_EQ(transform(2, 1), GF256::inv(2));
        EXPECT_EQ(transform(2, 2), 1);

        MatrixGF256 other(3, 2);
        other(1, 1) = 2;
        other(2, 1) = 1;
        uint8_t rhs[] = {9, 6, 3};
        EXPECT_EQ(MatrixGF256::row_reduce(other, rhs), 1u);
        EXPECT_EQ(rhs[0], 3);
        EXPECT_EQ(rhs[1], 9);
        EXPECT_EQ(rhs[2], 0);
    }

    TEST(MatrixGF256Test, AugmentCopiesMatrixAndColumn)
    {
        auto base = MatrixGF256::identity(2);
        const uint8_t column[] = {3, 7};
        const auto left = base.augment(column);
        const auto joined = left.augment(base);
        base(0, 0) = 0;
        ASSERT_EQ(joined.num_rows(), 2u);
        ASSERT_EQ(joined.num_cols(), 5u);
        const uint8_t expected[][5] = {{1, 0, 3, 1, 0}, {0, 1, 7, 0, 1}};
        for (size_t i = 0; i < 2; ++i)
            EXPECT_TRUE(std::ranges::equal(joined.get_row(i), expected[i]));
    }

    template <typename M>
    class MatrixTest : public ::testing::Test
    {
    };
    using MatrixTypes = ::testing::Types<Matrix<int>, MatrixGF256>;
    TYPED_TEST_SUITE(MatrixTest, MatrixTypes);

    template <typename M>
    void fill_left(M &matrix)
    {
        const int values[2][3] = {{128, 1, 2}, {255, 3, 4}};
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j)
                matrix(i, j) = values[i][j];
    }

    template <typename M>
    void expect_product(M const &matrix, size_t columns)
    {
        const int ordinary[2][4] = {{256, 3, 8, 131}, {510, 9, 16, 262}};
        const int field[2][4] = {{29, 3, 8, 131}, {227, 5, 16, 248}};
        auto const &expected = std::is_same_v<M, MatrixGF256> ? field : ordinary;
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < columns; ++j)
                EXPECT_EQ(matrix(i, j), expected[i][j]) << "row=" << i << ", col=" << j;
    }

    TYPED_TEST(MatrixTest, ConstructorsZeroInitializeAndAccessReturnsStoredReferences)
    {
        TypeParam rectangular(2, 3), square(3);
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j)
                EXPECT_EQ(rectangular(i, j), 0);
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j)
                EXPECT_EQ(square(i, j), 0);
        auto &element = rectangular(1, 2);
        element = 42;
        EXPECT_EQ(std::as_const(rectangular)(1, 2), 42);
        EXPECT_EQ(&std::as_const(rectangular)(1, 2), &element);
        EXPECT_EQ(&rectangular(1, 0), &rectangular(0, 0) + 3);
    }

    TYPED_TEST(MatrixTest, RectangularProductOverwritesOutputOnEveryCall)
    {
        TypeParam a(2, 3), b(4, 3), out(2, 4);
        fill_left(a);
        for (size_t j = 0; j < 3; ++j)
        {
            b(j, j) = j + 2;
            b(3, j) = 1;
        }
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 4; ++j)
                out(i, j) = 99;
        a.mult_transpose_ext(b, out);
        expect_product(out, 4);
        a.mult_transpose_ext(b, out);
        expect_product(out, 4);
        EXPECT_EQ(a(0, 0), 128);
        EXPECT_EQ(b(3, 2), 1);
    }

    TYPED_TEST(MatrixTest, InPlaceProductPreservesEachInputRowUntilComplete)
    {
        TypeParam a(2, 3), b(3);
        fill_left(a);
        // Each output depends on a different input column, detecting early writes.
        b(0, 2) = 1;
        b(1, 0) = 1;
        b(2, 1) = 1;
        a.mult_transpose_ip(b);
        const int expected[2][3] = {{2, 128, 1}, {4, 255, 3}};
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j)
                EXPECT_EQ(a(i, j), expected[i][j]);
    }

    TYPED_TEST(MatrixTest, InPlaceProductUsesExpectedArithmetic)
    {
        TypeParam a(2, 3), b(3);
        fill_left(a);
        for (size_t j = 0; j < 3; ++j)
            b(j, j) = j + 2;
        a.mult_transpose_ip(b);
        expect_product(a, 3);
    }

    TYPED_TEST(MatrixTest, EmptyInnerDimensionProducesZeros)
    {
        TypeParam a(2, 0), b(3, 0), out(2, 3), square(0);
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j)
                out(i, j) = 99;
        a.mult_transpose_ext(b, out);
        for (size_t i = 0; i < 2; ++i)
            for (size_t j = 0; j < 3; ++j)
                EXPECT_EQ(out(i, j), 0);
        a.mult_transpose_ip(square);
        TypeParam no_rows(0, 3), rhs(3), empty_output(0, 3);
        no_rows.mult_transpose_ext(rhs, empty_output);
        no_rows.mult_transpose_ip(rhs);
    }

#ifndef NDEBUG
    TYPED_TEST(MatrixTest, RejectsInvalidDimensionsAndAliasing)
    {
        TypeParam a(2, 3), wrong_columns(4, 2), b(4, 3), out(2, 4);
        TypeParam wrong_rows(3, 4), wrong_width(2, 3), square(3);
        EXPECT_DEATH(a.mult_transpose_ext(wrong_columns, out), "Assertion");
        EXPECT_DEATH(a.mult_transpose_ext(b, wrong_rows), "Assertion");
        EXPECT_DEATH(a.mult_transpose_ext(b, wrong_width), "Assertion");
        EXPECT_DEATH(a.mult_transpose_ip(wrong_columns), "Assertion");
        EXPECT_DEATH(a.mult_transpose_ip(b), "Assertion");
        EXPECT_DEATH(square.mult_transpose_ip(square), "Assertion");
        EXPECT_DEATH(a.mult_transpose_ext(square, a), "Assertion");
        TypeParam other(3);
        EXPECT_DEATH(square.mult_transpose_ext(other, other), "Assertion");
    }
#endif

    TEST(MatrixLayoutTest, ProductsSupportEveryCombinationOfStorageOrders)
    {
        using M = Matrix<int>;
        const auto layouts = {M::storage_order::row_major, M::storage_order::column_major};
        for (auto left_layout : layouts)
            for (auto right_layout : layouts)
                for (auto output_layout : layouts)
                {
                    M a(2, 3, left_layout), b(4, 3, right_layout), out(2, 4, output_layout);
                    fill_left(a);
                    for (size_t j = 0; j < 3; ++j)
                    {
                        b(j, j) = j + 2;
                        b(3, j) = 1;
                    }
                    a.mult_transpose_ext(b, out);
                    expect_product(out, 4);
                    M square(3, right_layout);
                    for (size_t j = 0; j < 3; ++j)
                        square(j, j) = j + 2;
                    a.mult_transpose_ip(square);
                    expect_product(a, 3);
                }
    }

    TEST(MatrixLayoutTest, ColumnMajorAccessUsesColumnStride)
    {
        Matrix<int> matrix(2, 3, Matrix<int>::storage_order::column_major);
        EXPECT_EQ(&matrix(1, 0), &matrix(0, 0) + 1);
        EXPECT_EQ(&matrix(0, 1), &matrix(0, 0) + 2);
        matrix(1, 2) = 17;
        EXPECT_EQ(std::as_const(matrix)(1, 2), 17);
    }

    void expect_inverse_products(MatrixGF256 const &matrix, MatrixGF256 const &inverse, size_t n)
    {
        // Compute ordinary matrix products directly: the public multiply API
        // transposes its right operand, which would check a different property.
        for (size_t row = 0; row < n; ++row)
            for (size_t col = 0; col < n; ++col)
            {
                uint8_t left = 0, right = 0;
                for (size_t k = 0; k < n; ++k)
                {
                    left ^= GF256::mult(matrix(row, k), inverse(k, col));
                    right ^= GF256::mult(inverse(row, k), matrix(k, col));
                }
                ASSERT_EQ(left, row == col) << "row=" << row << ", col=" << col;
                ASSERT_EQ(right, row == col) << "row=" << row << ", col=" << col;
            }
    }

    TEST(MatrixInverseTest, IdentityIsItsOwnInverse)
    {
        MatrixGF256 matrix(4);
        for (size_t i = 0; i < 4; ++i)
            matrix(i, i) = 1;
        const auto inverse = std::as_const(matrix).inv();
        for (size_t i = 0; i < 4; ++i)
            for (size_t j = 0; j < 4; ++j)
                EXPECT_EQ(inverse(i, j), i == j);
    }

    TEST(MatrixInverseTest, EveryNonzeroScalarHasAnInverse)
    {
        for (unsigned value = 1; value < 256; ++value)
        {
            SCOPED_TRACE(value);
            MatrixGF256 matrix(1);
            matrix(0, 0) = value;
            const auto inverse = matrix.inv();
            ASSERT_EQ(GF256::mult(value, inverse(0, 0)), 1);
            EXPECT_EQ(matrix(0, 0), value);
        }
    }

    TEST(MatrixInverseTest, KnownInverseUpdatesPreviouslyProcessedColumns)
    {
        MatrixGF256 matrix(2);
        matrix(0, 0) = matrix(0, 1) = matrix(1, 0) = 1;
        const auto inverse = matrix.inv();
        EXPECT_EQ(inverse(0, 0), 0);
        EXPECT_EQ(inverse(0, 1), 1);
        EXPECT_EQ(inverse(1, 0), 1);
        EXPECT_EQ(inverse(1, 1), 1);
        expect_inverse_products(matrix, inverse, 2);
    }

    TEST(MatrixInverseTest, SwapsRowsForInitialAndLaterZeroPivots)
    {
        const uint8_t examples[][3][3] = {
            {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}},
            {{1, 1, 0}, {1, 1, 1}, {0, 1, 1}},
        };
        for (auto const &values : examples)
        {
            MatrixGF256 matrix(3);
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j)
                    matrix(i, j) = values[i][j];
            const auto inverse = matrix.inv();
            expect_inverse_products(matrix, inverse, 3);
        }
    }

    TEST(MatrixInverseTest, CauchySubmatricesHaveTwoSidedInversesAndPreserveInput)
    {
        for (size_t n : {2, 3, 8, 16})
        {
            SCOPED_TRACE(n);
            MatrixGF256 matrix(n);
            // Distinct, disjoint field elements give invertible Cauchy matrices.
            // Use nonconsecutive data columns as a decoding submatrix would.
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    matrix(i, j) = GF256::div(1, (128 + i) ^ (2 * j));
            const auto inverse = std::as_const(matrix).inv();
            expect_inverse_products(matrix, inverse, n);
            for (size_t i = 0; i < n; ++i)
                for (size_t j = 0; j < n; ++j)
                    EXPECT_EQ(matrix(i, j), GF256::div(1, (128 + i) ^ (2 * j)));
        }
    }

#ifndef NDEBUG
    TEST(MatrixInverseTest, RejectsSingularMatrices)
    {
        MatrixGF256 zero(2);
        EXPECT_DEATH(zero.inv(), "Cannot invert a singular matrix");

        MatrixGF256 duplicate_rows(2);
        duplicate_rows(0, 0) = duplicate_rows(1, 0) = 1;
        duplicate_rows(0, 1) = duplicate_rows(1, 1) = 2;
        EXPECT_DEATH(duplicate_rows.inv(), "Cannot invert a singular matrix");
    }

    TEST(MatrixInverseTest, RejectsNonsquareMatrices)
    {
        MatrixGF256 matrix(2, 3);
        EXPECT_DEATH(matrix.inv(), "Assertion");
    }
#endif
}
