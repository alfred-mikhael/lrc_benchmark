#pragma once
#include "gf256.h"
#include <cassert>
#include <memory>
#include <utility>
#include <immintrin.h>

template <typename T>
class Matrix
{
public:
    enum class storage_order : uint8_t
    {
        row_major,
        column_major
    };

private:
    size_t row_count;
    size_t column_count;
    const Matrix::storage_order data_layout;
    std::unique_ptr<T[]> data;

public:
    constexpr Matrix(size_t row_count, size_t column_count, storage_order layout = storage_order::row_major)
        : row_count(row_count), column_count(column_count), data_layout(layout),
          data(std::make_unique<T[]>(row_count * column_count)) {};

    constexpr Matrix(size_t n, storage_order layout = storage_order::row_major)
        : row_count(n), column_count(n), data_layout(layout), data(std::make_unique<T[]>(n * n)) {};

    [[nodiscard]] constexpr size_t num_rows() const noexcept { return row_count; }

    [[nodiscard]] constexpr size_t num_cols() const noexcept { return column_count; }

    T const &operator()(size_t i, size_t j) const
    {
        switch (data_layout)
        {
        case storage_order::row_major:
            return data[i * column_count + j];
        case storage_order::column_major:
            return data[j * row_count + i];
        default:
            return data[i * column_count + j];
        }
    }

    T &operator()(size_t i, size_t j)
    {
        return const_cast<T &>(std::as_const(*this)(i, j));
    }

    /// @brief Multiply this matrix by `other` transpose on the right, in place.
    /// @param other the matrix whose transpose will be left-multiplied by this matrix.
    /// @pre other is distinct from this and is column_count by column_count.
    void mult_transpose_ip(Matrix<T> const &other)
    {
        assert(other.column_count == column_count);
        assert(other.row_count == column_count);
        assert(this != &other);
        std::unique_ptr<T[]> scratch = std::make_unique<T[]>(column_count);
        for (size_t i = 0; i < row_count; i++)
        {
            for (size_t j = 0; j < other.row_count; j++)
            {
                for (size_t k = 0; k < column_count; k++)
                {
                    scratch[j] += (*this)(i, k) * other(j, k);
                }
            }
            // Move data from scratch into the i-th row of this and reset
            for (size_t j = 0; j < column_count; j++)
            {
                (*this)(i, j) = scratch[j];
                scratch[j] = T{};
            }
        }
    }
    /// @brief Multiplies (this) * (other.transpose) into out
    /// @param other
    /// @param out
    /// @pre Inputs have equal column counts; out is row_count by other.row_count
    /// and is distinct from both inputs.
    void mult_transpose_ext(Matrix<T> const &other, Matrix<T> &out)
    {
        assert(other.column_count == column_count);
        assert(out.row_count == row_count);
        assert(out.column_count == other.row_count);
        assert(&out != this && &out != &other);
        for (size_t i = 0; i < row_count; i++)
        {
            for (size_t j = 0; j < other.row_count; j++)
            {
                out(i, j) = T{};
                for (size_t k = 0; k < column_count; k++)
                {
                    out(i, j) += (*this)(i, k) * other(j, k);
                }
            }
        }
    }
};

/// A row-major byte matrix with arithmetic over GF(256).
class MatrixGF256
{
private:
    size_t row_count;
    size_t column_count;
    std::unique_ptr<uint8_t[]> data;

    uint8_t row_product(size_t i, MatrixGF256 const &other, size_t j) const
    {
        uint8_t result = 0;
        for (size_t k = 0; k < column_count; ++k)
            result ^= GF256::mult((*this)(i, k), other(j, k));
        return result;
    }

public:
    constexpr MatrixGF256(size_t row_count, size_t column_count)
        : row_count(row_count), column_count(column_count),
          data(std::make_unique<uint8_t[]>(row_count * column_count)) {}

    constexpr explicit MatrixGF256(size_t n)
        : MatrixGF256(n, n) {}

    [[nodiscard]] constexpr size_t num_rows() const noexcept { return row_count; }

    [[nodiscard]] constexpr size_t num_cols() const noexcept { return column_count; }

    uint8_t const &operator()(size_t i, size_t j) const
    {
        return data[i * column_count + j];
    }

    uint8_t &operator()(size_t i, size_t j)
    {
        return const_cast<uint8_t &>(std::as_const(*this)(i, j));
    }

    /// Same dimension and non-aliasing requirements as Matrix::mult_transpose_ip.
    void mult_transpose_ip(MatrixGF256 const &other)
    {
        assert(other.column_count == column_count);
        assert(other.row_count == column_count);
        assert(this != &other);
        auto scratch = std::make_unique<uint8_t[]>(column_count);
        for (size_t i = 0; i < row_count; ++i)
        {
            for (size_t j = 0; j < other.row_count; ++j)
                scratch[j] = row_product(i, other, j);
            for (size_t j = 0; j < column_count; ++j)
                (*this)(i, j) = scratch[j];
        }
    }

    /// Same dimension and non-aliasing requirements as Matrix::mult_transpose_ext.
    void mult_transpose_ext(MatrixGF256 const &other, MatrixGF256 &out)
    {
        assert(other.column_count == column_count);
        assert(out.row_count == row_count);
        assert(out.column_count == other.row_count);
        assert(&out != this && &out != &other);
        for (size_t i = 0; i < row_count; ++i)
            for (size_t j = 0; j < other.row_count; ++j)
                out(i, j) = row_product(i, other, j);
    }

    std::span<uint8_t const> get_row(size_t row) const
    {
        return {data.get() + row * column_count, column_count};
    }

    // assumes that the matrix is invertible.
    MatrixGF256 inv() const
    {
        assert(row_count == column_count);
        // copy data into `work`
        MatrixGF256 work(column_count);
        for (size_t i = 0; i < column_count; i++)
        {
            for (size_t j = 0; j < row_count; j++)
            {
                work(i, j) = (*this)(i, j);
            }
        }
        auto ret = MatrixGF256(row_count);
        // init `ret` to identity
        for (size_t i = 0; i < row_count; i++)
        {
            ret(i, i) = 1;
        }

        for (size_t col = 0; col < row_count; col++)
        {
            // find pivot
            size_t pivot_row = col;
            while (work(pivot_row, col) == 0)
            {
                pivot_row++;
                assert(pivot_row < num_rows());
            }
            // swap rows
            for (size_t i = 0; i < column_count; i++)
            {
                std::swap(work(pivot_row, i), work(col, i));
                std::swap(ret(pivot_row, i), ret(col, i));
            }
            // normalize pivot
            auto factor = GF256::inv(work(col, col));
            for (size_t i = 0; i < column_count; i++)
            {
                work(col, i) = GF256::mult(work(col, i), factor);
                ret(col, i) = GF256::mult(ret(col, i), factor);
            }
            // use pivot to eliminate the column in every row
            for (size_t row = 0; row < row_count; row++)
            {
                factor = work(row, col);
                if (row == col || factor == 0)
                    continue;
                for (size_t i = 0; i < column_count; i++)
                {
                    work(row, i) ^= GF256::mult(factor, work(col, i));
                    ret(row, i) ^= GF256::mult(factor, ret(col, i));
                }
            }
        }
        return ret;
    }
};

class MatrixGF2
{
private:
    size_t row_count;
    size_t column_count;
    std::unique_ptr<uint8_t[]> data;

public:
    MatrixGF2(size_t row_count, size_t column_count)
        : row_count(row_count), column_count(column_count), data(std::make_unique<uint8_t[]>(row_count * column_count)) {};
    [[nodiscard]] constexpr size_t num_rows() const noexcept { return row_count; }

    [[nodiscard]] constexpr size_t num_cols() const noexcept { return column_count; }

    uint8_t const &operator()(size_t i, size_t j) const
    {
        return data[i * column_count + j];
    }

    uint8_t &operator()(size_t i, size_t j)
    {
        return const_cast<uint8_t &>(std::as_const(*this)(i, j));
    }
};
