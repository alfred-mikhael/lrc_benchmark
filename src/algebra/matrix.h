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
    size_t num_rows;
    size_t num_cols;
    const Matrix::storage_order data_layout;
    std::unique_ptr<T[]> data;

public:
    constexpr Matrix(size_t num_rows, size_t num_cols, storage_order layout = storage_order::row_major)
        : num_rows(num_rows), num_cols(num_cols), data_layout(layout),
          data(std::make_unique<T[]>(num_rows * num_cols)) {};

    constexpr Matrix(size_t n, storage_order layout = storage_order::row_major)
        : num_rows(n), num_cols(n), data_layout(layout), data(std::make_unique<T[]>(n * n)) {};

    T const &operator()(size_t i, size_t j) const
    {
        switch (data_layout)
        {
        case storage_order::row_major:
            return data[i * num_cols + j];
        case storage_order::column_major:
            return data[j * num_rows + i];
        default:
            return data[i * num_cols + j];
        }
    }

    T &operator()(size_t i, size_t j)
    {
        return const_cast<T &>(std::as_const(*this)(i, j));
    }

    /// @brief Multiply this matrix by `other` transpose on the right, in place.
    /// @param other the matrix whose transpose will be left-multiplied by this matrix.
    /// @pre other is distinct from this and is num_cols by num_cols.
    void mult_transpose_ip(Matrix<T> const &other)
    {
        assert(other.num_cols == num_cols);
        assert(other.num_rows == num_cols);
        assert(this != &other);
        std::unique_ptr<T[]> scratch = std::make_unique<T[]>(num_cols);
        for (size_t i = 0; i < num_rows; i++)
        {
            for (size_t j = 0; j < other.num_rows; j++)
            {
                for (size_t k = 0; k < num_cols; k++)
                {
                    scratch[j] += (*this)(i, k) * other(j, k);
                }
            }
            // Move data from scratch into the i-th row of this and reset
            for (size_t j = 0; j < num_cols; j++)
            {
                (*this)(i, j) = scratch[j];
                scratch[j] = T{};
            }
        }
    }
    /// @brief Multiplies (this) * (other.transpose) into out
    /// @param other
    /// @param out
    /// @pre Inputs have equal column counts; out is num_rows by other.num_rows
    /// and is distinct from both inputs.
    void mult_transpose_ext(Matrix<T> const &other, Matrix<T> &out)
    {
        assert(other.num_cols == num_cols);
        assert(out.num_rows == num_rows);
        assert(out.num_cols == other.num_rows);
        assert(&out != this && &out != &other);
        for (size_t i = 0; i < num_rows; i++)
        {
            for (size_t j = 0; j < other.num_rows; j++)
            {
                out(i, j) = T{};
                for (size_t k = 0; k < num_cols; k++)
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
    size_t num_rows;
    size_t num_cols;
    std::unique_ptr<uint8_t[]> data;

    uint8_t row_product(size_t i, MatrixGF256 const &other, size_t j) const
    {
        uint8_t result = 0;
        for (size_t k = 0; k < num_cols; ++k)
            result ^= GF256::mult((*this)(i, k), other(j, k));
        return result;
    }

public:
    constexpr MatrixGF256(size_t num_rows, size_t num_cols)
        : num_rows(num_rows), num_cols(num_cols),
          data(std::make_unique<uint8_t[]>(num_rows * num_cols)) {}

    constexpr explicit MatrixGF256(size_t n)
        : MatrixGF256(n, n) {}

    uint8_t const &operator()(size_t i, size_t j) const
    {
        return data[i * num_cols + j];
    }

    uint8_t &operator()(size_t i, size_t j)
    {
        return const_cast<uint8_t &>(std::as_const(*this)(i, j));
    }

    /// Same dimension and non-aliasing requirements as Matrix::mult_transpose_ip.
    void mult_transpose_ip(MatrixGF256 const &other)
    {
        assert(other.num_cols == num_cols);
        assert(other.num_rows == num_cols);
        assert(this != &other);
        auto scratch = std::make_unique<uint8_t[]>(num_cols);
        for (size_t i = 0; i < num_rows; ++i)
        {
            for (size_t j = 0; j < other.num_rows; ++j)
                scratch[j] = row_product(i, other, j);
            for (size_t j = 0; j < num_cols; ++j)
                (*this)(i, j) = scratch[j];
        }
    }

    /// Same dimension and non-aliasing requirements as Matrix::mult_transpose_ext.
    void mult_transpose_ext(MatrixGF256 const &other, MatrixGF256 &out)
    {
        assert(other.num_cols == num_cols);
        assert(out.num_rows == num_rows);
        assert(out.num_cols == other.num_rows);
        assert(&out != this && &out != &other);
        for (size_t i = 0; i < num_rows; ++i)
            for (size_t j = 0; j < other.num_rows; ++j)
                out(i, j) = row_product(i, other, j);
    }

    std::span<uint8_t const> get_row(size_t row) const
    {
        return {data.get() + row * num_cols, num_cols};
    }

    // assumes that the matrix is invertible.
    MatrixGF256 inv() const
    {
        assert(num_rows == num_cols);
        // copy data into `work`
        MatrixGF256 work(num_cols);
        for (size_t i = 0; i < num_cols; i++)
        {
            for (size_t j = 0; j < num_rows; j++)
            {
                work(i, j) = (*this)(i, j);
            }
        }
        auto ret = MatrixGF256(num_rows);
        // init `ret` to identity
        for (size_t i = 0; i < num_rows; i++)
        {
            ret(i, i) = 1;
        }

        for (size_t col = 0; col < num_rows; col++)
        {
            // find pivot
            size_t pivot_row = col;
            while (work(pivot_row, col) == 0)
            {
                pivot_row++;
                assert(pivot_row < num_rows);
            }
            // swap rows
            for (size_t i = 0; i < num_cols; i++)
            {
                std::swap(work(pivot_row, i), work(col, i));
                std::swap(ret(pivot_row, i), ret(col, i));
            }
            // normalize pivot
            auto factor = GF256::inv(work(col, col));
            for (size_t i = 0; i < num_cols; i++)
            {
                work(col, i) = GF256::mult(work(col, i), factor);
                ret(col, i) = GF256::mult(ret(col, i), factor);
            }
            // use pivot to eliminate the column in every row
            for (size_t row = 0; row < num_rows; row++)
            {
                factor = work(row, col);
                if (row == col || factor == 0)
                    continue;
                for (size_t i = 0; i < num_cols; i++)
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
    size_t num_rows;
    size_t num_cols;
    std::unique_ptr<uint8_t[]> data;

public:
    MatrixGF2(size_t num_rows, size_t num_cols) : num_rows(num_rows), num_cols(num_cols) {};
    uint8_t const &operator()(size_t i, size_t j) const
    {
        return data[i * num_cols + j];
    }

    uint8_t &operator()(size_t i, size_t j)
    {
        return const_cast<uint8_t &>(std::as_const(*this)(i, j));
    }
};