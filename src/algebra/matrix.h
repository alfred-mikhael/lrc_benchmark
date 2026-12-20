#pragma once
#include "gf256.h"
#include <algorithm>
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

    static void scale_row(std::span<uint8_t> row, uint8_t factor)
    {
        for (auto &value : row)
            value = GF256::mult(value, factor);
    }

    static void add_scaled_row(std::span<uint8_t> destination,
                               std::span<const uint8_t> source, uint8_t factor)
    {
        assert(destination.size() == source.size());
        for (size_t i = 0; i < destination.size(); ++i)
            destination[i] ^= GF256::mult(source[i], factor);
    }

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

    /// Return an n by n identity matrix.
    [[nodiscard]] static MatrixGF256 identity(size_t n)
    {
        MatrixGF256 result(n);
        for (size_t i = 0; i < n; ++i)
            result(i, i) = 1;
        return result;
    }

    /// Return [this | rhs] without modifying either matrix. Row counts must match.
    [[nodiscard]] MatrixGF256 augment(const MatrixGF256 &rhs) const
    {
        assert(row_count == rhs.row_count);
        MatrixGF256 result(row_count, column_count + rhs.column_count);
        for (size_t i = 0; i < row_count; ++i)
        {
            auto destination = result.data.get() + i * result.column_count;
            auto next = std::ranges::copy(get_row(i), destination).out;
            std::ranges::copy(rhs.get_row(i), next);
        }
        return result;
    }

    /// Append a single column with one entry per row, returning a new matrix.
    [[nodiscard]] MatrixGF256 augment(std::span<const uint8_t> rhs) const
    {
        assert(row_count == rhs.size());
        MatrixGF256 result(row_count, column_count + 1);
        for (size_t i = 0; i < row_count; ++i)
        {
            std::ranges::copy(get_row(i), &result(i, 0));
            result(i, column_count) = rhs[i];
        }
        return result;
    }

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

    std::span<uint8_t> get_row(size_t row)
    {
        return {data.get() + row * column_count, column_count};
    }

    std::span<uint8_t const> get_row(size_t row) const
    {
        return {data.get() + row * column_count, column_count};
    }

private:
    template<typename AugmentedRow>
    size_t row_reduce_impl(size_t pivot_columns, AugmentedRow augmented_row)
    {
        size_t rank = 0;
        for (size_t col = 0; col < pivot_columns && rank < row_count; ++col)
        {
            size_t pivot = rank;
            while (pivot < row_count && (*this)(pivot, col) == 0)
                ++pivot;
            if (pivot == row_count)
                continue;

            if (pivot != rank)
            {
                std::ranges::swap_ranges(get_row(rank), get_row(pivot));
                std::ranges::swap_ranges(augmented_row(rank), augmented_row(pivot));
            }
            const auto scale = GF256::inv((*this)(rank, col));
            scale_row(get_row(rank), scale);
            scale_row(augmented_row(rank), scale);
            for (size_t row = 0; row < row_count; ++row)
            {
                const auto factor = (*this)(row, col);
                if (row == rank || factor == 0)
                    continue;
                add_scaled_row(get_row(row), get_row(rank), factor);
                add_scaled_row(augmented_row(row), augmented_row(rank), factor);
            }
            ++rank;
        }
        return rank;
    }

public:
    /// Reduce this matrix in place to reduced row echelon form and return
    /// its rank. All zero rows follow the pivot rows.
    [[nodiscard]] size_t row_reduce()
    {
        return row_reduce_impl(column_count, [](size_t) { return std::span<uint8_t>{}; });
    }

    /// Reduce base in place and apply the same operations to augmented.
    /// The matrices must be distinct and have equal row counts. Return the
    /// rank of base. Only columns of base participate in pivot selection.
    [[nodiscard]] static size_t row_reduce(MatrixGF256 &base, MatrixGF256 &augmented)
    {
        assert(&base != &augmented && base.row_count == augmented.row_count);
        return base.row_reduce_impl(base.column_count, [&augmented](size_t row) {
            return augmented.get_row(row);
        });
    }

    /// Reduce base in place and transform a separate right-hand side with
    /// one element per row. Return the rank of base, ignoring the extra column.
    [[nodiscard]] static size_t row_reduce(MatrixGF256 &base, std::span<uint8_t> augmented)
    {
        assert(base.row_count == augmented.size());
        return base.row_reduce_impl(base.column_count, [augmented](size_t row) {
            return augmented.subspan(row, 1);
        });
    }

    // Compatibility for callers that still store augmented columns inline.
    [[nodiscard]] bool row_reduce(size_t pivot_columns)
    {
        assert(pivot_columns <= column_count);
        return row_reduce_impl(pivot_columns, [](size_t) { return std::span<uint8_t>{}; }) == pivot_columns;
    }

    // assumes that the matrix is invertible.
    MatrixGF256 inv() const
    {
        assert(row_count == column_count);
        // Reduce [this | identity] to [identity | inverse].
        MatrixGF256 work(row_count, 2 * column_count);
        for (size_t i = 0; i < column_count; i++)
        {
            for (size_t j = 0; j < row_count; j++)
            {
                work(i, j) = (*this)(i, j);
            }
        }
        for (size_t i = 0; i < row_count; i++)
        {
            work(i, column_count + i) = 1;
        }
        [[maybe_unused]] const bool reduced = work.row_reduce(column_count);
        assert(reduced && "Expected pivot_row < num_rows() for an invertible matrix");
        MatrixGF256 ret(row_count);
        for (size_t i = 0; i < row_count; ++i)
            for (size_t j = 0; j < column_count; ++j)
                ret(i, j) = work(i, column_count + j);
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
