#pragma once

#include "src/codes/erasure_code.h"
#include "src/algebra/matrix.h"

class LinearCode : public virtual ErasureCode
{
protected:
    // The concrete code initializes the shared ErasureCode base. Fill in the
    // parity rows after construction. The data rows are already identity.
    LinearCode();
    MatrixGF256 generator;

    [[nodiscard]] bool valid_partial_inputs(
        std::span<const std::span<const uint8_t>> inputs,
        std::span<const uint8_t> coefficients, size_t bytes) const;

public:
    // Each row describes one shard in encoding order. Each column corresponds
    // to a data shard. The returned matrix belongs to the code.
    [[nodiscard]] virtual const MatrixGF256 &generator_matrix() const { return generator; }

    // Supply distinct helpers excluding the target. Coefficient i multiplies
    // helpers[i] in the code's field. Their weighted sum reconstructs the
    // target. Return an empty vector if reconstruction is impossible.
    [[nodiscard]] virtual std::vector<uint8_t> reconstruction_coefficients(
        ShardId target, std::span<const ShardId> helpers) const;

    // Compute coefficients once for the full helper list, then pass each
    // subset of buffers with its corresponding coefficients in the same order.
    // Output must be zeroed, disjoint from the inputs and the same padded
    // size as each input. XOR the results of disjoint subsets to reconstruct
    // the target. An empty subset contributes zero.
    [[nodiscard]] virtual decode_status partial_decode(
        std::span<const std::span<const uint8_t>> inputs,
        std::span<const uint8_t> coefficients,
        std::span<uint8_t> output) const;
};
