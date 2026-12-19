#pragma once

#include "src/codes/erasure_code.h"
#include "src/algebra/matrix.h"

class LinearCode : public ErasureCode
{
protected:
    using ErasureCode::ErasureCode;

public:
    // Each row describes one shard in encoding order. Each column corresponds
    // to a data shard. The returned matrix belongs to the code.
    [[nodiscard]] virtual const MatrixGF256 &generator_matrix() const = 0;

    // Supply distinct helpers excluding the target. Coefficient i multiplies
    // helpers[i] in the code's field. Their weighted sum reconstructs the
    // target. Return an empty vector if reconstruction is impossible.
    [[nodiscard]] virtual std::vector<uint8_t> reconstruction_coefficients(
        ShardId target, std::span<const ShardId> helpers) const = 0;
};
