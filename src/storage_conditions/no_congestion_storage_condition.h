#pragma once

#include "storage_conditions.h"

class NoCongestionStorageCondition : public StorageConditions
{
public:
    using StorageConditions::StorageConditions;

    double get_retrieval_delay(RackId rack_id, size_t input_data_size,
                               size_t output_data_size) const override
    {
        return get_baseline_retrieval_delay(rack_id, input_data_size, output_data_size);
    }
};
