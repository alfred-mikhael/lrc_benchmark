#pragma once
#include "common.h"
#include "src/storage_conditions/storage_conditions.h"
#include "src/storage_conditions/storage_types.h"
#include <chrono>

class NetworkConditions
{
public:
    void add_rack(RackId rack_id);
    void add_machine(shard_location location);
    void add_link(RackId tor, LinkCapacity capacity);
    void add_link(shard_location machine, LinkCapacity capacity);
    FlowId initiate_transfer(shard_location src, shard_location dest, size_t byte_size);
    std::chrono::time_point next_event() const;
    void advance_to(std::chrono::time_point time);
    NetworkConditions(BackgroundLoad &bg_load);

private:
};