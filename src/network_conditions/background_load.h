#pragma once
#include "common.h"
#include <vector>

class BackgroundLoad
{
public:
    BackgroundLoad();
    void sample_loads(std::vector<LinkCapacity> links);

private:
};