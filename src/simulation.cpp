#include "simulation.h"

bool Simulation::process_next_event()
{
    if (events_.empty())
        return false;

    auto event = events_.top();
    events_.pop();
    now_ = event->time;
    event->execute(*this);
    return true;
}

void Simulation::reset()
{
    events_ = {};
    now_ = {};
}
