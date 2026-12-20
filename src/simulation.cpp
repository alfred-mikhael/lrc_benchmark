#include "simulation.h"

FlowId Simulation::initiate_transfer(MachineLocation source, MachineLocation destination,
                                   size_t bytes, CompletionCallback on_complete)
{
    if (!on_complete)
        throw std::invalid_argument("A transfer requires a completion handler");
    const auto id = network_->initiate_transfer(source, destination, bytes);
    handlers_.emplace(id, std::move(on_complete));
    return id;
}

bool Simulation::cancel_transfer(FlowId id)
{
    if (!handlers_.erase(id))
        return false;
    return network_->cancel_flow(id);
}

void Simulation::cancel_pending()
{
    events_ = {};
    while (!handlers_.empty())
        cancel_transfer(handlers_.begin()->first);
}

bool Simulation::dispatch_completion()
{
    const auto id = network_->pop_completed_flow();
    if (!id)
        return false;
    auto handler = handlers_.extract(*id);
    if (handler.empty())
        throw std::logic_error("Network completion has no handler");
    handler.mapped()(*this);
    return true;
}

bool Simulation::process_next_event(std::optional<TimePoint> deadline)
{
    if (processing_)
        throw std::logic_error("Recursive simulation step");
    if (deadline && *deadline < now_)
        return false;
    processing_ = true;
    struct ResetFlag
    {
        bool &flag;
        ~ResetFlag() { flag = false; }
    } guard{processing_};

    while (!events_.empty() && events_.top()->cancelled())
        events_.pop();
    if (dispatch_completion())
        return true;

    // Recompute after every arrival or completion that can change bandwidth.
    auto next = network_->next_event();
    if (!events_.empty() && (!next || events_.top()->time < *next))
        next = events_.top()->time;
    if (deadline && (!next || *next > *deadline))
    {
        network_->advance_to(*deadline);
        now_ = *deadline;
        return false;
    }
    if (!next)
        return false;

    network_->advance_to(*next);
    now_ = *next;
    if (dispatch_completion())
        return true;
    if (events_.empty() || events_.top()->time != now_)
        throw std::logic_error("Network prediction produced no completion");

    auto event = events_.top();
    events_.pop();
    event->execute(*this);
    return true;
}

void Simulation::reset(FluidNetworkModel network)
{
    if (processing_)
        throw std::logic_error("Cannot reset during event processing");
    if (network.next_event() || network.pop_completed_flow())
        throw std::invalid_argument("Start with an idle network scenario");
    network.advance_to(TimePoint{}); // Reject a scenario whose clock already advanced.
    network_.emplace(std::move(network));
    handlers_.clear();
    events_ = {};
    now_ = {};
}
