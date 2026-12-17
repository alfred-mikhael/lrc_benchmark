#include "delivery_scheduler.h"
#include "logging.h"
#include <algorithm>
#include <limits>
#include <set>
#include <stdexcept>
#include <utility>

namespace
{
    void validate_request(const RepairRequest &request, const std::vector<MachineLocation> &sources,
                          std::optional<MachineLocation> aggregation)
    {
        const auto input_count = request.inputs.size();
        auto invalid = [](const auto &buffer) { return !buffer || buffer.use_count() == 0; };
        if (std::ranges::any_of(request.inputs, invalid) || std::ranges::any_of(request.outputs, invalid))
            throw std::invalid_argument("Buffers require shared storage");
        if (!request.outputs.empty() && !request.shard_size)
            throw std::invalid_argument("Output buffers must be nonempty");
        if (sources.size() != input_count || input_count != request.shard_ids.size())
            throw std::invalid_argument("Sources, inputs and shard IDs must have equal lengths");
        if (request.mode != RepairMode::direct && request.mode != RepairMode::aggregated)
            throw std::invalid_argument("Unknown repair mode");
        if ((request.mode == RepairMode::aggregated) != aggregation.has_value())
            throw std::invalid_argument("Only aggregated requests require an aggregation machine");
        if (aggregation && (aggregation->rack_id != request.rack_id || !request.compute || request.outputs.empty()))
            throw std::invalid_argument("Aggregation requires a rack-local helper, computation and outputs");
        if (!request.compute && !request.outputs.empty())
            throw std::invalid_argument("Output preparation requires a computation");
        std::set<ShardId> distinct(request.shard_ids.begin(), request.shard_ids.end());
        if (distinct.size() != input_count)
            throw std::invalid_argument("Helpers must have distinct shard IDs");
        for (auto source : sources)
            if (source.rack_id != request.rack_id)
                throw std::invalid_argument("Helper source is outside the request rack");
    }

    size_t output_size(const RepairRequest &request)
    {
        if (request.shard_size && request.outputs.size() > std::numeric_limits<size_t>::max() / request.shard_size)
            throw std::overflow_error("Output byte count overflow");
        return request.outputs.size() * request.shard_size;
    }
}

DeliveryScheduler::DeliveryScheduler(size_t repair_worker_count,
                                     std::optional<Clock::duration> computation_duration)
    : computation_duration_(computation_duration)
{
    if (computation_duration_ && *computation_duration_ < Clock::duration::zero())
        throw std::invalid_argument("Computation duration must be nonnegative");
    if (repair_worker_count == 0)
        throw std::invalid_argument("Repair worker count must be positive");
    repair_workers_.reserve(repair_worker_count);
    try
    {
        network_worker_ = std::jthread([this](std::stop_token stop)
                                       { run(stop); });
        for (size_t i = 0; i < repair_worker_count; ++i)
            repair_workers_.emplace_back([this](std::stop_token stop)
                                         { run_repairs(stop); });
    }
    catch (...)
    {
        // Wake partially created workers before member destructors join them.
        stop_workers();
        throw;
    }
}

DeliveryScheduler::ComputationResult DeliveryScheduler::execute_computation(
    const std::function<void()> &callback) const
{
    const auto start = Clock::now();
    std::exception_ptr error;
    try
    {
        callback();
    }
    catch (...)
    {
        error = std::current_exception();
    }
    const auto elapsed = Clock::now() - start;
    return {computation_duration_.value_or(elapsed), error};
}

DeliveryScheduler::~DeliveryScheduler()
{
    try
    {
        cancel_and_wait();
    }
    catch (...)
    {
    } // cancel_and_wait has already cleaned up; destructors must not throw.
    stop_workers();
}

void DeliveryScheduler::stop_workers()
{
    // Prevent a missed wakeup between checking the stop flag and entering wait.
    std::lock_guard guard(mutex_);
    network_worker_.request_stop();
    for (auto &worker : repair_workers_)
        worker.request_stop();
    changed_.notify_all();
}

void DeliveryScheduler::start(std::shared_ptr<ShardQueue> arrivals, NetworkConditions network)
{
    if (!arrivals)
        throw std::invalid_argument("An arrival queue is required");
    if (network.next_event() || !network.get_completed_flows().empty())
        throw std::invalid_argument("Start with an idle network scenario");
    std::lock_guard guard(mutex_);
    if (state_ != State::idle)
        throw std::logic_error("Finalize the previous session first");
    auto repairs = std::make_unique<RepairQueue>();
    simulation_.reset();
    network_ = std::move(network);
    arrivals_ = std::move(arrivals);
    repairs_ = std::move(repairs);
    cancelled_ = false;
    error_ = nullptr;
    state_ = State::accepting;
    EC_LOG("DEBUG", "event=session_start scheduler=" << this << " network=" << &*network_
        << " queue=" << arrivals_.get() << " workers=" << repair_workers_.size());
    changed_.notify_all();
}

OperationId DeliveryScheduler::schedule_rack_request(RepairRequest request,
                                              std::vector<MachineLocation> sources,
                                              MachineLocation reconstruction, std::optional<MachineLocation> aggregation)
{
    validate_request(request, sources, aggregation);
    output_size(request);
    std::lock_guard guard(mutex_);
    if (state_ != State::accepting || cancelled_)
        throw std::logic_error("Session is not accepting submissions");
    if (next_operation_id_ == std::numeric_limits<size_t>::max())
        throw std::overflow_error("Operation IDs exhausted");
    const OperationId id{next_operation_id_++};
    auto operation = std::make_shared<Operation>(Operation{
        id, std::move(request), std::move(sources), reconstruction, aggregation});

    EC_LOG("DEBUG", "event=request operation=" << operation->operation_id.id
        << " mode=" << static_cast<int>(operation->request.mode)
        << " rack=" << operation->request.rack_id.id
        << " reconstruction=" << reconstruction.rack_id.id << ':' << reconstruction.machine_id.id
        << " outputs=" << operation->request.outputs.size());
    if (aggregation)
        EC_LOG("DEBUG", "event=aggregation operation=" << operation->operation_id.id << " machine="
            << aggregation->rack_id.id << ':' << aggregation->machine_id.id);
    for (size_t i = 0; i < operation->request.inputs.size(); ++i)
        EC_LOG("DEBUG", "event=helper operation=" << operation->operation_id.id << " index=" << i
            << " shard=" << operation->request.shard_ids[i].id << " machine="
            << operation->sources[i].rack_id.id << ':' << operation->sources[i].machine_id.id
            << " bytes=" << operation->request.shard_size);
    submissions_.push_back(std::move(operation));
    changed_.notify_all();
    return id;
}

void DeliveryScheduler::finish_scheduling()
{
    std::lock_guard guard(mutex_);

    EC_LOG("DEBUG", "event=scheduling_finished scheduler=" << this);
    if (state_ == State::idle)
        throw std::logic_error("No active session");
    if (state_ == State::accepting)
        state_ = State::draining;
    changed_.notify_all();
}

void DeliveryScheduler::wait()
{
    std::unique_lock guard(mutex_);
    if (state_ == State::idle)
        return;
    if (state_ == State::accepting)
        state_ = State::draining;
    changed_.notify_all();
    changed_.wait(guard, [this]
                  { return state_ == State::completed; });
    auto error = std::exchange(error_, nullptr);
    network_.reset();
    arrivals_.reset();
    repairs_.reset();
    state_ = State::idle;
    guard.unlock();
    if (error)
        std::rethrow_exception(error);
}

void DeliveryScheduler::cancel_and_wait()
{
    {
        std::lock_guard guard(mutex_);
        if (state_ == State::idle)
            return;
        cancelled_ = true;

        EC_LOG("DEBUG", "event=cancel scheduler=" << this);
        changed_.notify_all();
    }
    wait();
}

void DeliveryScheduler::record_failure(std::exception_ptr failure)
{
    EC_LOG("ERROR", "event=scheduler_failure scheduler=" << this
        << " error=" << ec::logging::exception_message(failure));
    if (!error_)
        error_ = failure;
    cancelled_ = true;
    changed_.notify_all();
}

void DeliveryScheduler::start_inputs(const std::shared_ptr<Operation> &operation)
{
    operations_.push_back(operation);
    operation->inputs_pending = operation->request.inputs.size();
    const auto destination = operation->aggregation.value_or(operation->reconstruction);
    // Record every input transfer before handling completions. A local input
    // finishes immediately, but computation must still wait for the other inputs.
    for (size_t i = 0; i < operation->request.inputs.size(); ++i)
    {
        auto flow = network_->initiate_transfer(operation->sources[i], destination, operation->request.shard_size);
        transfers_.emplace(flow, Transfer{operation, false});
        EC_LOG("DEBUG", "event=input_transfer operation=" << operation->operation_id.id << " flow=" << flow.value << " index=" << i);
    }
    if (operation->inputs_pending == 0)
        queue_computation(operation);
}

void DeliveryScheduler::queue_computation(const std::shared_ptr<Operation> &operation)
{
    if (!operation->request.compute)
    {
        operation->phase = Operation::Phase::computed;
        return;
    }
    operation->phase = Operation::Phase::computation;
    EC_LOG("DEBUG", "event=computation_queued operation=" << operation->operation_id.id);
    const auto &request = operation->request;
    RepairJob job{operation->operation_id.id, request.views(request.inputs), request.views(request.outputs), request.compute,
                  [this, operation](std::exception_ptr error)
                  {
                      std::lock_guard guard(mutex_);
                      operation->phase = Operation::Phase::computed;
                      if (error)
                          record_failure(error);
                      changed_.notify_all();
                  }};
    // The callback keeps this operation alive until the worker reports completion.
    // The operation does not own the callback, so they cannot keep each other alive.
    // Cleanup waits for the worker before this scheduler can be reused or destroyed.
    repairs_->push(std::move(job));
    ++queued_jobs_;
    changed_.notify_all();
}

void DeliveryScheduler::drain_transfers()
{
    for (auto id : network_->get_completed_flows())
    {
        auto transfer = transfers_.at(id);
        EC_LOG("DEBUG", "event=transfer_received flow=" << id.value
            << " operation=" << transfer.operation->operation_id.id << " output=" << transfer.output);
        transfers_.erase(id);
        if (transfer.output)
            publish(transfer.operation);
        else if (--transfer.operation->inputs_pending == 0)
            queue_computation(transfer.operation);
    }
}

void DeliveryScheduler::finish_computation(const std::shared_ptr<Operation> &operation)
{
    if (operation->request.mode == RepairMode::direct)
    {
        publish(operation);
        return;
    }
    operation->phase = Operation::Phase::output;
    // Treat all output buffers as one transfer so splitting a result into more
    // buffers does not give the request a larger share of the available bandwidth.
    auto flow = network_->initiate_transfer(*operation->aggregation, operation->reconstruction,
                                            output_size(operation->request));
    transfers_.emplace(flow, Transfer{operation, true});
    EC_LOG("DEBUG", "event=output_transfer operation=" << operation->operation_id.id << " flow=" << flow.value);
}

void DeliveryScheduler::publish(const std::shared_ptr<Operation> &operation)
{
    const auto &request = operation->request;
    EC_LOG("DEBUG", "event=publish operation=" << operation->operation_id.id << " queue=" << arrivals_.get()
        << " buffers=" << (request.compute ? request.outputs.size() : request.inputs.size()));
    arrivals_->push(make_repair_response(request));
    operation->phase = Operation::Phase::delivered;
}

void DeliveryScheduler::process_session()
{
    network_->advance_to(Clock::now());
    while (!submissions_.empty())
    {
        start_inputs(submissions_.front());
        submissions_.pop_front();
    }
    drain_transfers();
    for (const auto &operation : operations_)
        if (operation->phase == Operation::Phase::computed)
            finish_computation(operation);
    drain_transfers(); // Outputs already at reconstruction need no network time.
    std::erase_if(operations_, [](const auto &operation)
                  { return operation->phase == Operation::Phase::delivered; });
}

void DeliveryScheduler::discard_pending()
{
    EC_LOG("DEBUG", "event=discard_pending submissions=" << submissions_.size()
        << " transfers=" << transfers_.size() << " queued=" << queued_jobs_ << " running=" << running_jobs_);
    submissions_.clear();
    transfers_.clear();
    operations_.clear();
    network_.reset(); // Discard our transfers; the caller's network copy is unchanged.
    while (queued_jobs_ != 0)
    {
        repairs_->wait_pop();
        --queued_jobs_;
    }
    repairs_->close();
    arrivals_->close();
}

void DeliveryScheduler::complete_session()
{
    EC_LOG("DEBUG", "event=session_complete scheduler=" << this << " cancelled=" << cancelled_ << " failed=" << bool(error_));
    repairs_->close();
    arrivals_->close();
    state_ = State::completed;
    changed_.notify_all();
}

void DeliveryScheduler::run(std::stop_token stop)
{
    std::unique_lock guard(mutex_);
    while (!stop.stop_requested())
    {
        changed_.wait(guard, [&]
                      { return stop.stop_requested() || state_ == State::accepting || state_ == State::draining; });
        if (stop.stop_requested())
            break;

        try
        {
            if (cancelled_)
            {
                discard_pending();
                if (running_jobs_ == 0)
                    complete_session();
                else
                    changed_.wait(guard, [this]
                                  { return running_jobs_ == 0; });
                continue;
            }
            process_session();
            if (state_ == State::draining && operations_.empty() && running_jobs_ == 0 && queued_jobs_ == 0)
            {
                complete_session();
                continue;
            }
            if (auto deadline = network_->next_event())
                changed_.wait_until(guard, *deadline);
            else
                changed_.wait(guard);
        }
        catch (...)
        {
            record_failure(std::current_exception());
        }
    }
}

void DeliveryScheduler::run_repairs(std::stop_token stop)
{
    std::unique_lock guard(mutex_);
    while (!stop.stop_requested())
    {
        changed_.wait(guard, [&]
                      { return stop.stop_requested() || (!cancelled_ && queued_jobs_ != 0); });
        if (stop.stop_requested())
            break;
        auto job = repairs_->wait_pop(); // queued_jobs_ is positive, so this cannot wait for data.
        --queued_jobs_;
        ++running_jobs_;

        guard.unlock();
        EC_LOG("DEBUG", "event=computation_start operation=" << job->operation_id);
        auto result = execute_computation([&] { job->compute(job->inputs, job->outputs); });
        auto error = result.error;
        EC_LOG("DEBUG", "event=computation_finished operation=" << job->operation_id
            << " error=" << ec::logging::exception_message(error));
        try
        {
            job->on_complete(error);
        }
        catch (...)
        {
            if (!error)
                error = std::current_exception();
        }
        EC_LOG("DEBUG", "event=computation_end operation=" << job->operation_id << " failed=" << bool(error));
        job.reset(); // Destroy callback captures before allowing wait/cancel_and_wait to return.
        guard.lock();
        if (error)
            record_failure(error);
        --running_jobs_;
        changed_.notify_all();
    }
}
