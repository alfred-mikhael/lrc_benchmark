#pragma once

// Debug-only diagnostic records. Set EC_LOG_FILE before the first log call;
// otherwise records are appended to ec.log. Use a separate file per process.
// Records are flushed after each write, but are not guaranteed durable on crash.
// Logging failures are reported once to stderr and never interrupt a repair.
// Arguments must have no side effects: NDEBUG removes their evaluation entirely.
// thread identifies the emitting thread; steady_ns measures observation time,
// not simulated time.
// Network sim_ticks/clock_period and advance events describe simulated time.
// Buffer addresses identify views during a repair; no buffer bytes are logged.
// Debug logging changes wall-clock scheduling and can affect arrival order.
#ifndef NDEBUG
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <thread>

namespace ec::logging
{
inline void report_failure() noexcept
{
    static std::atomic_flag reported = ATOMIC_FLAG_INIT;
    if (!reported.test_and_set())
        std::fputs("EC_LOG: logfile write failed; diagnostic trace may be incomplete\n", stderr);
}

inline std::string exception_message(std::exception_ptr error)
{
    if (!error) return "none";
    try { std::rethrow_exception(error); }
    catch (const std::exception &failure) { return failure.what(); }
    catch (...) { return "non-standard exception"; }
}

inline std::string quote_message(const std::string &message)
{
    std::ostringstream quoted;
    quoted << std::quoted(message);
    std::string result;
    for (char character : quoted.str())
    {
        if (character == '\n') result += "\\n";
        else if (character == '\r') result += "\\r";
        else result += character;
    }
    return result;
}

inline void append(const char *, int, const char *, const std::string &);

template <typename Format>
void write(const char *file, int line, const char *function, Format format) noexcept
{
    try
    {
        std::ostringstream message;
        message.imbue(std::locale::classic());
        message << std::setprecision(std::numeric_limits<long double>::max_digits10);
        format(message);
        // State is shared across all formatter instantiations and translation units.
        append(file, line, function, message.str());
    }
    catch (...) { report_failure(); }
}

inline void append(const char *file, int line, const char *function, const std::string &message)
{
    static std::mutex mutex;
    std::lock_guard lock(mutex);
    static std::ofstream output([] {
        const auto path = std::getenv("EC_LOG_FILE");
        return path && *path ? path : "ec.log";
    }(), std::ios::app);
    std::ostringstream record;
    record.imbue(std::locale::classic());
    record << "steady_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now().time_since_epoch()).count()
           << " thread=" << std::this_thread::get_id()
           << " source=" << file << ':' << line << " function=" << function
           << " message=" << quote_message(message) << '\n';
    output << record.str();
    output.flush();
    if (!output) report_failure();
}
}

#define EC_LOG(level, message) do { \
    ::ec::logging::write(__FILE__, __LINE__, __func__, [&](auto &ec_log_stream) { \
        ec_log_stream << "level=" << (level) << ' ' << message; \
    }); \
} while (0)
#else
#define EC_LOG(level, message) do {} while (0)
#endif
