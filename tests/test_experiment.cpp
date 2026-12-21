#include "benchmarks/experiment.h"
#include <gtest/gtest.h>

namespace
{
    using benchmark::Options;

    Options parse(std::initializer_list<const char *> args)
    {
        return benchmark::parse_options(static_cast<int>(args.size()), args.begin());
    }

    TEST(ExperimentOptions, FrameworkDefaults)
    {
        auto options = parse({"example"});
        EXPECT_EQ(options.thread_count, 1);
        EXPECT_EQ(options.repetitions, 1000u);
        EXPECT_EQ(options.seed, 42u);
        EXPECT_EQ(options.extent_size, size_t{BENCHMARK_DATA_SHARDS} * benchmark::shard_bytes);
        EXPECT_FALSE(options.wall_clock);
        EXPECT_TRUE(finish_parameters(options.args));
    }

    TEST(ExperimentOptions, ParsesFrameworkFlagsBeforeCallingExperiment)
    {
        const char *args[]{"example", "--threads", "2", "--repetitions", "3", "--wall-clock",
                           "--extent-size", "4096", "--seed", "0"};
        auto experiment = [](Options &options)
        {
            EXPECT_EQ(options.thread_count, 2);
            EXPECT_EQ(omp_get_max_threads(), 2);
            EXPECT_EQ(omp_get_dynamic(), 0);
            EXPECT_EQ(options.repetitions, 3u);
            EXPECT_EQ(options.extent_size, 4096u);
            EXPECT_EQ(options.seed, 0u);
            EXPECT_TRUE(options.wall_clock);
        };
        int previous = omp_get_max_threads();
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment), EXIT_SUCCESS);
        omp_set_num_threads(previous);
    }

    TEST(ExperimentOptions, ReadsTypedValuesAndDefaults)
    {
        auto options = parse({"example", "--offset", "-128", "--count", "255", "--load", "0.25",
                              "--name", "two words", "--verbose", "--verify", "false"});
        EXPECT_EQ(get<int8_t>(options.args, "offset"), -128);
        EXPECT_EQ(get<uint8_t>(options.args, "count", 1), 255);
        EXPECT_EQ(get(options.args, "load", 0.5), 0.25);
        EXPECT_EQ(get(options.args, "name", "default"), "two words");
        EXPECT_TRUE(get(options.args, "verbose", false));
        EXPECT_FALSE(get(options.args, "verify", true));
        EXPECT_EQ(get(options.args, "missing", 7), 7);
        EXPECT_EQ(get(options.args, "label", "default"), std::string("default"));
        EXPECT_TRUE(finish_parameters(options.args));
        EXPECT_TRUE(finish_parameters(options.args));
        EXPECT_THROW(get(options.args, "late", 0), std::logic_error);
    }

    TEST(ExperimentOptions, RejectsMalformedAndRepeatedFlags)
    {
        for (auto flag : {"--threads", "--extent-size", "--repetitions"})
        {
            EXPECT_THROW(parse({"example", flag, "0"}), std::invalid_argument);
            EXPECT_THROW(parse({"example", flag}), std::invalid_argument);
        }
        EXPECT_THROW(parse({"example", "--threads", "65536"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--seed", "-1"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--wall-clock", "maybe"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--x", "1", "--x", "2"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "x"}), std::invalid_argument);
        EXPECT_THROW(parse({"example", "--"}), std::invalid_argument);
        auto options = parse({"example"});
        EXPECT_THROW(get(options.args, "seed", 0), std::invalid_argument);
        EXPECT_THROW(get<int>(options.args, "required"), std::invalid_argument);
    }

    TEST(ExperimentOptions, RejectsInvalidExperimentValues)
    {
        for (auto value : {"-129", "128", "1x", ""})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<int8_t>(args, "n"), std::invalid_argument);
        }
        for (auto value : {"-1", "256"})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<uint8_t>(args, "n"), std::invalid_argument);
        }
        for (auto value : {"nan", "inf", "1e999"})
        {
            auto args = parse({"example", "--n", value}).args;
            EXPECT_THROW(get<double>(args, "n"), std::invalid_argument);
        }
        auto args = parse({"example", "--n", "--wall-clock"}).args;
        EXPECT_THROW(get<int>(args, "n"), std::invalid_argument);
    }

    TEST(ExperimentRunner, HelpListsRequiredAndOptionalParametersWithoutMeasuring)
    {
        std::ostringstream out, errors;
        const char *args[]{"example", "--help"};
        auto experiment = [](Options &options)
        {
            get<int>(options.args, "count", std::nullopt, "Machine count");
            get(options.args, "label", "demo");
            if (finish_parameters(options.args)) FAIL() << "Unexpected measurement";
        };
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment, out, errors), EXIT_SUCCESS);
        EXPECT_TRUE(errors.str().empty());
        for (auto text : {"--threads", "--count", "Machine count", "[required]", "--label", "demo"})
            EXPECT_NE(out.str().find(text), std::string::npos);
    }

    TEST(ExperimentRunner, UnknownArgumentsStopBeforeResults)
    {
        std::ostringstream out, errors;
        const char *args[]{"example", "--count", "2", "--typo"};
        auto experiment = [&](Options &options)
        {
            get<int>(options.args, "count");
            if (finish_parameters(options.args)) out << "result";
        };
        EXPECT_EQ(benchmark::run(std::size(args), args, experiment, out, errors), EXIT_FAILURE);
        EXPECT_TRUE(out.str().empty());
        EXPECT_NE(errors.str().find("--typo"), std::string::npos);
    }
}
