.DEFAULT_GOAL := test
.DELETE_ON_ERROR:

CXX := g++
CXXFLAGS ?= -std=c++23 -Wall -Wextra
TEST_CXXFLAGS ?= -O0 -g -mpclmul -mavx2
TEST_LDLIBS ?= -lgtest_main -lgtest
TEST_ARGS ?=
BENCHMARK_CXXFLAGS ?= -O3 -mpclmul -mavx2 -DNDEBUG
OPENMP_FLAGS ?= -fopenmp

BUILD_DIR := build
TEST_BUILD_DIR := $(BUILD_DIR)/test
TEST_BINARY := $(BUILD_DIR)/test_runner
TEST_CONFIG := $(TEST_BUILD_DIR)/.config
TEST_SOURCE_LIST := $(TEST_BUILD_DIR)/.sources
BENCHMARK_BUILD_DIR := $(BUILD_DIR)/benchmark
BENCHMARK_CONFIG := $(BENCHMARK_BUILD_DIR)/.config
BENCHMARK_SOURCE_LIST := $(BENCHMARK_BUILD_DIR)/.sources
BENCHMARK_SOURCES := benchmarks/main.cpp benchmarks/reed_solomon.cpp
BENCHMARK_BINARIES := $(patsubst %.cpp,$(BUILD_DIR)/%,$(BENCHMARK_SOURCES))
SOURCES := $(shell find src -type f -name '*.cpp' | sort)
TEST_SOURCES := $(shell find tests -type f -name '*.cpp' | sort)
# Keep unoptimized test objects separate from optimized benchmark objects.
OBJECTS := $(patsubst %.cpp,$(TEST_BUILD_DIR)/%.o,$(SOURCES) $(TEST_SOURCES))
BENCHMARK_OBJECTS := $(patsubst %.cpp,$(BENCHMARK_BUILD_DIR)/%.o,$(SOURCES))
BENCHMARK_MAIN_OBJECTS := $(patsubst %.cpp,$(BENCHMARK_BUILD_DIR)/%.o,$(BENCHMARK_SOURCES))
DEPENDENCIES := $(OBJECTS:.o=.d) $(BENCHMARK_OBJECTS:.o=.d) $(BENCHMARK_MAIN_OBJECTS:.o=.d)

# Quote recorded values so shell metacharacters in flags remain literal.
shell_quote = '$(subst ','"'"',$(1))'

.PHONY: test benchmark FORCE
test: $(TEST_BINARY)
	./$(TEST_BINARY) $(TEST_ARGS)

benchmark: $(BENCHMARK_BINARIES)

$(BENCHMARK_BINARIES): $(BUILD_DIR)/%: $(BENCHMARK_BUILD_DIR)/%.o $(BENCHMARK_OBJECTS) $(BENCHMARK_CONFIG) $(BENCHMARK_SOURCE_LIST) Makefile
	mkdir -p $(@D)
	$(CXX) $(CXXFLAGS) $(BENCHMARK_CXXFLAGS) $(OPENMP_FLAGS) $(LDFLAGS) $< $(BENCHMARK_OBJECTS) -pthread $(LDLIBS) -o $@

$(BENCHMARK_BUILD_DIR)/%.o: %.cpp $(BENCHMARK_CONFIG) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -I. $(CXXFLAGS) $(BENCHMARK_CXXFLAGS) $(OPENMP_FLAGS) -pthread -MMD -MP -c $< -o $@

$(TEST_BINARY): $(OBJECTS) $(TEST_CONFIG) $(TEST_SOURCE_LIST) Makefile
	$(CXX) $(CXXFLAGS) $(TEST_CXXFLAGS) $(OPENMP_FLAGS) $(LDFLAGS) $(OBJECTS) -pthread $(TEST_LDLIBS) $(LDLIBS) -o $@

$(TEST_BUILD_DIR)/%.o: %.cpp $(TEST_CONFIG) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -I. $(CXXFLAGS) $(TEST_CXXFLAGS) $(OPENMP_FLAGS) -pthread -MMD -MP -c $< -o $@

# Check on every invocation, but change timestamps only when contents change.
$(TEST_CONFIG): CONFIG_CXXFLAGS = $(TEST_CXXFLAGS)
$(TEST_CONFIG): CONFIG_LDLIBS = $(TEST_LDLIBS)
$(BENCHMARK_CONFIG): CONFIG_CXXFLAGS = $(BENCHMARK_CXXFLAGS)
$(TEST_CONFIG) $(BENCHMARK_CONFIG): FORCE
	@mkdir -p $(@D)
	@printf '%s\n' $(call shell_quote,CXX=$(CXX)) \
	    $(call shell_quote,CPPFLAGS=$(CPPFLAGS)) \
	    $(call shell_quote,CXXFLAGS=$(CXXFLAGS)) \
	    $(call shell_quote,OPENMP_FLAGS=$(OPENMP_FLAGS)) \
	    $(call shell_quote,CONFIG_CXXFLAGS=$(CONFIG_CXXFLAGS)) \
	    $(call shell_quote,LDFLAGS=$(LDFLAGS)) \
	    $(call shell_quote,CONFIG_LDLIBS=$(CONFIG_LDLIBS)) \
	    $(call shell_quote,LDLIBS=$(LDLIBS)) > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

# Removing a source must relink even if all remaining objects are up to date.
$(TEST_SOURCE_LIST): CONFIG_SOURCES = $(SOURCES) $(TEST_SOURCES)
$(BENCHMARK_SOURCE_LIST): CONFIG_SOURCES = $(SOURCES) $(BENCHMARK_SOURCES)
$(TEST_SOURCE_LIST) $(BENCHMARK_SOURCE_LIST): FORCE
	@mkdir -p $(@D)
	@printf '%s\n' $(foreach source,$(CONFIG_SOURCES),$(call shell_quote,$(source))) > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

FORCE:

-include $(DEPENDENCIES)
