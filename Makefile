.DEFAULT_GOAL := test
.DELETE_ON_ERROR:

CXX := g++
CXXFLAGS ?= -std=c++23 -Wall -Wextra
TEST_CXXFLAGS ?= -O0 -g
TEST_LDLIBS ?= -lgtest_main -lgtest
TEST_ARGS ?=

BUILD_DIR := build
TEST_BUILD_DIR := $(BUILD_DIR)/test
TEST_BINARY := $(BUILD_DIR)/test_runner
TEST_CONFIG := $(TEST_BUILD_DIR)/.config
TEST_SOURCE_LIST := $(TEST_BUILD_DIR)/.sources
SOURCES := $(shell find src -type f -name '*.cpp' | sort)
TEST_SOURCES := $(shell find tests -type f -name '*.cpp' | sort)
# Keep test objects separate from future optimized benchmark objects.
OBJECTS := $(patsubst %.cpp,$(TEST_BUILD_DIR)/%.o,$(SOURCES) $(TEST_SOURCES))
DEPENDENCIES := $(OBJECTS:.o=.d)

# Quote recorded values so shell metacharacters in flags remain literal.
shell_quote = '$(subst ','"'"',$(1))'

.PHONY: test FORCE
test: $(TEST_BINARY)
	./$(TEST_BINARY) $(TEST_ARGS)

$(TEST_BINARY): $(OBJECTS) $(TEST_CONFIG) $(TEST_SOURCE_LIST) Makefile
	$(CXX) $(CXXFLAGS) $(TEST_CXXFLAGS) $(LDFLAGS) $(OBJECTS) -pthread $(TEST_LDLIBS) $(LDLIBS) -o $@

$(TEST_BUILD_DIR)/%.o: %.cpp $(TEST_CONFIG) Makefile
	mkdir -p $(@D)
	$(CXX) $(CPPFLAGS) -I. $(CXXFLAGS) $(TEST_CXXFLAGS) -pthread -MMD -MP -c $< -o $@

# Check on every invocation, but change timestamps only when contents change.
$(TEST_CONFIG): FORCE
	@mkdir -p $(@D)
	@printf '%s\n' $(call shell_quote,CXX=$(CXX)) \
	    $(call shell_quote,CPPFLAGS=$(CPPFLAGS)) \
	    $(call shell_quote,CXXFLAGS=$(CXXFLAGS)) \
	    $(call shell_quote,TEST_CXXFLAGS=$(TEST_CXXFLAGS)) \
	    $(call shell_quote,LDFLAGS=$(LDFLAGS)) \
	    $(call shell_quote,TEST_LDLIBS=$(TEST_LDLIBS)) \
	    $(call shell_quote,LDLIBS=$(LDLIBS)) > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

# Removing a source must relink even if all remaining objects are up to date.
$(TEST_SOURCE_LIST): FORCE
	@mkdir -p $(@D)
	@printf '%s\n' $(foreach source,$(SOURCES) $(TEST_SOURCES),$(call shell_quote,$(source))) > $@.tmp
	@if cmp -s $@.tmp $@; then rm -f $@.tmp; else mv -f $@.tmp $@; fi

FORCE:

-include $(DEPENDENCIES)
