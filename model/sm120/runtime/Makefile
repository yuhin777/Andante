ifeq ($(origin CXX),default)
CXX := c++
endif

BASE_CXXFLAGS := -std=c++17
CXXFLAGS ?= -O2 -Wall -Wextra -Werror -pedantic

UNAME_S := $(shell uname -s)
SYS_CXX_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  CXX_PROBE := $(shell printf '\#include <cstdint>\n' | $(CXX) $(BASE_CXXFLAGS) $(CXXFLAGS) -x c++ -fsyntax-only - >/dev/null 2>&1 && echo ok)
  ifneq ($(CXX_PROBE),ok)
    SDK_PATH := $(shell xcrun --show-sdk-path 2>/dev/null)
    ifneq ($(SDK_PATH),)
      SYS_CXX_FLAGS := -nostdinc++ -isystem $(SDK_PATH)/usr/include/c++/v1
    endif
  endif
endif

ALL_CXXFLAGS := $(BASE_CXXFLAGS) $(CXXFLAGS) $(SYS_CXX_FLAGS)

BUILD_DIR := build
ENGINE_BIN := $(BUILD_DIR)/sm120-engine
TEST_BIN := $(BUILD_DIR)/sm120-engine-tests

COMMON_SRCS := memory/l2.cpp lowered.cpp engine.cpp
COMMON_HDRS := sha256.hpp lowered.hpp engine.hpp memory/l2.hpp
TEST_HDRS := $(wildcard tests/*.hpp)

.PHONY: all test clean

all: $(ENGINE_BIN) $(TEST_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(ENGINE_BIN): $(COMMON_SRCS) main.cpp prefill.hpp $(COMMON_HDRS) | $(BUILD_DIR)
	$(CXX) $(ALL_CXXFLAGS) $(COMMON_SRCS) main.cpp -o $@

$(TEST_BIN): $(COMMON_SRCS) tests/test_main.cpp $(COMMON_HDRS) $(TEST_HDRS) | $(BUILD_DIR)
	$(CXX) $(ALL_CXXFLAGS) $(COMMON_SRCS) tests/test_main.cpp -o $@

test: all
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
