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

.PHONY: all test clean

all: $(ENGINE_BIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(ENGINE_BIN): main.cpp prefill.hpp grid.hpp Makefile | $(BUILD_DIR)
	$(CXX) $(ALL_CXXFLAGS) main.cpp -o $@

$(TEST_BIN): ../../test/test_main.cpp prefill.hpp grid.hpp Makefile | $(BUILD_DIR)
	$(CXX) $(ALL_CXXFLAGS) ../../test/test_main.cpp -o $@

test: $(ENGINE_BIN) $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
