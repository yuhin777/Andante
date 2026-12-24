CXX ?= c++
CXXFLAGS ?= -O3 -Wall -Wextra -Werror -pedantic
FLAGS := -std=c++17 $(CXXFLAGS)
ifeq ($(shell uname -s),Darwin)
ifeq ($(shell printf '\043include <array>\n' | $(CXX) $(FLAGS) -x c++ -fsyntax-only - 2>/dev/null && echo yes),)
FLAGS += -nostdinc++ -isystem $(shell xcrun --show-sdk-path)/usr/include/c++/v1
endif
endif
HEADERS := cache.hpp ports.hpp feedback.hpp trace.hpp ../runtime/grid.hpp ../runtime/prefill.hpp
OUT ?= build
.PHONY: all test

all: $(OUT)/main

$(OUT):
	mkdir -p $@

$(OUT)/%: %.cpp $(HEADERS) Makefile | $(OUT)
	$(CXX) $(FLAGS) $< -o $@

test: all $(OUT)/test
	$(OUT)/test

# Test-only oracle. The caller checks all archived source hashes first.
.PHONY: archived-ports compare-ports
archived-ports: | $(OUT)
	$(CXX) $(FLAGS) -I"$(STAGED)" ../tests/archived_ports.cpp -o "$(OUT)/oracle"

compare-ports: | $(OUT)
	$(CXX) $(FLAGS) -I../../.. -I"$(STAGED)" ../tests/compare_ports.cpp -o "$(OUT)/ports"
