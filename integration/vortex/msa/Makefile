ROOT_DIR := $(realpath ../../..)
include $(ROOT_DIR)/config.mk
PROJECT := vortex_blackwell_msa
SRC_DIR := $(ANDANTE_ROOT)/integration/vortex/msa
SRCS := $(SRC_DIR)/main.cpp
VX_SRCS := $(SRC_DIR)/kernel.cpp
VX_HDRS := $(SRC_DIR)/stable_exp.h $(SRC_DIR)/common.h $(ANDANTE_ROOT)/integration/vortex/include/vx_blackwell.h
HDRS := $(SRC_DIR)/fixture.hpp $(SRC_DIR)/common.h $(SRC_DIR)/stable_exp.h
VX_CFLAGS += -I$(ANDANTE_ROOT)/integration/vortex/include
KERNEL_LIB := vortex2
include ../common.mk
