# Makefile for building the camera_service application
PROGRAM = camera_service

# Dependencies via pkg-config (from Buildroot sysroot)
DEPENDENCY = gstreamer-1.0 gstreamer-app-1.0 cairo

# Paths relative to this Makefile
ROOT := ../../../
RKNN_INC := $(ROOT)3rdparty/rknpu2/include
RKNN_LIB_DIR ?= $(ROOT)3rdparty/rknpu2/Linux/aarch64
RGA_INC := $(ROOT)3rdparty/librga/include
STB_INC := $(ROOT)3rdparty/stb_image
UTILS_DIR := $(ROOT)utils
CPP_DIR := ../cpp
RGA_LIB_DIR := /home/danz/rk3568_build_lib/rk3568/buildroot/output/rockchip_rk3568_myir_core/host/aarch64-buildroot-linux-gnu/sysroot/lib64

# Compilers (allow environment to override)
CC ?= gcc
CXX ?= g++
PKG_CONFIG ?= pkg-config

CFLAGS += -O2 -Wall $(shell $(PKG_CONFIG) $(DEPENDENCY) --cflags) \
          -I$(UTILS_DIR) -I$(RKNN_INC) -I$(RGA_INC) -I$(STB_INC)
CXXFLAGS += -O2 -Wall -std=gnu++11 $(shell $(PKG_CONFIG) $(DEPENDENCY) --cflags) \
            -I$(UTILS_DIR) -I$(RKNN_INC) -I$(CPP_DIR) -I$(RGA_INC) -I$(STB_INC)

# Linker flags and libraries
LDFLAGS += -Wl,-rpath,$(RKNN_LIB_DIR) -Wl,-rpath,$(RGA_LIB_DIR)
LDLIBS += $(shell $(PKG_CONFIG) $(DEPENDENCY) --libs) -L$(RKNN_LIB_DIR) -lrknnrt -L$(RGA_LIB_DIR) -lrga -lturbojpeg -ldl -lpthread -lm

# Sources
SRC_C := \
	main.c \
	$(UTILS_DIR)/image_utils.c \
	$(UTILS_DIR)/image_drawing.c \
	$(UTILS_DIR)/file_utils.c

SRC_CPP := \
	ai_wrapper.cc \
	$(CPP_DIR)/rknpu2/yolo11.cc \
	$(CPP_DIR)/postprocess.cc

OBJ_C := $(SRC_C:.c=.o)
OBJ_CPP := $(SRC_CPP:.cc=.o)

.PHONY: all clean install

all: $(PROGRAM)

$(PROGRAM): $(OBJ_C) $(OBJ_CPP)
	$(CXX) $(LDFLAGS) -o $@ $^ $(LDLIBS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

%.o: %.cc
	$(CXX) $(CXXFLAGS) -c -o $@ $<

clean:
	rm -f $(PROGRAM) $(OBJ_C) $(OBJ_CPP)

install:
	@echo "Copy $(PROGRAM) to target rootfs as needed"
