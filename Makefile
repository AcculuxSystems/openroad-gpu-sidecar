GPU_ARCH ?= sm_90a
NVCC := nvcc
NVCC_BASE_FLAGS := -arch=$(GPU_ARCH) -std=c++17 -O3 -use_fast_math \
                   --threads 0 \
                   -lineinfo \
                   -I$(CURDIR)/include
NVCC_HOPPER_FLAGS := -Xptxas -dlcm=cg
NVCC_FLAGS := $(NVCC_BASE_FLAGS) $(if $(filter sm_90a sm_90,$(GPU_ARCH)),$(NVCC_HOPPER_FLAGS),)

LDFLAGS := -lcudart

SRC_DIR := src
KERNEL_DIR := kernels
OBJ_DIR := build
TARGET := libopenroadgpu.a
CLI_TARGET := gpu_openroad_accel

KERNEL_SRCS := $(wildcard $(KERNEL_DIR)/*.cu)
HOST_SRCS := $(wildcard $(SRC_DIR)/*.cpp)

KERNEL_OBJS := $(patsubst $(KERNEL_DIR)/%.cu,$(OBJ_DIR)/%.o,$(KERNEL_SRCS))
HOST_OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(OBJ_DIR)/%.o,$(HOST_SRCS))

LIB_OBJS := $(filter-out $(OBJ_DIR)/main.o,$(HOST_OBJS)) $(KERNEL_OBJS)

.PHONY: all clean

all: $(OBJ_DIR) $(TARGET) $(CLI_TARGET)

$(OBJ_DIR):
	mkdir -p $(OBJ_DIR)

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

$(OBJ_DIR)/%.o: $(KERNEL_DIR)/%.cu
	$(NVCC) $(NVCC_FLAGS) -dc -c $< -o $@

$(TARGET): $(LIB_OBJS)
	ar rcs $@ $^

$(CLI_TARGET): $(OBJ_DIR)/main.o $(TARGET)
	$(NVCC) $(NVCC_FLAGS) -o $@ $(OBJ_DIR)/main.o -L. -lopenroadgpu $(LDFLAGS)

clean:
	rm -rf $(OBJ_DIR) $(TARGET) $(CLI_TARGET)
