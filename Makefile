CUDA_HOME ?= /usr/local/cuda-12.8
CUOBJDUMP ?= $(CUDA_HOME)/bin/cuobjdump
CUDART_LIB ?= -lcudart_static
NVCC      ?= $(CUDA_HOME)/bin/nvcc
CXX       ?= g++
GENCODE   ?= -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86
LINEINFO  ?=
BLACKWELL_DEF := $(if $(findstring compute_10,$(GENCODE))$(findstring compute_11,$(GENCODE)),-DMUSE_BLACKWELL_TARGET,)
CXXFLAGS  := -O3 -std=c++20 -Wall -Wextra -Wno-unused-parameter -pthread -ffile-prefix-map=$(CURDIR)=. $(BLACKWELL_DEF)
NVFLAGS   := -ccbin $(CXX) -O3 -std=c++20 $(GENCODE) $(BLACKWELL_DEF) --use_fast_math $(LINEINFO) \
             -Xcompiler "-O3 -pthread -fopenmp -Wall -Wno-unused-parameter -Wno-sign-compare -ffile-prefix-map=$(CURDIR)=." \
             -Xptxas -v

EXTRA_LIB := -L$(CUDA_HOME)/lib64
RPATH_FLAGS := -Xlinker --disable-new-dtags -Xlinker '-rpath,$$ORIGIN/../cuda12/lib:/usr/local/cuda-12.8/lib64'
LDFLAGS  := $(EXTRA_LIB) $(RPATH_FLAGS) -lcublas -lcublasLt -lcuda $(CUDART_LIB) -lpthread -lgomp -ldl -lrt

BUILD_DIR := build
SRC_DIR   := src

CU_SRCS := \
	$(SRC_DIR)/weights.cu \
	$(SRC_DIR)/kernels/dense.cu \
	$(SRC_DIR)/kernels/hc4.cu \
	$(SRC_DIR)/kernels/ple.cu \
	$(SRC_DIR)/kernels/gdn.cu \
	$(SRC_DIR)/kernels/qsa.cu \
	$(SRC_DIR)/kernels/moe_nvfp4.cu \
	$(SRC_DIR)/kernels/dflash2.cu \
	$(SRC_DIR)/kernels/vision.cu \
	$(SRC_DIR)/kv_l2_cache.cu \
	$(SRC_DIR)/engine.cu \
	$(SRC_DIR)/http/pico_engine_runner.cu \
	$(SRC_DIR)/main.cu

CPP_SRCS := \
	$(SRC_DIR)/safetensors.cpp \
	$(SRC_DIR)/http/tokenizer.cpp \
	$(SRC_DIR)/http/qwen4_chat.cpp \
	$(SRC_DIR)/http/vision_prep.cpp \
	$(SRC_DIR)/http/metrics_store.cpp \
	$(SRC_DIR)/http/http_server.cpp

OBJS := $(patsubst $(SRC_DIR)/%.cu,$(BUILD_DIR)/%.o,$(CU_SRCS)) \
        $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))

TARGET := $(BUILD_DIR)/pico-qwen4

.PHONY: all clean dirs qwen4 muse muse-dirs test-loader test-antiloop test-spec-tree test-muse

all: muse

qwen4: dirs $(TARGET)

dirs:
	@mkdir -p $(BUILD_DIR)/kernels $(BUILD_DIR)/http

HDRS := $(wildcard $(SRC_DIR)/*.cuh $(SRC_DIR)/*.hpp $(SRC_DIR)/kernels/*.cuh)
HTTP_HDRS := $(wildcard $(SRC_DIR)/http/*.hpp $(SRC_DIR)/http/*.cuh)

$(BUILD_DIR)/http/%.o: $(SRC_DIR)/http/%.cu $(HDRS) $(HTTP_HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/http/%.o: $(SRC_DIR)/http/%.cpp $(HTTP_HDRS) | dirs
	$(CXX) $(CXXFLAGS) -fopenmp -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/main.o: $(SRC_DIR)/main.cu $(HDRS) $(HTTP_HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cu $(HDRS) | dirs
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -c $< -o $@

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp $(HDRS) | dirs
	$(CXX) $(CXXFLAGS) -fopenmp -I$(SRC_DIR) -c $< -o $@

$(TARGET): $(OBJS)
	$(NVCC) -ccbin $(CXX) $(GENCODE) $(OBJS) -o $@ $(LDFLAGS)

# Host-only unit test for safetensors index + PLE n-gram disk reader (runs on Mac or Thor)
test-loader: dirs $(SRC_DIR)/safetensors.cpp $(SRC_DIR)/test_loader.cpp
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) $(SRC_DIR)/safetensors.cpp $(SRC_DIR)/test_loader.cpp -o $(BUILD_DIR)/test_loader
	./$(BUILD_DIR)/test_loader

# Host-only unit test for Option 3 Anti-Loop Guardrails (DRY + ThinkLoopGuard)
test-antiloop: dirs $(SRC_DIR)/antiloop.hpp tests/test_antiloop.cpp
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) tests/test_antiloop.cpp -o $(BUILD_DIR)/test_antiloop
	./$(BUILD_DIR)/test_antiloop

# Host-only unit test for P1 Draft Vocab + P2 Suffix Automaton + P3 Expected-Gain Dynamic Tree Width
test-spec-tree: dirs $(SRC_DIR)/spec_tree.hpp tests/test_spec_tree.cpp
	$(CXX) $(CXXFLAGS) -I$(SRC_DIR) tests/test_spec_tree.cpp -o $(BUILD_DIR)/test_spec_tree
	./$(BUILD_DIR)/test_spec_tree
# ============================================================================
# Meta Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 Native sm_110a Target (build/pico-muse)
# ============================================================================
MUSE_DIR      := muse
MUSE_HDRS     := $(wildcard $(MUSE_DIR)/*.cuh $(MUSE_DIR)/*.hpp) $(SRC_DIR)/safetensors.hpp $(SRC_DIR)/http/security.hpp
MUSE_CU_SRCS  := $(MUSE_DIR)/weights.cu $(MUSE_DIR)/paged_kv.cu $(MUSE_DIR)/kernels.cu $(MUSE_DIR)/vision.cu $(MUSE_DIR)/engine.cu $(MUSE_DIR)/main.cu
MUSE_CU_OBJS  := $(patsubst $(MUSE_DIR)/%.cu,$(BUILD_DIR)/muse/%.o,$(MUSE_CU_SRCS))
MUSE_CPP_OBJS := $(BUILD_DIR)/safetensors.o $(BUILD_DIR)/muse/tokenizer.o $(BUILD_DIR)/muse/vision_prep.o $(BUILD_DIR)/muse/metrics_store.o
MUSE_TARGET   := $(BUILD_DIR)/pico-muse

muse-dirs:
	@mkdir -p $(BUILD_DIR)/muse

$(BUILD_DIR)/muse/%.o: $(MUSE_DIR)/%.cpp $(MUSE_HDRS) | muse-dirs
	$(CXX) $(CXXFLAGS) -fopenmp -I$(SRC_DIR) -I$(MUSE_DIR) -Ithird_party -c $< -o $@

$(BUILD_DIR)/muse/%.o: $(MUSE_DIR)/%.cu $(MUSE_HDRS) | muse-dirs
	$(NVCC) $(NVFLAGS) -ccbin $(CXX) -I$(SRC_DIR) -I$(MUSE_DIR) -Ithird_party -c $< -o $@

$(MUSE_TARGET): $(MUSE_CPP_OBJS) $(MUSE_CU_OBJS)
	$(NVCC) -ccbin $(CXX) $(GENCODE) $(MUSE_CPP_OBJS) $(MUSE_CU_OBJS) -o $@ $(EXTRA_LIB) $(RPATH_FLAGS) -Xlinker --no-as-needed -lcuda -Xlinker --as-needed -lcublas -lcublasLt $(CUDART_LIB) -lpthread -lgomp -ldl -lrt
	@echo "[cuobjdump] Checking $(MUSE_TARGET) register spills (LOCAL must be 0)..."
	@"$(CUOBJDUMP)" --dump-resource-usage $(MUSE_TARGET) > $(MUSE_TARGET).resusage
	@if grep -E "LOCAL:[1-9]" $(MUSE_TARGET).resusage; then echo "[0-spill] FAIL: register spill detected!"; exit 1; else echo "[0-spill] PASS (0 local spills across `grep -c "Function " $(MUSE_TARGET).resusage` kernels)"; fi

muse: muse-dirs $(MUSE_TARGET)

# Host-only unit tests (ASan+UBSan safe, runs on Mac or Thor without CUDA)
test-muse: muse-dirs $(MUSE_DIR)/tokenizer.cpp $(MUSE_DIR)/vision_prep.cpp $(MUSE_DIR)/chat_template.hpp $(MUSE_DIR)/muse_tree.hpp tests/test_muse.cpp
	$(CXX) -O1 -g -std=c++20 -Wall -Wextra -Wno-unused-parameter -fsanitize=address,undefined \
		-I$(SRC_DIR) -I$(MUSE_DIR) -Ithird_party \
		$(MUSE_DIR)/tokenizer.cpp $(MUSE_DIR)/vision_prep.cpp tests/test_muse.cpp -o $(BUILD_DIR)/muse/test_muse -lpthread
	./$(BUILD_DIR)/muse/test_muse

test-muse-gpu: muse-dirs $(BUILD_DIR)/muse/weights.o $(BUILD_DIR)/muse/paged_kv.o $(BUILD_DIR)/muse/kernels.o $(BUILD_DIR)/safetensors.o tests/test_muse_sm80_kernels.cu
	$(NVCC) $(NVFLAGS) -I$(SRC_DIR) -I$(MUSE_DIR) tests/test_muse_sm80_kernels.cu $(BUILD_DIR)/muse/weights.o $(BUILD_DIR)/muse/paged_kv.o $(BUILD_DIR)/muse/kernels.o $(BUILD_DIR)/safetensors.o -o $(BUILD_DIR)/muse/test_muse_sm80_kernels $(LDFLAGS)
	./$(BUILD_DIR)/muse/test_muse_sm80_kernels

clean:
	rm -rf $(BUILD_DIR)
