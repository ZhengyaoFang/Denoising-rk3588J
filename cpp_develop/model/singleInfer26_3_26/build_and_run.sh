#!/bin/bash
# ===============================================================
# Hailo C++ enhance (single stage) build and run script
# Target: singleInfer26_3_26/enhance.cpp
# ===============================================================

set -e

# 1. Basic config
ENHANCE_NAME="enhance"
ENHANCE_FILE="enhance.cpp"
BUILD_DIR="./build"
ENHANCE_HEF="model_ft_512x512.hef"
INPUT_IMAGE="src.jpg"
ENHANCE_OUTPUT="src_enhanced.jpg"

# 2. Path checks
if [ ! -f "$ENHANCE_FILE" ]; then
    echo "ERROR: source file not found: $ENHANCE_FILE"
    exit 1
fi

if [ ! -f "$ENHANCE_HEF" ]; then
    echo "ERROR: HEF model file not found: $ENHANCE_HEF"
    exit 1
fi

if [ ! -f "$INPUT_IMAGE" ]; then
    echo "ERROR: input image not found: $INPUT_IMAGE"
    exit 1
fi

# 3. Environment variables
export HAILORT_DIR="../../hailort/hailort"
export OpenCV_DIR="/usr/lib/aarch64-linux-gnu/cmake/opencv4"

if [ ! -d "$HAILORT_DIR" ]; then
    echo "WARN: HailoRT SDK path not found: $HAILORT_DIR"
fi

# 4. Create build dir
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

# 5. Configure CMake
echo "Running CMake configure..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DHAILORT_DIR="$HAILORT_DIR"

# 6. Build
echo "Building..."
make -j"$(nproc)"

# 7. Run enhance
echo "Running enhance..."
./"${ENHANCE_NAME}" "../${INPUT_IMAGE}" "../${ENHANCE_OUTPUT}"

if [ ! -f "../${ENHANCE_OUTPUT}" ]; then
    echo "ERROR: output image not generated: ${ENHANCE_OUTPUT}"
    exit 1
fi

echo "Done."
echo "Input : ${INPUT_IMAGE}"
echo "Output: ${ENHANCE_OUTPUT}"

# 8. Optional preview
if command -v feh >/dev/null 2>&1; then
    feh "../${ENHANCE_OUTPUT}" &
fi
