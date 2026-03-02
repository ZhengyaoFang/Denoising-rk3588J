#!/bin/bash
# ===============================================================
# Hailo 单帧推理 C++ 示例自动构建与运行脚本（管道处理：去噪 -> 增强）
# 适配环境: Firefly RK3588J + Ubuntu + HailoRT SDK + OpenCV
# ===============================================================

# 1. 基本配置
PROJECT_NAME="single_infer"
ENHANCE_NAME="enhance"
SRC_FILE="single_infer.cpp"
ENHANCE_FILE="enhance.cpp"
BUILD_DIR="./build"
ENHANCE_HEF="enhance.hef"
INPUT_IMAGE="20250113_0000.jpg"
DENOISE_OUTPUT="output_denoised.jpg"
ENHANCE_OUTPUT="output_enhanced.jpg"

# 2. 路径检查
if [ ! -f "$SRC_FILE" ]; then
    echo "❌ 源文件未找到: $SRC_FILE"
    exit 1
fi

if [ ! -f "$ENHANCE_FILE" ]; then
    echo "❌ 增强源文件未找到: $ENHANCE_FILE"
    exit 1
fi

if [ ! -f "$ENHANCE_HEF" ]; then
    echo "❌ 增强 HEF 模型文件未找到: $ENHANCE_HEF"
    exit 1
fi

if [ ! -f "$INPUT_IMAGE" ]; then
    echo "❌ 输入图像未找到: $INPUT_IMAGE"
    exit 1
fi

# 3. 环境变量（如 HailoRT 未全局安装时需手动指定）
export HAILORT_DIR="../../hailort/hailort"
export OpenCV_DIR="/usr/lib/aarch64-linux-gnu/cmake/opencv4"

if [ ! -d "$HAILORT_DIR" ]; then
    echo "⚠️  未找到 HailoRT SDK，请检查路径: $HAILORT_DIR"
fi

# 4. 创建构建目录
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit

# 5. 生成 CMake 构建系统
echo "🚀 运行 CMake 配置..."
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DHAILORT_DIR="$HAILORT_DIR"

# 6. 编译
echo "⚙️  开始编译..."
make -j$(nproc)
if [ $? -ne 0 ]; then
    echo "❌ 编译失败"
    exit 1
fi

# 7. 运行推理程序（管道处理：去噪 -> 增强）
echo "🎬 开始推理管道处理..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 1/2: 去噪处理 (single_infer)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
./${PROJECT_NAME} "../${INPUT_IMAGE}" "../${DENOISE_OUTPUT}"
if [ $? -ne 0 ]; then
    echo "❌ 去噪处理失败"
    exit 1
fi

# 检查去噪输出是否存在
if [ ! -f "../${DENOISE_OUTPUT}" ]; then
    echo "❌ 去噪输出文件未找到: ${DENOISE_OUTPUT}"
    exit 1
fi

echo "✅ 去噪处理完成，输出: ${DENOISE_OUTPUT}"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "步骤 2/2: 图像增强处理 (enhance)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
./${ENHANCE_NAME} "../${DENOISE_OUTPUT}" "../${ENHANCE_OUTPUT}"
if [ $? -ne 0 ]; then
    echo "❌ 图像增强处理失败"
    exit 1
fi

echo "✅ 图像增强处理完成，输出: ${ENHANCE_OUTPUT}"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ 管道处理完成！"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "输入图像: ${INPUT_IMAGE}"
echo "去噪输出: ${DENOISE_OUTPUT}"
echo "增强输出: ${ENHANCE_OUTPUT}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 8. 自动查看输出结果
if command -v feh >/dev/null 2>&1; then
    echo "🖼️  打开结果预览..."
    feh "../${ENHANCE_OUTPUT}" &
else
    echo "ℹ️  可使用以下命令查看结果:"
    echo "    feh ../${ENHANCE_OUTPUT}"
fi
