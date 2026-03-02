#include "../../hailort/hailort/libhailort/include/hailo/hailort.hpp"
#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <cstring>
#include <iostream>
#include <memory>

using namespace hailort;
const std::string HEF_PATH = "../dncnn_ch32_lite_rgb_376x496_alpha0_3.hef";
const std::string INPUT_IMAGE = "../20250113_0000.jpg";
const std::string OUTPUT_IMAGE = "../output_reconstructed.jpg";
const cv::Size TARGET_RESOLUTION(960, 720);

// =====================================================================
//     网络初始化结构体：保存已初始化的网络组和设备
// =====================================================================
struct InitializedNetwork {
    std::unique_ptr<VDevice> vdevice;
    std::shared_ptr<ConfiguredNetworkGroup> network_group;
    
    InitializedNetwork(std::unique_ptr<VDevice> vd, std::shared_ptr<ConfiguredNetworkGroup> ng)
        : vdevice(std::move(vd)), network_group(ng) {}
};

static inline cv::Rect ClampRect(const cv::Rect &r, int W, int H) {
    int x = std::max(0, r.x);
    int y = std::max(0, r.y);
    int w = std::min(r.width,  W - x);
    int h = std::min(r.height, H - y);
    return cv::Rect(x, y, w, h);
}

std::vector<cv::Mat> split_into_four(const cv::Mat &image)
{
    const int H = image.rows;
    const int W = image.cols;
    const int sub_h = 360;
    const int sub_w = 480;

    std::vector<cv::Mat> tiles(4);
    tiles[0] = image(ClampRect(cv::Rect(0, 0, sub_w + 16, sub_h + 16), W, H)).clone();
    tiles[1] = image(ClampRect(cv::Rect(0, H - sub_h - 16, sub_w + 16, sub_h + 16), W, H)).clone();
    tiles[2] = image(ClampRect(cv::Rect(W - sub_w - 16, 0, sub_w + 16, sub_h + 16), W, H)).clone();
    tiles[3] = image(ClampRect(cv::Rect(W - sub_w - 16, H - sub_h - 16, sub_w + 16, sub_h + 16), W, H)).clone();
    return tiles;
}

cv::Mat reconstruct_from_four(const std::vector<cv::Mat> &subs, const cv::Mat &original_image)
{
    const int H = original_image.rows;
    const int W = original_image.cols;
    const int sub_h = 360;
    const int sub_w = 480;
    
    // 创建原图的副本用于贴图
    cv::Mat result = original_image.clone();
    
    // 提取每块的有效区域（去掉重叠部分）
    cv::Mat sub1 = subs[0], sub2 = subs[1], sub3 = subs[2], sub4 = subs[3];
    
    // 左上角：output[0]的有效区域(0, 0, 480, 360) -> 原图的(0, 0, 480, 360)
    cv::Rect roi1(0, 0, sub_w, sub_h);
    cv::Mat valid1 = sub1(roi1);
    valid1.copyTo(result(ClampRect(roi1, W, H)));
    
    // 左下角：output[1]的有效区域(0, 16, 480, 360) -> 原图的(0, H - 360, 480, 360)
    cv::Rect roi2(0, H - sub_h, sub_w, sub_h);
    cv::Mat valid2 = sub2(cv::Rect(0, 16, sub_w, sub_h));
    valid2.copyTo(result(ClampRect(roi2, W, H)));
    
    // 右上角：output[2]的有效区域(16, 0, 480, 360) -> 原图的(W - 480, 0, 480, 360)
    cv::Rect roi3(W - sub_w, 0, sub_w, sub_h);
    cv::Mat valid3 = sub3(cv::Rect(16, 0, sub_w, sub_h));
    valid3.copyTo(result(ClampRect(roi3, W, H)));
    
    // 右下角：output[3]的有效区域(16, 16, 480, 360) -> 原图的(W - 480, H - 360, 480, 360)
    cv::Rect roi4(W - sub_w, H - sub_h, sub_w, sub_h);
    cv::Mat valid4 = sub4(cv::Rect(16, 16, sub_w, sub_h));
    valid4.copyTo(result(ClampRect(roi4, W, H)));
    
    return result;
}

cv::Mat infer_single_tile(const cv::Mat &tile, const std::shared_ptr<hailort::ConfiguredNetworkGroup> &network_group)
{
    auto input_vparams = network_group->make_input_vstream_params(false, HAILO_FORMAT_TYPE_FLOAT32,
                                                                 HAILO_DEFAULT_VSTREAM_TIMEOUT_MS,
                                                                 HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
    auto output_vparams = network_group->make_output_vstream_params(true, HAILO_FORMAT_TYPE_UINT8,
                                                                    HAILO_DEFAULT_VSTREAM_TIMEOUT_MS,
                                                                    HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");

    auto pipeline = InferVStreams::create(*network_group, input_vparams.value(), output_vparams.value());
    auto input_vstreams = pipeline->get_input_vstreams();
    auto output_vstreams = pipeline->get_output_vstreams();

    std::map<std::string, std::vector<uint8_t>> input_data, output_data;
    for (auto &v : input_vstreams)
        input_data[v.get().name()] = std::vector<uint8_t>(v.get().get_frame_size());
    for (auto &v : output_vstreams)
        output_data[v.get().name()] = std::vector<uint8_t>(v.get().get_frame_size());

    const auto &first_input = input_vstreams.front().get();
    auto &input_buf = input_data[first_input.name()];
    std::memcpy(input_buf.data(), tile.data, std::min(input_buf.size(), (size_t)tile.total() * sizeof(float) * tile.channels()));

    std::map<std::string, MemoryView> input_mem, output_mem;
    for (auto &v : input_vstreams)
        input_mem[v.get().name()] = MemoryView(input_data[v.get().name()].data(), input_data[v.get().name()].size());
    for (auto &v : output_vstreams)
        output_mem[v.get().name()] = MemoryView(output_data[v.get().name()].data(), output_data[v.get().name()].size());

    pipeline->infer(input_mem, output_mem, 1);

    const auto &first_output = output_vstreams.front().get();
    const auto &out_info = first_output.get_info();
    int h = out_info.shape.height;
    int w = out_info.shape.width;
    int c = out_info.shape.features;

    cv::Mat out_tile(h, w, CV_8UC3, output_data[first_output.name()].data());
    return out_tile.clone();
}


// =====================================================================
//     网络初始化函数：初始化设备并加载模型（只需调用一次）
// =====================================================================
std::unique_ptr<InitializedNetwork> initialize_network(
    int chosen_index,
    const std::string &hef_path = HEF_PATH
)
{
    // ===== 1. 扫描并选择设备 =====
    auto devices_result = hailort::Device::scan();
    if (!devices_result)
        throw std::runtime_error("Device scan failed");

    auto device_ids = devices_result.value();
    if (device_ids.empty())
        throw std::runtime_error("No Hailo devices found");

    if (chosen_index < 0 || static_cast<size_t>(chosen_index) >= device_ids.size())
        throw std::runtime_error("Invalid device index");

    std::vector<std::string> selected_devices = { device_ids[chosen_index] };
    auto vdevice = hailort::VDevice::create(selected_devices);
    if (!vdevice)
        throw std::runtime_error("Failed to create VDevice for chosen device");

    // ===== 2. 加载 HEF 模型并配置网络 =====
    auto hef = Hef::create(hef_path);
    if (!hef)
        throw std::runtime_error("Failed to load HEF file");

    auto configure_params = vdevice.value()->create_configure_params(hef.value());
    auto network_groups = vdevice.value()->configure(hef.value(), configure_params.value());
    auto network_group = network_groups->at(0);

    // ===== 3. 创建并返回初始化后的网络结构 =====
    return std::make_unique<InitializedNetwork>(
        std::move(vdevice.value()),
        network_group
    );
}

// =====================================================================
//     封装接口函数：输入图像 + 已初始化的网络 + [可选输出宽高] → 输出图像
// =====================================================================
cv::Mat run_inference_on_device(
    const cv::Mat &input_bgr,
    const InitializedNetwork &network,
    int output_width = 960,      // ✅ 默认输出宽度
    int output_height = 720      // ✅ 默认输出高度
)
{
    // ===== 【计时开始】 =====
    auto start = std::chrono::steady_clock::now();

    // ===== 1. 图像预处理（转换为模型所需的数据类型）=====
    cv::Mat input;
    input_bgr.convertTo(input, CV_32FC3);

    // ===== 2. 分块推理 + 拼接 =====
    auto tiles = split_into_four(input);
    std::vector<cv::Mat> outputs;
    for (auto &t : tiles)
        outputs.push_back(infer_single_tile(t, network.network_group));

    cv::Mat merged = reconstruct_from_four(outputs, input_bgr);

    // ===== 3. 输出后处理：resize 到指定宽高 =====
    if (merged.cols != output_width || merged.rows != output_height) {
        cv::Mat resized;
        cv::resize(merged, resized, cv::Size(output_width, output_height), 0, 0, cv::INTER_AREA);
        // ===== 【计时结束 + 打印总耗时】 =====
        auto end = std::chrono::steady_clock::now();
        double total_time = std::chrono::duration<double, std::milli>(end - start).count();
        std::cout << "[Denoise] Cost time: " << total_time << " ms" << std::endl;
        return resized;
    }

    // ===== 【计时结束 + 打印总耗时】 =====
    auto end = std::chrono::steady_clock::now();
    double total_time = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "[Denoise] Cost time: " << total_time << " ms" << std::endl;

    return merged;
}



// =====================================================================
//                        main 示例：接口调用（支持命令行参数）
// =====================================================================
int main(int argc, char* argv[])
{
    std::string input_image_path = INPUT_IMAGE;
    std::string output_image_path = OUTPUT_IMAGE;
    
    // 支持命令行参数：single_infer <input_image> [output_image]
    if (argc >= 2) {
        input_image_path = argv[1];
    }
    if (argc >= 3) {
        output_image_path = argv[2];
    }

    cv::Mat input = cv::imread(input_image_path);
    if (input.empty()) {
        std::cerr << "Failed to read input image: " << input_image_path << std::endl;
        return -1;
    }

    int device_index = 0;  // 这里手动选择设备编号
    int width = input.cols;  // 使用输入图像的尺寸
    int height = input.rows;
    
    try {
        // ===== 1. 初始化网络（只需调用一次）=====
        std::cout << "[Denoise] 正在初始化网络..." << std::endl;
        auto network = initialize_network(device_index);
        std::cout << "[Denoise] ✅ 网络初始化完成！" << std::endl;

        // ===== 2. 使用已初始化的网络进行推理（可以多次调用,节省初始化时间）=====
        cv::Mat result = run_inference_on_device(input, *network, width, height);
        cv::imwrite(output_image_path, result);
        std::cout << "[Denoise] ✅ Output saved to: " << output_image_path << std::endl;

        // ===== 示例：可以再次调用推理，无需重新初始化 =====
        // cv::Mat result2 = run_inference_on_device(input, *network, width, height);
        // cv::imwrite("../output_interface2.jpg", result2);
    }
    catch (const std::exception &e) {
        std::cerr << "[Denoise] ❌ Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
