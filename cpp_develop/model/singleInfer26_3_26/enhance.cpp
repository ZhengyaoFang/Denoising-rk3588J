#include "../../hailort/hailort/libhailort/include/hailo/hailort.hpp"
#include <opencv2/opencv.hpp>
#include <vector>
#include <map>
#include <cstring>
#include <iostream>
#include <memory>
#include <chrono>
#include <stdexcept>

using namespace hailort;

const std::string HEF_PATH = "../model_ft_512x512.hef";
const std::string INPUT_IMAGE = "../20250113_0000.jpg";
const std::string OUTPUT_IMAGE = "../output_enhanced.jpg";
constexpr int INPUT_SIZE = 512;
constexpr int OVERLAP = 16; // 输出空间像素（2x 后）

struct InitializedNetwork {
    std::unique_ptr<VDevice> vdevice;
    std::shared_ptr<ConfiguredNetworkGroup> network_group;

    InitializedNetwork(std::unique_ptr<VDevice> vd, std::shared_ptr<ConfiguredNetworkGroup> ng)
        : vdevice(std::move(vd)), network_group(ng) {}
};

static cv::Mat preprocess_crop(const cv::Mat &crop_bgr)
{
    cv::Mat crop_rgb;
    cv::cvtColor(crop_bgr, crop_rgb, cv::COLOR_BGR2RGB);
    cv::Mat crop_float;
    crop_rgb.convertTo(crop_float, CV_32FC3);
    return crop_float;
}

// 模型输出是量化后的 uint8，需按 (q - zp) * scale 还原到 [0,1] 再映射到 0~255，否则画面发灰
static cv::Mat postprocess_infer_result(const std::vector<uint8_t> &raw, int h, int w, int c,
                                        float qp_scale, float qp_zp)
{
    if (c != 3) {
        throw std::runtime_error("Only 3-channel output is supported");
    }
    cv::Mat rgb(h, w, CV_8UC3, const_cast<uint8_t*>(raw.data()));
    cv::Mat bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    const double gain = qp_scale * 255.0;
    cv::Mat out;
    bgr.convertTo(out, CV_8U, gain, -qp_zp * gain); // 自动截断到 0~255
    return out;
}

static std::vector<cv::Mat> get_four_corner_crops(const cv::Mat &image_bgr)
{
    const int h = image_bgr.rows;
    const int w = image_bgr.cols;
    if (w < INPUT_SIZE || h < INPUT_SIZE) {
        throw std::runtime_error("Input image size must be at least 512x512");
    }

    std::vector<cv::Mat> crops(4);
    crops[0] = image_bgr(cv::Rect(0, 0, INPUT_SIZE, INPUT_SIZE)).clone();                    // tl
    crops[1] = image_bgr(cv::Rect(w - INPUT_SIZE, 0, INPUT_SIZE, INPUT_SIZE)).clone();        // tr
    crops[2] = image_bgr(cv::Rect(0, h - INPUT_SIZE, INPUT_SIZE, INPUT_SIZE)).clone();        // bl
    crops[3] = image_bgr(cv::Rect(w - INPUT_SIZE, h - INPUT_SIZE, INPUT_SIZE, INPUT_SIZE)).clone(); // br
    return crops;
}

static cv::Mat infer_single_tile(const cv::Mat &tile_bgr, const std::shared_ptr<ConfiguredNetworkGroup> &network_group)
{
    auto input_vparams = network_group->make_input_vstream_params(
        false, HAILO_FORMAT_TYPE_FLOAT32, HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
    auto output_vparams = network_group->make_output_vstream_params(
        true, HAILO_FORMAT_TYPE_UINT8, HAILO_DEFAULT_VSTREAM_TIMEOUT_MS, HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
    if (!input_vparams || !output_vparams) {
        throw std::runtime_error("Failed to create vstream params");
    }

    auto pipeline = InferVStreams::create(*network_group, input_vparams.value(), output_vparams.value());
    if (!pipeline) {
        throw std::runtime_error("Failed to create infer pipeline");
    }

    auto input_vstreams = pipeline->get_input_vstreams();
    auto output_vstreams = pipeline->get_output_vstreams();
    if (input_vstreams.empty() || output_vstreams.empty()) {
        throw std::runtime_error("Invalid vstreams");
    }

    std::map<std::string, std::vector<uint8_t>> input_data, output_data;
    for (auto &v : input_vstreams) {
        input_data[v.get().name()] = std::vector<uint8_t>(v.get().get_frame_size());
    }
    for (auto &v : output_vstreams) {
        output_data[v.get().name()] = std::vector<uint8_t>(v.get().get_frame_size());
    }

    cv::Mat tile_float = preprocess_crop(tile_bgr);
    const auto &first_input = input_vstreams.front().get();
    auto &input_buf = input_data[first_input.name()];
    const size_t src_bytes = tile_float.total() * tile_float.elemSize();
    std::memcpy(input_buf.data(), tile_float.data, std::min(input_buf.size(), src_bytes));

    std::map<std::string, MemoryView> input_mem, output_mem;
    for (auto &v : input_vstreams) {
        auto &buf = input_data[v.get().name()];
        input_mem[v.get().name()] = MemoryView(buf.data(), buf.size());
    }
    for (auto &v : output_vstreams) {
        auto &buf = output_data[v.get().name()];
        output_mem[v.get().name()] = MemoryView(buf.data(), buf.size());
    }

    auto status = pipeline->infer(input_mem, output_mem, 1);
    if (HAILO_SUCCESS != status) {
        throw std::runtime_error("Infer failed");
    }

    const auto &first_output = output_vstreams.front().get();
    const auto &out_info = first_output.get_info();
    const int out_h = out_info.shape.height;
    const int out_w = out_info.shape.width;
    const int out_c = out_info.shape.features;
    return postprocess_infer_result(output_data[first_output.name()], out_h, out_w, out_c,
                                    out_info.quant_info.qp_scale, out_info.quant_info.qp_zp);
}

static void place_patch_with_overlap(cv::Mat &canvas, const cv::Mat &patch, int corner, int overlap)
{
    const int out_w = canvas.cols;
    const int out_h = canvas.rows;
    const int pw = patch.cols;
    const int ph = patch.rows;

    int x0 = 0;
    int y0 = 0;
    if (corner == 1 || corner == 3) x0 = out_w - pw; // tr, br
    if (corner == 2 || corner == 3) y0 = out_h - ph; // bl, br

    const int trim_left = (corner == 1 || corner == 3) ? overlap : 0;
    const int trim_right = (corner == 0 || corner == 2) ? overlap : 0;
    const int trim_top = (corner == 2 || corner == 3) ? overlap : 0;
    const int trim_bottom = (corner == 0 || corner == 1) ? overlap : 0;

    const cv::Rect src_roi(
        trim_left,
        trim_top,
        pw - trim_left - trim_right,
        ph - trim_top - trim_bottom
    );
    const cv::Rect dst_roi(
        x0 + trim_left,
        y0 + trim_top,
        src_roi.width,
        src_roi.height
    );

    patch(src_roi).copyTo(canvas(dst_roi));
}

std::unique_ptr<InitializedNetwork> initialize_network(int chosen_index, const std::string &hef_path = HEF_PATH)
{
    auto devices_result = hailort::Device::scan();
    if (!devices_result) {
        throw std::runtime_error("Device scan failed");
    }
    auto device_ids = devices_result.value();
    if (device_ids.empty()) {
        throw std::runtime_error("No Hailo devices found");
    }
    if (chosen_index < 0 || static_cast<size_t>(chosen_index) >= device_ids.size()) {
        throw std::runtime_error("Invalid device index");
    }

    std::vector<std::string> selected_devices = {device_ids[chosen_index]};
    auto vdevice = hailort::VDevice::create(selected_devices);
    if (!vdevice) {
        throw std::runtime_error("Failed to create VDevice");
    }

    auto hef = Hef::create(hef_path);
    if (!hef) {
        throw std::runtime_error("Failed to load HEF file");
    }

    auto configure_params = vdevice.value()->create_configure_params(hef.value());
    if (!configure_params) {
        throw std::runtime_error("Failed to create configure params");
    }
    auto network_groups = vdevice.value()->configure(hef.value(), configure_params.value());
    if (!network_groups || network_groups->empty()) {
        throw std::runtime_error("Failed to configure network");
    }
    auto network_group = network_groups->at(0);

    return std::make_unique<InitializedNetwork>(std::move(vdevice.value()), network_group);
}

cv::Mat run_inference_on_device(const cv::Mat &input_bgr, const InitializedNetwork &network)
{
    auto start = std::chrono::steady_clock::now();

    const int in_w = input_bgr.cols;
    const int in_h = input_bgr.rows;
    const int final_out_w = in_w * 2;
    const int final_out_h = in_h * 2;

    cv::Mat input_2x;
    cv::resize(input_bgr, input_2x, cv::Size(final_out_w, final_out_h), 0, 0, cv::INTER_CUBIC);

    // 小图自动放大到至少 512 再进行四角推理
    cv::Mat infer_input = input_bgr;
    if (input_bgr.cols < INPUT_SIZE || input_bgr.rows < INPUT_SIZE) {
        const int infer_w = std::max(input_bgr.cols, INPUT_SIZE);
        const int infer_h = std::max(input_bgr.rows, INPUT_SIZE);
        cv::resize(input_bgr, infer_input, cv::Size(infer_w, infer_h), 0, 0, cv::INTER_CUBIC);
        std::cout << "[Enhance] Input is smaller than 512, auto-upscaled to "
                  << infer_w << "x" << infer_h << " for inference" << std::endl;
    }

    const int infer_out_w = infer_input.cols * 2;
    const int infer_out_h = infer_input.rows * 2;
    cv::Mat infer_input_2x;
    cv::resize(infer_input, infer_input_2x, cv::Size(infer_out_w, infer_out_h), 0, 0, cv::INTER_CUBIC);
    cv::Mat fused_output = infer_input_2x.clone();

    auto crops = get_four_corner_crops(infer_input); // tl tr bl br

    std::vector<cv::Mat> outputs;
    outputs.reserve(4);
    for (const auto &crop : crops) {
        outputs.push_back(infer_single_tile(crop, network.network_group));
    }

    for (int i = 0; i < 4; ++i) {
        place_patch_with_overlap(fused_output, outputs[i], i, OVERLAP);
    }

    // 保证最终输出仍然是“原图的 2x”
    if (fused_output.cols != final_out_w || fused_output.rows != final_out_h) {
        cv::resize(fused_output, fused_output, cv::Size(final_out_w, final_out_h), 0, 0, cv::INTER_CUBIC);
    }

    auto end = std::chrono::steady_clock::now();
    const double total_time = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "[Enhance] Cost time: " << total_time << " ms" << std::endl;
    return fused_output;
}

int main(int argc, char* argv[])
{
    std::string input_image_path = INPUT_IMAGE;
    std::string output_image_path = OUTPUT_IMAGE;
    if (argc >= 2) input_image_path = argv[1];
    if (argc >= 3) output_image_path = argv[2];

    cv::Mat input = cv::imread(input_image_path);
    if (input.empty()) {
        std::cerr << "Failed to read input image: " << input_image_path << std::endl;
        return -1;
    }

    try {
        std::cout << "[Enhance] 正在初始化网络..." << std::endl;
        auto network = initialize_network(0);
        std::cout << "[Enhance] ✅ 网络初始化完成！" << std::endl;

        cv::Mat result = run_inference_on_device(input, *network);
        if (!cv::imwrite(output_image_path, result)) {
            std::cerr << "Failed to save output image: " << output_image_path << std::endl;
            return -1;
        }
        std::cout << "[Enhance] ✅ Output saved to: " << output_image_path << std::endl;
    } catch (const std::exception &e) {
        std::cerr << "[Enhance] ❌ Error: " << e.what() << std::endl;
        return -1;
    }

    return 0;
}
