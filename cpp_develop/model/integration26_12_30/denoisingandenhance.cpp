#include "denoisingandenhance.h"

#if DENOISING_SUPPORT || ENHANCE_SUPPORT || PHOTO_DENOISING_SUPPORT || PHOTO_ENHANCE_SUPPORT
#include "utils.h"
#include <QDebug>

// ============================================================================
// v3 (2026-12-30) 修改说明：
//   0428 版把“去噪”和“增强”统一成了增强模型的 512x512 四角裁切 + 2x 输出逻辑，
//   但去噪模型「去噪-Edge」的输入是 376x496（H x W）、输出与输入同尺寸（1x）、
//   通道顺序为 BGR；增强模型「增强-512」输入 512x512、输出 2x、RGB，两者处理流程不同。
//   v3 按 effect_type 分发：
//     - DENOISING_EFFECT : 960x720 → split_into_four(376x496, 16px 重叠) → 推理 → reconstruct_from_four → 1x
//     - ENHANCE_EFFECT   : 原 0428 逻辑（512x512 四角裁切，2x 输出，RGB）
//   0428 的 pipeline 复用 / 超时重建 / 全局锁 / 快速退出等修复全部保留。
//   板端实测（RK3588 + Hailo-8，HailoRT 4.18.0）后另外修正：
//     - 增强输出补上反量化，解决画面发灰、像蒙了一层的问题
//     - 去噪 4 块一次提交、输入改为 uint8
//     - 两根加速棒并行处理预览帧，结果按采集顺序输出；拍照增强只占用其中一根
//     - 全局对象不再参与退出析构，解决程序退出时的偶发段错误
// ============================================================================
constexpr int INPUT_SIZE = 512;   // 增强模型输入边长
constexpr int OVERLAP = 32;       // 增强：输出空间像素（2x 后）
constexpr int DENOISE_W = 960;    // 去噪：整帧工作分辨率（4 块 480x360 + 16px padding = 496x376）
constexpr int DENOISE_H = 720;
constexpr size_t MAX_DEVICES = 2; // 最多使用的 Hailo-8 加速棒数量

// 模型文件路径（v3 起统一使用中性文件名，请把所选模型拷贝/重命名为以下文件名，或直接修改此处）
//   去噪-Edge 四档强度（0.3 / 0.5 / 0.8 / 1.0）任选其一 → denoise_edge.hef
//   增强-512                                       → enhance_512.hef
static const char *DENOISE_HEF_PATH = "./denoise_edge.hef";
static const char *ENHANCE_HEF_PATH = "./enhance_512.hef";

namespace DenoisingAndEnhance
{
    // v3：每根 Hailo-8 加速棒一份资源，各有自己的互斥锁（拍照与预览可分别使用不同的加速棒）
    struct HailoDevice {
        std::string id;
        std::shared_ptr<hailort::VDevice> vdevice;
        std::shared_ptr<hailort::ConfiguredNetworkGroup> denoise_ng;
        std::shared_ptr<hailort::ConfiguredNetworkGroup> enhance_ng;
        std::mutex mtx;
        std::shared_ptr<hailort::ConfiguredNetworkGroup> &ng(int effect_type) {
            return (effect_type == ENHANCE_EFFECT) ? enhance_ng : denoise_ng;
        }
    };
    // 有意不析构（由操作系统在进程退出时回收）。若作为普通全局变量，它会晚于 libhailort
    // 内部静态对象析构，程序退出时偶发段错误（板端实测复现）。
    static auto &g_devices = *new std::vector<std::unique_ptr<HailoDevice>>();
    static std::once_flag g_init_flag;

    cv::Rect ClampRect(const cv::Rect &r, int W, int H) {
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

    // use_rgb=true：增强模型（BGR→RGB）；use_rgb=false：去噪模型（直接 BGR，与 Python demo 一致）
    // 两个模型的输入量化参数均为 scale=1、zp=0，可直接送 uint8，省去 float 转换
    cv::Mat preprocess_crop(const cv::Mat &crop_bgr, bool use_rgb)
    {
        cv::Mat out;
        if (use_rgb) {
            cv::cvtColor(crop_bgr, out, cv::COLOR_BGR2RGB);
        } else {
            out = crop_bgr.isContinuous() ? crop_bgr : crop_bgr.clone();
        }
        return out;
    }

    // 模型输出是量化后的 uint8，需按 (q - zp) * scale 还原到 [0,1] 再映射到 0~255。
    // 增强模型 scale=0.00491、zp=18，缺少这一步时黑位变 18、白位只到约 222，画面发灰、像蒙了一层。
    // 去噪模型 scale=1/255、zp=0，还原前后数值相同。
    cv::Mat postprocess_infer_result(const uint8_t *raw, int h, int w, int c, bool use_rgb,
                                     float qp_scale, float qp_zp)
    {
        if (c != 3) {
            throw std::runtime_error("Only 3-channel output is supported");
        }
        cv::Mat view(h, w, CV_8UC3, const_cast<uint8_t*>(raw));
        cv::Mat out;
        if (use_rgb) {
            cv::cvtColor(view, out, cv::COLOR_RGB2BGR);
        } else {
            out = view.clone();
        }
        const double gain = qp_scale * 255.0;
        if (std::abs(gain - 1.0) > 1e-3 || qp_zp != 0.0f) {
            out.convertTo(out, -1, gain, -qp_zp * gain);   // 自动截断到 0~255
        }
        return out;
    }

    std::vector<cv::Mat> get_four_corner_crops(const cv::Mat &image_bgr)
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

    // v3：一次提交多块（同尺寸），让加速棒连续处理，避免逐块往返等待
    std::vector<cv::Mat> infer_tiles(const std::vector<cv::Mat> &tiles_bgr,
                                     hailort::InferVStreams &pipeline,
                                     bool use_rgb)
    {
        auto input_vstreams = pipeline.get_input_vstreams();
        auto output_vstreams = pipeline.get_output_vstreams();
        if (input_vstreams.size() != 1 || output_vstreams.size() != 1 || tiles_bgr.empty()) {
            throw std::runtime_error("Invalid vstreams or empty input");
        }
        auto &in = input_vstreams.front().get();
        auto &out = output_vstreams.front().get();
        const size_t n = tiles_bgr.size();
        const size_t in_size = in.get_frame_size();
        const size_t out_size = out.get_frame_size();

        std::vector<uint8_t> in_buf(in_size * n), out_buf(out_size * n);
        for (size_t i = 0; i < n; ++i) {
            cv::Mat t = preprocess_crop(tiles_bgr[i], use_rgb);
            const size_t bytes = t.total() * t.elemSize();
            // 尺寸不匹配直接报错，避免“截断拷贝”造成的静默花图
            if (bytes != in_size) {
                const auto shape = in.get_info().shape;
                throw std::runtime_error("Tile size mismatch: tile=" + std::to_string(t.cols) + "x" +
                                         std::to_string(t.rows) + ", model expects " +
                                         std::to_string(shape.width) + "x" + std::to_string(shape.height));
            }
            std::memcpy(in_buf.data() + i * in_size, t.data, bytes);
        }

        std::map<std::string, hailort::MemoryView> in_mem, out_mem;
        in_mem[in.name()] = hailort::MemoryView(in_buf.data(), in_buf.size());
        out_mem[out.name()] = hailort::MemoryView(out_buf.data(), out_buf.size());
        if (HAILO_SUCCESS != pipeline.infer(in_mem, out_mem, n)) {
            throw std::runtime_error("Infer failed");
        }

        const auto info = out.get_info();
        std::vector<cv::Mat> results;
        results.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            results.push_back(postprocess_infer_result(out_buf.data() + i * out_size,
                                                       info.shape.height, info.shape.width, info.shape.features,
                                                       use_rgb, info.quant_info.qp_scale, info.quant_info.qp_zp));
        }
        return results;
    }

    void place_patch_with_overlap(cv::Mat &canvas, const cv::Mat &patch, int corner, int overlap)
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

    cv::Mat reconstruct_from_four(const std::vector<cv::Mat> &subs, const cv::Mat &original_bgr)
    {
        const int H = original_bgr.rows;
        const int W = original_bgr.cols;
        const int sub_h = 360;
        const int sub_w = 480;

        // 创建原图的副本用于贴图
        cv::Mat result = original_bgr.clone();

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

    // ------------------------------------------------------------------------
    // v3：整帧去噪（1x）。输入任意尺寸 BGR，内部缩放到 960x720 分 4 块推理，
    //     输出与输入同尺寸的 BGR。quit 非空且被置位时返回空 Mat。
    // ------------------------------------------------------------------------
    cv::Mat run_denoise_frame(const cv::Mat &bgr,
                              hailort::InferVStreams &pipeline,
                              const std::atomic<bool> *quit)
    {
        cv::Mat work = bgr;
        if (bgr.cols != DENOISE_W || bgr.rows != DENOISE_H) {
            cv::resize(bgr, work, cv::Size(DENOISE_W, DENOISE_H), 0, 0, cv::INTER_AREA);
        }

        if (quit && quit->load()) return cv::Mat();
        auto outputs = infer_tiles(split_into_four(work), pipeline, /*use_rgb=*/false);   // 4 x (376x496)

        cv::Mat merged = reconstruct_from_four(outputs, work);   // 960x720
        if (merged.size() != bgr.size()) {
            cv::resize(merged, merged, bgr.size(), 0, 0, cv::INTER_LINEAR);
        }
        return merged;
    }

    // ------------------------------------------------------------------------
    // v3：整帧增强（2x 超分）。即 0428 版逻辑，封装为函数。输出为输入的 2 倍尺寸。
    // ------------------------------------------------------------------------
    cv::Mat run_enhance_frame(const cv::Mat &bgr,
                              hailort::InferVStreams &pipeline,
                              const std::atomic<bool> *quit)
    {
        const int final_out_w = bgr.cols * 2;
        const int final_out_h = bgr.rows * 2;

        cv::Mat infer_input = bgr;
        if (bgr.cols < INPUT_SIZE || bgr.rows < INPUT_SIZE) {
            const int infer_w = std::max(bgr.cols, INPUT_SIZE);
            const int infer_h = std::max(bgr.rows, INPUT_SIZE);
            cv::resize(bgr, infer_input, cv::Size(infer_w, infer_h), 0, 0, cv::INTER_CUBIC);
        }

        cv::Mat fused_output;
        cv::resize(infer_input, fused_output, cv::Size(infer_input.cols * 2, infer_input.rows * 2), 0, 0, cv::INTER_CUBIC);

        auto crops = get_four_corner_crops(infer_input);   // tl tr bl br
        std::vector<cv::Mat> outputs;
        outputs.reserve(4);
        for (const auto &c : crops) {
            if (quit && quit->load()) return cv::Mat();
            // 增强逐块提交：单块约 0.5 s，块间检查 quit，保证关闭及时
            outputs.push_back(infer_tiles({c}, pipeline, /*use_rgb=*/true).front());
        }
        for (int i = 0; i < 4; ++i) {
            place_patch_with_overlap(fused_output, outputs[i], i, OVERLAP);
        }

        if (fused_output.cols != final_out_w || fused_output.rows != final_out_h) {
            cv::resize(fused_output, fused_output, cv::Size(final_out_w, final_out_h), 0, 0, cv::INTER_CUBIC);
        }
        return fused_output;
    }

    static std::shared_ptr<hailort::ConfiguredNetworkGroup> load_model(hailort::VDevice &vdevice, const std::string &path)
    {
        auto hef = hailort::Hef::create(path);
        if (!hef) {
            std::cerr << "Failed to create HEF from " << path << ": " << hef.status() << std::endl;
            return nullptr;
        }
        auto params = vdevice.create_configure_params(hef.value());
        if (!params) {
            std::cerr << "create_configure_params failed for " << path << ": " << params.status() << std::endl;
            return nullptr;
        }
        auto ngs = vdevice.configure(hef.value(), params.value());
        if (!ngs || ngs.value().empty()) {
            std::cerr << "configure failed for " << path << ": " << ngs.status() << std::endl;
            return nullptr;
        }
        return ngs.value()[0];
    }

    // 扫描并初始化全部加速棒（最多 MAX_DEVICES 根），每根都加载去噪、增强两个模型
    static bool lazy_init_resources() {
        static bool s_init_ok = false;
        std::call_once(g_init_flag, []() {
            auto ids = hailort::Device::scan();
            if (!ids) {
                std::cerr << "Device scan failed: " << ids.status() << std::endl;
                return;
            }
            for (const auto &id : ids.value()) {
                if (g_devices.size() >= MAX_DEVICES) break;
                auto vdevice = hailort::VDevice::create(std::vector<std::string>{id});
                if (!vdevice) {
                    std::cerr << "Failed to create VDevice " << id << ": " << vdevice.status() << std::endl;
                    continue;
                }
                auto dev = std::make_unique<HailoDevice>();
                dev->id = id;
                dev->vdevice = std::move(vdevice.value());
                dev->denoise_ng = load_model(*dev->vdevice, DENOISE_HEF_PATH);
                dev->enhance_ng = load_model(*dev->vdevice, ENHANCE_HEF_PATH);
                if (dev->denoise_ng || dev->enhance_ng) {
                    std::cout << "Hailo device ready: " << id << std::endl;
                    g_devices.push_back(std::move(dev));
                }
            }
            if (g_devices.empty()) std::cerr << "No usable Hailo devices" << std::endl;
            s_init_ok = !g_devices.empty();
        });
        return s_init_ok;
    }

    // 为 snapshot 创建临时 pipeline（拍照场景，非高频调用）
    static std::unique_ptr<hailort::InferVStreams> create_pipeline(
        const std::shared_ptr<hailort::ConfiguredNetworkGroup> &ng)
    {
        auto input_vparams = ng->make_input_vstream_params(true, HAILO_FORMAT_TYPE_UINT8,
                                                           HAILO_DEFAULT_VSTREAM_TIMEOUT_MS,
                                                           HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
        auto output_vparams = ng->make_output_vstream_params(true, HAILO_FORMAT_TYPE_UINT8,
                                                             HAILO_DEFAULT_VSTREAM_TIMEOUT_MS,
                                                             HAILO_DEFAULT_VSTREAM_QUEUE_SIZE, "");
        if (!input_vparams || !output_vparams) {
            return nullptr;
        }
        auto pipeline = hailort::InferVStreams::create(*ng, input_vparams.value(), output_vparams.value());
        if (!pipeline) {
            return nullptr;
        }
        return std::make_unique<hailort::InferVStreams>(std::move(pipeline.value()));
    }

    //拍照
    cv::Mat effect_snapshot_sync(const cv::Mat& input_frame, int output_width, int output_height, int effect_type, bool isYuv)
    {
        if (input_frame.empty()) {
            return input_frame;
        }

        if (!lazy_init_resources()) {
            return input_frame;
        }

        // 选一根加载了所需模型的加速棒：优先取空闲的，都忙则等待最后一根
        HailoDevice *dev = nullptr;
        std::unique_lock<std::mutex> dev_lock;
        for (auto it = g_devices.rbegin(); it != g_devices.rend() && !dev_lock.owns_lock(); ++it) {
            if (!(*it)->ng(effect_type)) continue;
            if (!dev) dev = it->get();
            std::unique_lock<std::mutex> l((*it)->mtx, std::try_to_lock);
            if (l.owns_lock()) { dev = it->get(); dev_lock = std::move(l); }
        }
        if (!dev) {
            std::cerr << "Required network group not loaded for effect type " << effect_type << std::endl;
            return input_frame;
        }
        if (!dev_lock.owns_lock()) dev_lock = std::unique_lock<std::mutex>(dev->mtx);

        // 为拍照创建一次 pipeline（拍照是低频操作）
        auto pipeline = create_pipeline(dev->ng(effect_type));
        if (!pipeline) {
            std::cerr << "Photo: failed to create pipeline" << std::endl;
            return input_frame;
        }

        // ── 1. 统一转换为 BGR ───────────────────────────────────────
        cv::Mat bgr_original;
        if (isYuv) {
            cv::cvtColor(input_frame, bgr_original, cv::COLOR_YUV2BGR_NV12);
        } else {
            if (input_frame.channels() == 4) {
                cv::cvtColor(input_frame, bgr_original, cv::COLOR_BGRA2BGR);
            }
            else if (input_frame.channels() == 3) {
                bgr_original = input_frame.clone();
            }
        }

        if (bgr_original.channels() != 3 || bgr_original.depth() != CV_8U) {
            std::cerr << "Input after conversion is not 3-channel CV_8UC3" << std::endl;
            return input_frame;
        }

        // ── 2. v3：按模型类型分发 ─────────────────────────────────
        cv::Mat processed;
        try {
            if (effect_type == DENOISING_EFFECT) {
                processed = run_denoise_frame(bgr_original, *pipeline, nullptr);   // 1x
            } else {
                processed = run_enhance_frame(bgr_original, *pipeline, nullptr);   // 2x
            }
        } catch (const std::exception &e) {
            std::cerr << "Photo: inference exception: " << e.what() << std::endl;
            return input_frame;
        }
        if (processed.empty()) {
            return input_frame;
        }

        // ── 3. 缩放到调用方需要的输出尺寸 ───────────────────────────
        //   增强（2x）若想保留超分细节，请传入 output_width = 2*W、output_height = 2*H
        cv::Mat final_output = processed;
        if (output_width > 0 && output_height > 0 &&
            (processed.cols != output_width || processed.rows != output_height)) {
            cv::resize(processed, final_output, cv::Size(output_width, output_height), 0, 0, cv::INTER_AREA);
        }

        if (isYuv) {
            return Utils::I420::bgr2nv12(final_output);
        }

        return final_output;
    }
}


#if DENOISING_SUPPORT || ENHANCE_SUPPORT
//相机数据预览去噪增强
EffectAsync::EffectAsync() {

}

EffectAsync::~EffectAsync() {
    stop();
}

bool EffectAsync::initWork(int effect_type)
{
    stop();   // 防御性：先确保旧线程彻底退出

    if (effect_type != DENOISING_EFFECT && effect_type != ENHANCE_EFFECT) {
        std::cerr << "EffectAsync: unknown effect_type " << effect_type << "\n";
        return false;
    }
    effectType = effect_type;
    paused.store(false);
    {
        std::lock_guard<std::mutex> lock(mtx);
        tasks.clear();
        results.clear();
        next_seq = 0;
        last_output_seq = -1;
    }

    if (!DenoisingAndEnhance::lazy_init_resources()) {
        return false;
    }

    // 每根加速棒一个 lane：预创建 pipeline，后续推理复用
    for (size_t i = 0; i < DenoisingAndEnhance::g_devices.size(); ++i) {
        auto &dev = *DenoisingAndEnhance::g_devices[i];
        if (!dev.ng(effectType)) continue;
        auto lane = std::make_unique<Lane>();
        lane->device_index = i;
        std::lock_guard<std::mutex> lock(dev.mtx);
        lane->pipeline = DenoisingAndEnhance::create_pipeline(dev.ng(effectType));
        if (!lane->pipeline) {
            std::cerr << "EffectAsync: failed to create pipeline on " << dev.id << "\n";
            continue;
        }
        lanes.push_back(std::move(lane));
    }
    if (lanes.empty()) {
        std::cerr << "EffectAsync: no usable device for type " << effectType << "\n";
        return false;
    }

    quit.store(false);
    initialized_successfully = true;
    std::cout << "EffectAsync initialized OK using shared VDevice (type="
              << (effectType == DENOISING_EFFECT ? "denoise" : "enhance")
              << ", devices=" << lanes.size() << ")\n";

    for (auto &lane : lanes) {
        lane->thread = std::thread(&EffectAsync::worker, this, std::ref(*lane));
    }
    return true;
}

void EffectAsync::stop()
{
    {
        std::lock_guard<std::mutex> lock(mtx);   // 与 cond.wait 的条件检查互斥，避免丢失唤醒
        quit.store(true);
    }
    cond.notify_all();
    for (auto &lane : lanes) {
        if (lane->thread.joinable()) lane->thread.join();
    }
    lanes.clear();   // 释放 pipeline
    initialized_successfully = false;
}

// 推理超时后重建 pipeline（只影响出错的那根加速棒）
// HAILO_TIMEOUT 后 pipeline 内部 DMA 状态会“中毒”，后续推理会一直超时，
// 唯一的恢复方法是销毁旧 pipeline 并重新创建。
bool EffectAsync::rebuild_pipeline(Lane &lane)
{
    auto &dev = *DenoisingAndEnhance::g_devices[lane.device_index];
    std::lock_guard<std::mutex> lock(dev.mtx);
    std::cerr << "[EffectAsync] Rebuilding InferVStreams pipeline on " << dev.id << "...\n";
    lane.pipeline.reset();
    lane.pipeline = DenoisingAndEnhance::create_pipeline(dev.ng(effectType));
    if (!lane.pipeline) {
        std::cerr << "[EffectAsync] rebuild failed on " << dev.id << "\n";
        return false;
    }
    std::cout << "[EffectAsync] Pipeline rebuilt successfully!\n";
    return true;
}


//sudo lsof /dev/hailo*
cv::Mat EffectAsync::infer_with_shared_resources(Lane &lane, const cv::Mat& yuv_frame, int width, int height, bool isYuv) {
    // 设备锁：防止与 snapshot 在同一根加速棒上并发
    std::lock_guard<std::mutex> lock(DenoisingAndEnhance::g_devices[lane.device_index]->mtx);

    if (!lane.pipeline) {
        throw std::runtime_error("pipeline not ready");   // 由 worker 捕获并重建
    }

    if (yuv_frame.empty()) {
        std::cerr << "EffectAsync Input Mat is empty" << std::endl;
        return yuv_frame;
    }

    cv::Mat bgrMat;
    if (isYuv)
    {
        cv::cvtColor(yuv_frame, bgrMat, cv::COLOR_YUV2BGR_NV12);
    }
    else
    {
        bgrMat = yuv_frame;
    }

    if (bgrMat.empty() || bgrMat.channels() != 3) {
        std::cerr << "Invalid BGR mat after conversion\n";
        return yuv_frame;
    }

    // ── v3：按模型类型分发 ──────────────────────────────────────
    cv::Mat processed;
    if (effectType == DENOISING_EFFECT) {
        processed = DenoisingAndEnhance::run_denoise_frame(bgrMat, *lane.pipeline, &quit);   // 1x
    } else {
        processed = DenoisingAndEnhance::run_enhance_frame(bgrMat, *lane.pipeline, &quit);   // 2x
    }
    if (processed.empty()) {
        // quit 中途中断：返回原始帧，不输出半成品
        return yuv_frame;
    }

    // 实时预览：统一缩放回调用方给定的 width x height，保证与预览缓冲区尺寸一致
    // （0428 版增强直接输出 2x 的 NV12，放进 1x 缓冲区会出现“偏绿/错位”）
    cv::Mat final_output = processed;
    if (width > 0 && height > 0 && (processed.cols != width || processed.rows != height)) {
        cv::resize(processed, final_output, cv::Size(width, height), 0, 0, cv::INTER_AREA);
    }

    if (isYuv) {
        cv::Mat yuv_out = std::move(Utils::I420::bgr2nv12(final_output));
        return yuv_out;
    }

    return final_output;
}

void EffectAsync::enqueue(const cv::Mat& yuv_frame, int width, int height) {
    // 退出,暂停时直接丢弃
    if (quit.load()) {
        return;
    }

    if (paused.load()) {
        return;
    }

    if (!initialized_successfully){
        // 【修复】不再把原始帧当结果静默返回，直接丢弃，让调用方知道没有结果
        std::cerr << "[EffectAsync] enqueue dropped: not initialized\n";
        return;
    }

    {
        std::lock_guard<std::mutex> lock(mtx);
        // 【修复】只保留最新 1 帧，降低关闭等待时间和内存压力
        tasks.clear();
        tasks.emplace_back(yuv_frame.clone(), width, height, next_seq++);
    }

    cond.notify_one();
}

bool EffectAsync::try_get_result(cv::Mat& out_result) {
    std::lock_guard<std::mutex> lock(mtx);
    if (results.empty())
    {
        return false;
    }
    out_result = std::move(results.front());
    results.pop_front();

    return true;
}

void EffectAsync::worker(Lane &lane)
{
    while (true)
    {
        Task task;

        // 等待任务到来或退出信号
        {
            std::unique_lock<std::mutex> lock(mtx);
            cond.wait(lock, [this] { return quit.load() || (!tasks.empty() && !paused.load()); });

            // 【修复】只要 quit 就立即退出，不再等队列清空
            if (quit.load())
                return;

            // 如果 paused 了，就继续等待（不处理任务）
            if (paused.load()) {
                continue;
            }

            // 取最老的任务（front）
            task = std::move(tasks.front());
            tasks.pop_front();
        }

        if (task.yuv.empty()) {
            continue;
        }

        // 【修复】try-catch 保护，防止推理异常导致 worker 线程崩溃退出
        try {
            // 执行耗时推理（这一步在锁外，最大化并行）
            cv::Mat result = infer_with_shared_resources(lane, task.yuv, task.width, task.height);

            // 推理完成后再检查一次 quit，避免把结果放入已关闭的队列
            if (quit.load())
                return;

            // 推理成功，重置连续失败计数
            lane.consecutive_failures = 0;

            // 把结果按完成顺序放入结果队列
            {
                std::lock_guard<std::mutex> lock(mtx);
                // 多根加速棒并行时可能乱序完成：比已输出帧更旧的结果直接丢弃，保证画面不回跳
                if (task.seq < last_output_seq) continue;
                last_output_seq = task.seq;
                results.emplace_back(std::move(result));

                // 防止内存无限增长
                if (results.size() > 3) {
                    results.pop_front();
                }
            }
        } catch (const std::exception &e) {
            lane.consecutive_failures++;
            std::cerr << "[EffectAsync] inference exception: " << e.what()
                      << " (failure #" << lane.consecutive_failures << ")\n";

            // 【修复】Pipeline 状态中毒后自动重建
            // HAILO_TIMEOUT 会导致 pipeline 内部 DMA 状态永久异常，
            // 后续所有推理都会超时。唯一恢复手段是销毁并重建 pipeline。
            if (lane.consecutive_failures <= MAX_REBUILD_RETRIES) {
                if (rebuild_pipeline(lane)) {
                    std::cerr << "[EffectAsync] pipeline rebuilt, will retry on next frame\n";
                } else {
                    std::cerr << "[EffectAsync] pipeline rebuild FAILED\n";
                }
            } else {
                // 连续多次重建后仍然失败，说明硬件可能有问题
                std::cerr << "[EffectAsync] " << lane.consecutive_failures
                          << " consecutive failures, hardware may be unresponsive. "
                          << "Will retry rebuild on next frame.\n";
                // 仍然尝试重建，但加一个短暂延时避免疯狂重试
                std::this_thread::sleep_for(std::chrono::seconds(2));
                rebuild_pipeline(lane);
            }
            // 不退出线程，继续处理下一帧（用新 pipeline）
        } catch (...) {
            lane.consecutive_failures++;
            std::cerr << "[EffectAsync] unknown inference exception (failure #"
                      << lane.consecutive_failures << "), attempting pipeline rebuild...\n";
            rebuild_pipeline(lane);
        }
    }
}

#endif //DENOISING_SUPPORT || ENHANCE_SUPPORT
#endif  //DENOISING_SUPPORT || ENHANCE_SUPPORT || PHOTO_DENOISING_SUPPORT || PHOTO_ENHANCE_SUPPORT
