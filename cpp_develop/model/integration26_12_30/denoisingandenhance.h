#ifndef DENOISINGANDENHANCE_H
#define DENOISINGANDENHANCE_H
#include "config.h"

#if DENOISING_SUPPORT || ENHANCE_SUPPORT || PHOTO_DENOISING_SUPPORT || PHOTO_ENHANCE_SUPPORT

#include <opencv2/opencv.hpp>
#include <queue>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <hailo/hailort.hpp>
#include <vector>
#include <map>
#include <cstring>
#include <iostream>
#include <optional>
#include <memory>
#include <atomic>
#include <deque>
#include <string>
#include <stdexcept>

#define DENOISING_EFFECT          1
#define ENHANCE_EFFECT            2

namespace DenoisingAndEnhance
{
    // 一次提交多块同尺寸图像。use_rgb：增强模型 true（BGR→RGB），去噪模型 false（直接 BGR）
    std::vector<cv::Mat> infer_tiles(const std::vector<cv::Mat> &tiles_bgr,
                                     hailort::InferVStreams &pipeline,
                                     bool use_rgb);
    cv::Mat reconstruct_from_four(const std::vector<cv::Mat> &subs, const cv::Mat &original_image);

    cv::Mat effect_snapshot_sync(const cv::Mat& yuv_frame, int output_width, int output_height, int effect_type, bool isYuv = true);

    cv::Mat preprocess_crop(const cv::Mat &crop_bgr, bool use_rgb);
    cv::Mat postprocess_infer_result(const uint8_t *raw, int h, int w, int c, bool use_rgb,
                                     float qp_scale, float qp_zp);
    std::vector<cv::Mat> split_into_four(const cv::Mat &image);   // 去噪：960x720 → 4 x 376x496
    std::vector<cv::Mat> get_four_corner_crops(const cv::Mat& image_bgr);
    void place_patch_with_overlap(cv::Mat& canvas, const cv::Mat& patch, int corner, int overlap);

    // v3：整帧处理入口（quit 可为 nullptr）
    cv::Mat run_denoise_frame(const cv::Mat &bgr,
                              hailort::InferVStreams &pipeline,
                              const std::atomic<bool> *quit);   // 输出与输入同尺寸
    cv::Mat run_enhance_frame(const cv::Mat &bgr,
                              hailort::InferVStreams &pipeline,
                              const std::atomic<bool> *quit);   // 输出为输入的 2 倍

};

#if DENOISING_SUPPORT || ENHANCE_SUPPORT
class EffectAsync {
public:
    EffectAsync();
    ~EffectAsync();

    bool initWork(int effect_type);

    // 不卡主线程
    void enqueue(const cv::Mat& yuv_frame, int width = 960, int height = 720);
    // 非阻塞取最新结果（如果有的话）
    bool try_get_result(cv::Mat& out_result);
    void stop();

private:
    struct Task {
        cv::Mat yuv;
        int width;
        int height;
        long seq = 0;   // 采集顺序号
        // 默认构造函数
        Task() = default;
        Task(cv::Mat&& y, int w, int h, long s) noexcept
            : yuv(std::move(y)), width(w), height(h), seq(s) {}
    };

    // 每根加速棒一条处理通道：独立的 pipeline、线程和失败计数
    struct Lane {
        size_t device_index = 0;
        std::unique_ptr<hailort::InferVStreams> pipeline;
        std::thread thread;
        int consecutive_failures = 0;
    };

    int effectType;

    // 使用 std::deque 而不是 std::queue（因为 queue 不支持 clear() 和 size() > N 丢弃）
    std::deque<Task> tasks;
    // 结果队列：FIFO 顺序返回（有几帧返几帧）
    std::deque<cv::Mat> results;
    mutable std::mutex mtx; // 加 mutable 支持 const 函数锁
    std::condition_variable cond;
    std::atomic<bool> quit{false}; // 用 std::atomic 替代普通 bool
    std::atomic<bool> paused{false};

    std::vector<std::unique_ptr<Lane>> lanes;
    long next_seq = 0;           // 受 mtx 保护
    long last_output_seq = -1;   // 受 mtx 保护
    static constexpr int MAX_REBUILD_RETRIES = 3;  // 连续重建失败上限

    bool initialized_successfully = false;

    cv::Mat infer_with_shared_resources(Lane &lane, const cv::Mat& yuv_frame, int width, int height, bool isYuv = true);
    bool rebuild_pipeline(Lane &lane);  // 推理超时后重建 pipeline
    void worker(Lane &lane);
};
#endif //DENOISING_SUPPORT || ENHANCE_SUPPORT
#endif //DENOISING_SUPPORT || ENHANCE_SUPPORT || PHOTO_DENOISING_SUPPORT || PHOTO_ENHANCE_SUPPORT

#endif // DENOISINGANDENHANCE_H
