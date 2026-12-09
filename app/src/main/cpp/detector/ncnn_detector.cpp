#include "ncnn_detector.h"

#include <ncnn/gpu.h>

#include <chrono>
#include <cstdio>
#include <iterator>
#include <vector>

#include "../core/output_agreement.h"
#include "../settings.h"
#include "../utils/logger.h"
#include "backend_timing.h"

namespace aimbuddy {

namespace {

/// Network input sizes tried, in order, when the model description does not state one.
constexpr int kProbeInputSizes[] = {256, 320, 384, 416, 512, 640};

/// What ncnn's GpuInfo::type() says of a Vulkan device that is the CPU in disguise (SwiftShader on an
/// emulator). It cannot beat the CPU path, and loading the network onto it takes about a minute.
constexpr int kGpuTypeCpu = 3;

/// Grey level of the synthetic image used to probe and time the network.
constexpr float kProbeGrey = 0.45f;

/// Options that suit both backends: low memory, half precision where the hardware allows it.
void applyCommonOptions(ncnn::Option& opt) {
    opt.lightmode = true;
    opt.use_packing_layout = true;
    opt.use_fp16_packed = true;
    opt.use_fp16_storage = true;
    opt.use_fp16_arithmetic = true;
    opt.use_sgemm_convolution = true;
    opt.use_winograd_convolution = true;
    opt.openmp_blocktime = kSpinWaitMs;
    opt.flush_denormals = 3;  // tiny float values are flushed to zero, which is faster on ARM
}

/// A flat grey image of the given size, used to probe and time the network.
ncnn::Mat makeProbeImage(int size) {
    ncnn::Mat image(size, size, 3);
    image.fill(kProbeGrey);
    return image;
}

/// Pointer to the first value of a detection tensor, whether ncnn stored it as 2D or as one channel.
const float* tensorData(const ncnn::Mat& tensor) {
    return tensor.dims == 3 ? static_cast<const float*>(tensor.channel(0).data)
                            : static_cast<const float*>(tensor.data);
}

/**
 * Loads the weights from `binPath` and says whether they are the network's: ncnn reads as many bytes as the network
 * needs and stops, so the weights of another network that are at least as large load without complaint and give
 * garbage. The weights written for a network fill their file exactly.
 */
bool loadWeightsWhole(ncnn::Net& net, const char* binPath) {
    FILE* file = std::fopen(binPath, "rb");
    if (file == nullptr) {
        return false;
    }
    const bool loaded = net.load_model(file) == 0;
    const long used = std::ftell(file);
    const bool atEnd = std::fseek(file, 0, SEEK_END) == 0 && std::ftell(file) == used;
    std::fclose(file);
    if (loaded && !atEnd) {
        LOGE("The weights file %s is not the network's: %ld bytes of it were used", binPath, used);
    }
    return loaded && atEnd;
}

}  // namespace

bool NcnnDetector::loadNet(ncnn::Net& net, const char* paramPath, const char* binPath) const {
    if (paramPath == nullptr || binPath == nullptr || paramPath[0] == '\0' || binPath[0] == '\0') {
        LOGE("There are no model files to read");
        return false;
    }
    if (net.load_param(paramPath) != 0 || !loadWeightsWhole(net, binPath)) {
        LOGE("Could not read the model files %s and %s", paramPath, binPath);
        net.clear();
        return false;
    }
    return true;
}

bool NcnnDetector::runOnce(ncnn::Net& net, const ncnn::Mat& input, ncnn::Mat& output) const {
    ncnn::Extractor extractor = net.create_extractor();
    return extractor.input(inputIndex_, input) == 0 && extractor.extract(outputIndex_, output) == 0;
}

bool NcnnDetector::probeOutput(ncnn::Net& net, const ModelProfile& declared) {
    std::vector<int> sizes;
    if (declared.inputSize > 0) {
        sizes.push_back(declared.inputSize);
    } else {
        sizes.assign(std::begin(kProbeInputSizes), std::end(kProbeInputSizes));
    }

    // A model exported with a fixed shape only accepts its own input size, so the first size that
    // runs is the right one. A fully convolutional model accepts any size and gets the first.
    for (const int size : sizes) {
        ncnn::Mat output;
        if (!runOnce(net, makeProbeImage(size), output) || output.empty() || output.c != 1 ||
            output.elempack != 1 || output.elemsize != sizeof(float)) {
            continue;
        }
        if (learnOutput(tensorData(output), output.h, output.w, size, declared)) {
            return true;
        }
    }
    LOGE("The model did not produce a readable detection tensor");
    return false;
}

bool NcnnDetector::load(const ModelFiles& files, const ModelProfile& profile) {
    unload();
    paramPath_ = files.modelPath;
    binPath_ = files.weightsPath;

    applyCommonOptions(cpuNet_.opt);
    cpuNet_.opt.use_vulkan_compute = false;
    cpuNet_.opt.num_threads = fastCoreThreadCount();
    if (!loadNet(cpuNet_, paramPath_.c_str(), binPath_.c_str()) || cpuNet_.input_indexes().empty() ||
        cpuNet_.output_indexes().empty()) {
        unload();
        return false;
    }
    inputIndex_ = cpuNet_.input_indexes()[0];
    outputIndex_ = cpuNet_.output_indexes()[0];

    if (!probeOutput(cpuNet_, profile)) {
        unload();
        return false;
    }

    active_ = &cpuNet_;
    backend_ = Backend::kCpu;
    loaded_ = true;
    return true;
}

void NcnnDetector::unload() {
    cpuNet_.clear();
    gpuNet_.clear();
    inputPool_.clear();
    active_ = nullptr;
    loaded_ = false;
    gpuLoaded_ = false;
    backend_ = Backend::kCpu;
    inputUnit_ = -1;   // a new model is asked again
}

float NcnnDetector::medianLatencyMs(ncnn::Net& net, const std::function<bool()>& shouldStop) {
    const ncnn::Mat probe = makeProbeImage(inputSize_);
    ncnn::Mat output;
    return medianRunMs([&] { return runOnce(net, probe, output); }, shouldStop);
}

bool NcnnDetector::useBackend(Backend backend) {
    if (!loaded_) {
        return false;
    }
    if (backend == Backend::kVulkan) {
        if (!gpuLoaded_) {
            return false;
        }
        active_ = &gpuNet_;
    } else {
        active_ = &cpuNet_;
    }
    backend_ = backend;
    return true;
}

void NcnnDetector::chooseBackend(const std::function<bool()>& shouldStop, bool mayUseGpu) {
    if (!loaded_) {
        return;
    }
    // Bind this thread and ncnn's CPU workers to the fast cores; the little cores stay free for the game and system.
    pinToFastCores();

    // A stop leaves the CPU net that load() set up as the backend, and nothing will run on it anyway.
    const float cpuMs = medianLatencyMs(cpuNet_, shouldStop);
    if (shouldStop()) {
        return;
    }
    float gpuMs = -1.0f;
    if (mayUseGpu && ncnn::get_gpu_count() > 0 && ncnn::get_gpu_info().type() != kGpuTypeCpu && !gpuLoaded_) {
        applyCommonOptions(gpuNet_.opt);
        gpuNet_.opt.use_vulkan_compute = true;
        gpuNet_.set_vulkan_device(ncnn::get_default_gpu_index());
        gpuLoaded_ = loadNet(gpuNet_, paramPath_.c_str(), binPath_.c_str());
        if (!gpuLoaded_) {
            gpuNet_.clear();
        }
    }
    if (shouldStop()) {
        return;
    }
    if (gpuLoaded_) {
        gpuMs = medianLatencyMs(gpuNet_, shouldStop);
        // A stop cuts the timing short, which is no failure: the GPU net, slow to load on some phones, stays loaded.
        if (gpuMs < 0.0f && !shouldStop()) {
            gpuNet_.clear();
            gpuLoaded_ = false;
        }
    }
    if (shouldStop()) {
        return;
    }

    bool useGpu = gpuLoaded_ && gpuIsFastEnough(cpuMs, gpuMs);
    if (useGpu && !gpuAnswersLikeCpu()) {
        // Fast and wrong is no use: the detector would see nobody, with nothing to say why.
        useGpu = false;
        gpuNet_.clear();
        gpuLoaded_ = false;
    }
    useBackend(useGpu ? Backend::kVulkan : Backend::kCpu);
    LOGI("Backend: %s (CPU %.1f ms with %d threads, GPU %.1f ms)", backendName(), cpuMs,
         cpuNet_.opt.num_threads, gpuMs);
}

bool NcnnDetector::gpuAnswersLikeCpu() {
    ncnn::Mat input(inputSize_, inputSize_, 3);
    for (int channel = 0; channel < 3; ++channel) {
        float* plane = input.channel(channel);
        for (int y = 0; y < inputSize_; ++y) {
            for (int x = 0; x < inputSize_; ++x) {
                plane[y * inputSize_ + x] = agreementPictureValue(x, y, channel);
            }
        }
    }
    ncnn::Mat cpuOutput;
    ncnn::Mat gpuOutput;
    if (!runOnce(cpuNet_, input, cpuOutput) || !runOnce(gpuNet_, input, gpuOutput)) {
        LOGW("The picture that checks the GPU against the CPU could not be run on both: the CPU is used");
        return false;
    }
    // The CPU's answer was held to this shape when the model was loaded (probeOutput); the GPU's has to match it.
    if (cpuOutput.empty() || gpuOutput.empty() || gpuOutput.c != 1 || gpuOutput.elempack != 1 ||
        gpuOutput.elemsize != sizeof(float) || gpuOutput.w != cpuOutput.w || gpuOutput.h != cpuOutput.h) {
        LOGW("The GPU's answer has another shape than the CPU's: the CPU is used");
        return false;
    }
    float error = 0.0f;
    const bool agree = outputsAgree(tensorData(cpuOutput), tensorData(gpuOutput), cpuOutput.w * cpuOutput.h, &error);
    LOGI("The GPU's answer %s the CPU's (largest difference %.1f%% of the range)", agree ? "matches" : "does not match",
         100.0f * error);
    return agree;
}

/// What one input scale made of a frame: how sure it is, and how many boxes that would become.
struct NcnnDetector::ScaleVerdict {
    float top = 0.0f;
    int boxes = 0;

    /// A scale that saturates is worse than one that is merely unsure. A crop of a fight holds a handful of
    /// players, not sixty; a reading that finds every anchor is a network whose sigmoids are pinned.
    bool betterThan(const ScaleVerdict& other) const {
        constexpr int kMostPlausible = 12;
        const bool mineSane = boxes > 0 && boxes <= kMostPlausible;
        const bool theirsSane = other.boxes > 0 && other.boxes <= kMostPlausible;
        if (mineSane != theirsSane) {
            return mineSane;
        }
        if (!mineSane && boxes != other.boxes) {
            return boxes < other.boxes;   // both wrong: the quieter one is the less saturated
        }
        return top > other.top;
    }
};

/// The strongest class score in a raw output tensor, without decoding it. Used only to choose the input scale.
NcnnDetector::ScaleVerdict NcnnDetector::judgeInput(const ncnn::Mat& output) const {
    ScaleVerdict verdict;
    if (output.empty() || output.elempack != 1 || output.elemsize != sizeof(float)) {
        return verdict;
    }
    const float* data = tensorData(output);
    DecodeSpec spec;
    if (!inferDecodeSpec(data, output.h, output.w, profile_.endToEndOutput, &spec)) {
        return verdict;
    }
    DecodeParams params;
    params.minScore = 0.30f;   // the same limit for both scales, so the counts can be compared
    params.modelSize = inputSize_;
    ModelBox boxes[kMaxDetections];
    DecodeReport report;
    verdict.boxes = decodeDetections(data, output.h, output.w, spec, params, profile_, boxes, kMaxDetections, &report);
    verdict.top = report.topScore;
    return verdict;
}

float NcnnDetector::peekTopScore(const ncnn::Mat& output) const {
    if (output.empty() || output.elempack != 1 || output.elemsize != sizeof(float)) {
        return 0.0f;
    }
    DecodeSpec spec;
    const float* data = tensorData(output);
    if (!inferDecodeSpec(data, output.h, output.w, profile_.endToEndOutput, &spec)) {
        return 0.0f;
    }
    DecodeReport report;
    ModelBox boxes[1];
    DecodeParams params;
    params.minScore = 2.0f;   // nothing survives: the tensor is read only for its strongest score
    params.modelSize = inputSize_;
    decodeDetections(data, output.h, output.w, spec, params, profile_, boxes, 1, &report);
    return report.topScore;
}

bool NcnnDetector::detect(const RoiFrame& frame, DetectionBatch& batch) {
    if (!loaded_ || active_ == nullptr) {
        return false;
    }
    const int side = frame.roi.side;
    if (side <= 0 || frame.rgba.size() < static_cast<size_t>(side) * static_cast<size_t>(side) * 4) {
        return false;
    }
    const auto start = std::chrono::steady_clock::now();

    // One pass converts RGBA to RGB and resizes the region to the network input size. The values go in as
    // they come, 0 to 255; whether the network expects them divided by 255 is decided below, once.
    ncnn::Mat input = ncnn::Mat::from_pixels_resize(frame.rgba.data(), ncnn::Mat::PIXEL_RGBA2RGB, side, side,
                                                    side * 4, inputSize_, inputSize_, &inputPool_);
    static const float kMean[3] = {0.0f, 0.0f, 0.0f};
    static const float kUnitScale[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
    static const float kRawScale[3] = {1.0f, 1.0f, 1.0f};

    if (inputUnit_ < 0) {
        // The export either carries the divide by 255 inside the graph or expects to be handed 0 to 1, and nothing
        // in the files says which. Feeding the wrong one does not shrink the answer, it destroys it: too small and
        // the network sees a black picture, too large and every sigmoid saturates and the whole frame reads as a
        // player. So both are run once on this frame and judged by what they produce, not by which score is higher.
        ncnn::Mat unit = input.clone();
        unit.substract_mean_normalize(kMean, kUnitScale);
        ncnn::Mat raw = input.clone();
        raw.substract_mean_normalize(kMean, kRawScale);
        ncnn::Mat unitOut;
        ncnn::Mat rawOut;
        if (!runOnce(*active_, unit, unitOut) || !runOnce(*active_, raw, rawOut)) {
            LOGW("The input scale could not be settled: the model did not run twice");
            return false;
        }
        const ScaleVerdict unitChoice = judgeInput(unitOut);
        const ScaleVerdict rawChoice = judgeInput(rawOut);
        const bool unitWins = unitChoice.betterThan(rawChoice);
        inputUnit_ = unitWins ? 1 : 0;
        LOGI("Model input: %s (0 to 1: %.3f, %d boxes; 0 to 255: %.3f, %d boxes)", unitWins ? "0 to 1" : "0 to 255",
             unitChoice.top, unitChoice.boxes, rawChoice.top, rawChoice.boxes);
        const ncnn::Mat& chosen = unitWins ? unitOut : rawOut;
        if (chosen.empty() || chosen.elempack != 1 || chosen.elemsize != sizeof(float)) {
            return false;
        }
        decodeOutput(tensorData(chosen), chosen.h, chosen.w, frame, start, batch);
        return true;
    }

    input.substract_mean_normalize(kMean, inputUnit_ ? kUnitScale : kRawScale);
    ncnn::Mat output;
    if (!runOnce(*active_, input, output) || output.empty() || output.elempack != 1 ||
        output.elemsize != sizeof(float)) {
        return false;
    }

    decodeOutput(tensorData(output), output.h, output.w, frame, start, batch);
    return true;
}

}  // namespace aimbuddy
