#include <jni.h>

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "capture/roi_capture.h"
#include "core/detection_batch.h"
#include "core/geometry.h"
#include "core/model_profile.h"
#include "detector/detector.h"
#include "utils/logger.h"

/**
 * Scores a model against frames whose answers are already known.
 *
 * The model on the phone is the product; a score from the training run is a claim about a different
 * set of pictures. This runs the exact detector the app runs, on the exact frames the phone
 * harvested, and counts how many of the boxes a person would draw the model actually finds. A
 * missed head here is a missed head in the match.
 *
 * Frames and answers are a YOLO folder pair: images/*.ppm (the harvest writes P6) and labels/*.txt
 * with `class cx cy w h`, all normalised. Nothing is written and no model is disturbed: it builds a
 * detector of its own, the same way the model check does.
 */
namespace {

struct GroundTruth {
    int classId = 0;
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;  ///< Pixels of the frame.
};

/// Reads a binary P6 PPM into tightly packed RGBA. False for anything else, including a truncated file.
bool readPpm(const std::string& path, std::vector<uint8_t>* rgba, int* width, int* height) {
    FILE* file = std::fopen(path.c_str(), "rb");
    if (file == nullptr) {
        return false;
    }
    char magic[3] = {0, 0, 0};
    int w = 0, h = 0, maxValue = 0;
    if (std::fscanf(file, "%2s", magic) != 1 || std::strcmp(magic, "P6") != 0) {
        std::fclose(file);
        return false;
    }
    // A comment line is legal between the header fields; the harvest never writes one, so skip only that.
    int c = std::fgetc(file);
    while (c == '#' ) {
        while (c != '\n' && c != EOF) c = std::fgetc(file);
        c = std::fgetc(file);
    }
    if (c != EOF) std::ungetc(c, file);
    if (std::fscanf(file, "%d %d %d", &w, &h, &maxValue) != 3 || w <= 0 || h <= 0 || maxValue <= 0) {
        std::fclose(file);
        return false;
    }
    std::fgetc(file);  // the single whitespace after the header
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    const size_t read = std::fread(rgb.data(), 1, rgb.size(), file);
    std::fclose(file);
    if (read != rgb.size()) {
        return false;
    }
    rgba->resize(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0, n = static_cast<size_t>(w) * h; i < n; ++i) {
        (*rgba)[i * 4 + 0] = rgb[i * 3 + 0];
        (*rgba)[i * 4 + 1] = rgb[i * 3 + 1];
        (*rgba)[i * 4 + 2] = rgb[i * 3 + 2];
        (*rgba)[i * 4 + 3] = 255;
    }
    *width = w;
    *height = h;
    return true;
}

bool readLabels(const std::string& path, int width, int height, std::vector<GroundTruth>* out) {
    FILE* file = std::fopen(path.c_str(), "r");
    if (file == nullptr) {
        return false;
    }
    char line[256];
    while (std::fgets(line, sizeof line, file) != nullptr) {
        int classId = 0;
        float cx = 0, cy = 0, bw = 0, bh = 0;
        if (std::sscanf(line, "%d %f %f %f %f", &classId, &cx, &cy, &bw, &bh) != 5) {
            continue;
        }
        GroundTruth truth;
        truth.classId = classId;
        truth.x0 = (cx - bw * 0.5f) * width;
        truth.y0 = (cy - bh * 0.5f) * height;
        truth.x1 = (cx + bw * 0.5f) * width;
        truth.y1 = (cy + bh * 0.5f) * height;
        out->push_back(truth);
    }
    std::fclose(file);
    return true;
}

float iou(const GroundTruth& a, float bx, float by, float bw, float bh) {
    const float ix = std::max(0.0f, std::min(a.x1, bx + bw) - std::max(a.x0, bx));
    const float iy = std::max(0.0f, std::min(a.y1, by + bh) - std::max(a.y0, by));
    const float intersection = ix * iy;
    const float areaA = (a.x1 - a.x0) * (a.y1 - a.y0);
    const float unionArea = areaA + bw * bh - intersection;
    return unionArea > 0.0f ? intersection / unionArea : 0.0f;
}

std::string format(const char* fmt, ...) {
    char buffer[4096];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof buffer, fmt, args);
    va_end(args);
    return std::string(buffer);
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_aimbuddy_NativeBridge_evaluateFrames(JNIEnv* env, jclass, jint formatCode, jstring modelPath,
                                              jstring weightsPath, jstring roles, jboolean endToEnd,
                                              jint inputSize, jstring imagesDir, jstring labelsDir,
                                              jfloat confidence) {
    auto toStd = [env](jstring value) -> std::string {
        if (value == nullptr) return std::string();
        const char* chars = env->GetStringUTFChars(value, nullptr);
        std::string copy(chars == nullptr ? "" : chars);
        env->ReleaseStringUTFChars(value, chars);
        return copy;
    };

    aimbuddy::ModelFiles files;
    files.format = formatCode == 1 ? aimbuddy::ModelFormat::kTflite : aimbuddy::ModelFormat::kNcnn;
    files.modelPath = toStd(modelPath);
    files.weightsPath = toStd(weightsPath);

    const std::string roleList = toStd(roles);
    aimbuddy::ModelProfile profile = roleList.empty() ? aimbuddy::ModelProfile()
                                                      : aimbuddy::ModelProfile::parseRoles(roleList, 0);
    profile.endToEndOutput = endToEnd == JNI_TRUE;
    profile.inputSize = inputSize > 0 ? inputSize : 0;

    const std::string images = toStd(imagesDir);
    const std::string labels = toStd(labelsDir);

    std::unique_ptr<aimbuddy::Detector> detector = aimbuddy::makeDetector(files.format);
    if (detector == nullptr || !detector->load(files, profile)) {
        return env->NewStringUTF("model would not load");
    }
    detector->setMinScore(confidence);
    detector->chooseBackend([] { return true; }, false);
    const int modelSide = detector->inputSize();

    int frames = 0, framesWithEnemy = 0, framesWithHit = 0;
    int gtCount[8] = {0}, found[8] = {0}, falsePositives[8] = {0};
    double bestIoU[8] = {0.0};
    std::string misses;

    std::error_code error;
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(images, error)) {
        const std::string path = entry.path().string();
        if (path.size() > 4 && (path.compare(path.size() - 4, 4, ".ppm") == 0 ||
                                path.compare(path.size() - 4, 4, ".jpg") == 0 ||
                                path.compare(path.size() - 4, 4, ".png") == 0)) {
            paths.push_back(path);
        }
    }
    std::sort(paths.begin(), paths.end());

    for (const std::string& path : paths) {
        std::vector<uint8_t> rgba;
        int width = 0, height = 0;
        if (!readPpm(path, &rgba, &width, &height)) {
            continue;  // only P6 here: the harvest writes that, and a jpeg would need a decoder
        }
        const std::string stem = std::filesystem::path(path).stem().string();
        std::vector<GroundTruth> truth;
        readLabels(labels + "/" + stem + ".txt", width, height, &truth);

        aimbuddy::RoiFrame frame;
        frame.rgba = std::move(rgba);
        frame.roi.x = 0;
        frame.roi.y = 0;
        frame.roi.side = width;
        frame.geometry.screenWidth = width;
        frame.geometry.screenHeight = height;
        frame.geometry.captureWidth = width;
        frame.geometry.captureHeight = height;
        frame.captureTimeNs = 0;

        aimbuddy::DetectionBatch batch;
        if (!detector->detect(frame, batch)) {
            continue;
        }
        ++frames;
        const bool hasEnemy = !truth.empty();
        if (hasEnemy) ++framesWithEnemy;

        std::vector<bool> used(static_cast<size_t>(batch.count), false);
        bool anyHit = false;
        for (const GroundTruth& want : truth) {
            float best = 0.0f;
            int bestIndex = -1;
            for (int i = 0; i < batch.count; ++i) {
                if (used[static_cast<size_t>(i)]) continue;
                if (batch.detections[i].classId != want.classId) continue;
                const float score = iou(want, batch.detections[i].x, batch.detections[i].y,
                                        batch.detections[i].width, batch.detections[i].height);
                if (score > best) {
                    best = score;
                    bestIndex = i;
                }
            }
            const int slot = std::min(7, std::max(0, want.classId));
            ++gtCount[slot];
            if (best >= 0.25f) {
                ++found[slot];
                if (best > bestIoU[slot]) bestIoU[slot] = best;
                used[static_cast<size_t>(bestIndex)] = true;
                anyHit = true;
            } else if (misses.size() < 1200) {
                misses += format("%s c%d\n", stem.c_str(), want.classId);
            }
        }
        for (int i = 0; i < batch.count; ++i) {
            if (!used[static_cast<size_t>(i)]) {
                const int slot = std::min(7, std::max(0, batch.detections[i].classId));
                ++falsePositives[slot];
            }
        }
        if (anyHit) ++framesWithHit;
    }

    const char* roleName[8] = {"body", "head", "c2", "c3", "c4", "c5", "c6", "c7"};
    std::string summary = format("model %d px, %d frames (%d with a target), confidence %.2f\n",
                                 modelSide, frames, framesWithEnemy, confidence);
    for (int c = 0; c < 2; ++c) {
        const float recall = gtCount[c] > 0 ? 100.0f * found[c] / gtCount[c] : 0.0f;
        summary += format("  %-4s  found %d/%d  recall %.0f%%  mean IoU %.2f  extra boxes %d\n",
                          roleName[c], found[c], gtCount[c], recall, bestIoU[c], falsePositives[c]);
    }
    summary += format("  frames with at least one hit: %d/%d (%.0f%%)\n", framesWithHit, framesWithEnemy,
                      framesWithEnemy > 0 ? 100.0f * framesWithHit / framesWithEnemy : 0.0f);
    if (!misses.empty()) {
        summary += "  misses:\n" + misses;
    }
    LOGI("Eval: %s", summary.c_str());
    return env->NewStringUTF(summary.c_str());
}
