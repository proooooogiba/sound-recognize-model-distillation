#pragma once

#include <cstdint>

constexpr int kSampleRate = 8000;
constexpr int kSampleCount = 4000;
constexpr int kFrameSize = 160;
constexpr int kHopSize = 80;
constexpr int kFrameCount = 1 + (kSampleCount - kFrameSize) / kHopSize;
constexpr int kMelCount = 24;
constexpr int kFeatureCount = kFrameCount * kMelCount;

void makeLogMel(const int16_t* samples, int8_t* features, float scale, int zeroPoint);
