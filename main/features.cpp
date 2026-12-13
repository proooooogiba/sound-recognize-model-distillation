#include "features.h"

#include <algorithm>
#include <cmath>

namespace {

constexpr int kFftSize = 256;
constexpr float kPi = 3.14159265358979323846f;

struct Complex {
    float real;
    float imag;
};

struct MelBand {
    int first;
    int last;
    float left;
    float right;
    float rise;
    float fall;
};

struct Tables {
    float hann[kFrameSize];
    Complex twiddles[kFftSize / 2];
    MelBand bands[kMelCount];

    Tables() {
        for (int i = 0; i < kFrameSize; ++i) {
            hann[i] = 0.5f - 0.5f * std::cos(2.0f * kPi * i / (kFrameSize - 1));
        }
        for (int i = 0; i < kFftSize / 2; ++i) {
            const float angle = -2.0f * kPi * i / kFftSize;
            twiddles[i] = {std::cos(angle), std::sin(angle)};
        }

        constexpr float binWidth = float(kSampleRate) / kFftSize;
        const float melLow = std::log10(1.0f + 80.0f / 700.0f);
        const float melHigh = std::log10(1.0f + 3700.0f / 700.0f);
        float edges[kMelCount + 2];
        for (int i = 0; i < kMelCount + 2; ++i) {
            const float mel = melLow + (melHigh - melLow) * i / (kMelCount + 1);
            edges[i] = 700.0f * (std::pow(10.0f, mel) - 1.0f) / binWidth;
        }
        for (int i = 0; i < kMelCount; ++i) {
            bands[i] = {
                int(std::ceil(edges[i])),
                int(std::floor(edges[i + 2])),
                edges[i],
                edges[i + 2],
                1.0f / (edges[i + 1] - edges[i]),
                1.0f / (edges[i + 2] - edges[i + 1]),
            };
        }
    }
};

void fft(Complex* bins, const Tables& tables) {
    for (int i = 1, j = 0; i < kFftSize; ++i) {
        int bit = kFftSize / 2;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(bins[i], bins[j]);
        }
    }
    for (int length = 2; length <= kFftSize; length *= 2) {
        const int half = length / 2;
        for (int base = 0; base < kFftSize; base += length) {
            for (int j = 0; j < half; ++j) {
                const auto w = tables.twiddles[j * kFftSize / length];
                const auto a = bins[base + j];
                const auto b = bins[base + j + half];
                const float real = w.real * b.real - w.imag * b.imag;
                const float imag = w.real * b.imag + w.imag * b.real;
                bins[base + j] = {a.real + real, a.imag + imag};
                bins[base + j + half] = {a.real - real, a.imag - imag};
            }
        }
    }
}

}  // namespace

void makeLogMel(const int16_t* samples, int8_t* features, float scale, int zeroPoint) {
    static const Tables tables;
    static Complex bins[kFftSize];
    static float powers[kFftSize / 2 + 1];
    static float energies[kFeatureCount];

    int32_t sum = 0;
    for (int i = 0; i < kSampleCount; ++i) {
        sum += samples[i];
    }
    const float mean = float(sum) / kSampleCount;

    float peak = 0.0f;
    for (int frame = 0; frame < kFrameCount; ++frame) {
        for (int i = 0; i < kFrameSize; ++i) {
            const float value = (samples[frame * kHopSize + i] - mean) / 32768.0f;
            bins[i] = {value * tables.hann[i], 0.0f};
        }
        std::fill(bins + kFrameSize, bins + kFftSize, Complex{});
        fft(bins, tables);

        for (int i = 0; i <= kFftSize / 2; ++i) {
            powers[i] = bins[i].real * bins[i].real + bins[i].imag * bins[i].imag;
        }
        for (int mel = 0; mel < kMelCount; ++mel) {
            const auto& band = tables.bands[mel];
            float energy = 0.0f;
            for (int i = band.first; i <= band.last; ++i) {
                const float weight = std::min((i - band.left) * band.rise, (band.right - i) * band.fall);
                energy += powers[i] * weight;
            }
            energies[frame * kMelCount + mel] = energy;
            peak = std::max(peak, energy);
        }
    }

    if (peak < 1e-10f) {
        std::fill_n(features, kFeatureCount, int8_t(zeroPoint));
        return;
    }
    for (int i = 0; i < kFeatureCount; ++i) {
        const float relative = std::max(energies[i] / peak, 1e-6f);
        const float normalized = (10.0f * std::log10(relative) + 60.0f) / 60.0f;
        const int value = int(std::lrint(normalized / scale + zeroPoint));
        features[i] = int8_t(std::clamp(value, -128, 127));
    }
}
