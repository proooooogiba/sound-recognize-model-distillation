#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "esp_adc/adc_continuous.h"
#include "esp_log.h"
#include "soc/soc_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

#include "features.h"

extern const uint8_t modelData[] asm("_binary_model_tflite_start");

namespace {

constexpr auto kAdcChannel = ADC_CHANNEL_6;
constexpr int kAdcMidpoint = 2048;
constexpr int kAdcFrameBytes = 256;
constexpr int kDecimation = 3;
constexpr int kPretrigger = 1000;
constexpr int kQuietBlocks = 100;
constexpr float kMinTriggerRms = 7.0f;
constexpr float kNoiseMultiplier = 3.0f;
constexpr char kTag[] = "sound";
constexpr const char* kLabels[] = {"clap", "knock", "other"};

constexpr int16_t kLowPass[] = {
    -26, -20, 6, 34, 39, 3, -54, -79, -29,
    77, 147, 88, -90, -243, -199, 70, 362, 381,
    14, -493, -664, -212, 619, 1112, 633, -725, -1951,
    -1681, 795, 4828, 8584, 10116, 8584, 4828, 795, -1681,
    -1951, -725, 633, 1112, 619, -212, -664, -493, 14,
    381, 362, 70, -199, -243, -90, 88, 147, 77,
    -29, -79, -54, 3, 39, 34, 6, -20, -26,
};

class Decimator {
public:
    bool push(int16_t sample, int16_t& output) {
        samples_[next_] = samples_[next_ + kTaps] = sample;
        if (++next_ == kTaps) {
            next_ = 0;
        }
        if (++phase_ != kDecimation) {
            return false;
        }
        phase_ = 0;
        int32_t sum = 0;
        for (int i = 0; i < kTaps; ++i) {
            sum += kLowPass[i] * samples_[next_ + i];
        }
        output = int16_t(sum / 32768);
        return true;
    }

private:
    static constexpr int kTaps = sizeof(kLowPass) / sizeof(kLowPass[0]);
    int16_t samples_[2 * kTaps]{};
    int next_ = 0;
    int phase_ = 0;
};

class Capture {
public:
    bool push(int16_t sample) {
        if (length_ != 0) {
            window[length_++] = sample;
            return length_ == kSampleCount;
        }

        history_[next_] = sample;
        next_ = (next_ + 1) % kPretrigger;
        filled_ = std::min(filled_ + 1, kPretrigger);
        sum_ += sample;
        squares_ += int32_t(sample) * sample;
        if (++blockSize_ != kHopSize) {
            return false;
        }

        const float mean = float(sum_) / kHopSize;
        const float variance = float(squares_) / kHopSize - mean * mean;
        const float rms = std::sqrt(std::max(0.0f, variance));
        blockSize_ = sum_ = squares_ = 0;

        if (quietBlocks_ < kQuietBlocks) {
            noise_ += rms / kQuietBlocks;
            if (++quietBlocks_ == kQuietBlocks) {
                ESP_LOGI(kTag, "ready: GPIO34, noise=%.1f", noise_);
            }
            return false;
        }
        const float threshold = std::max(kMinTriggerRms, noise_ * kNoiseMultiplier);
        levelPeak_ = std::max(levelPeak_, rms);
        if (++levelBlocks_ == 100) {
            ESP_LOGI(kTag, "level rms=%.1f trigger=%.1f adc~%.0f",
                     levelPeak_, threshold, mean + kAdcMidpoint);
            levelBlocks_ = 0;
            levelPeak_ = 0.0f;
        }
        if (rms >= threshold && filled_ == kPretrigger) {
            std::copy(history_ + next_, history_ + kPretrigger, window);
            std::copy(history_, history_ + next_, window + kPretrigger - next_);
            length_ = kPretrigger;
        } else if (rms < threshold) {
            noise_ += 0.04f * (rms - noise_);
        }
        return false;
    }

    void resume() {
        next_ = filled_ = length_ = 0;
    }

    int16_t window[kSampleCount]{};

private:
    int16_t history_[kPretrigger]{};
    int next_ = 0;
    int filled_ = 0;
    int length_ = 0;
    int quietBlocks_ = 0;
    int levelBlocks_ = 0;
    int blockSize_ = 0;
    int32_t sum_ = 0;
    int32_t squares_ = 0;
    float noise_ = 0.0f;
    float levelPeak_ = 0.0f;
};

adc_continuous_handle_t openAdc() {
    adc_continuous_handle_t adc = nullptr;
    adc_continuous_handle_cfg_t buffer{};
    buffer.max_store_buf_size = 4096;
    buffer.conv_frame_size = kAdcFrameBytes;
    ESP_ERROR_CHECK(adc_continuous_new_handle(&buffer, &adc));

    adc_digi_pattern_config_t channel{};
    channel.atten = ADC_ATTEN_DB_12;
    channel.channel = kAdcChannel;
    channel.unit = ADC_UNIT_1;
    channel.bit_width = SOC_ADC_DIGI_MAX_BITWIDTH;

    adc_continuous_config_t config{};
    config.pattern_num = 1;
    config.adc_pattern = &channel;
    config.sample_freq_hz = kDecimation * kSampleRate;
    config.conv_mode = ADC_CONV_SINGLE_UNIT_1;
    config.format = ADC_DIGI_OUTPUT_FORMAT_TYPE1;
    ESP_ERROR_CHECK(adc_continuous_config(adc, &config));
    return adc;
}

}  // namespace

extern "C" void app_main() {
    const auto* model = tflite::GetModel(modelData);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(kTag, "Unsupported model version");
        return;
    }

    static tflite::MicroMutableOpResolver<4> ops;
    if (ops.AddConv2D() != kTfLiteOk || ops.AddMaxPool2D() != kTfLiteOk ||
        ops.AddMean() != kTfLiteOk || ops.AddFullyConnected() != kTfLiteOk) {
        ESP_LOGE(kTag, "Cannot register model operations");
        return;
    }

    alignas(16) static uint8_t arena[96 * 1024];
    static tflite::MicroInterpreter modelRunner(model, ops, arena, sizeof(arena));
    if (modelRunner.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(kTag, "Cannot allocate model tensors");
        return;
    }
    auto* input = modelRunner.input(0);
    auto* output = modelRunner.output(0);
    if (input->type != kTfLiteInt8 || input->bytes != kFeatureCount ||
        input->params.scale <= 0 || output->type != kTfLiteInt8 || output->bytes != 3) {
        ESP_LOGE(kTag, "Unexpected model inputs or outputs");
        return;
    }

    const auto adc = openAdc();
    static Decimator decimator;
    static Capture capture;
    std::array<uint8_t, kAdcFrameBytes> bytes{};
    ESP_LOGI(kTag, "Calibrating: keep quiet for 1 second");
    ESP_ERROR_CHECK(adc_continuous_start(adc));
    while (true) {
        uint32_t count = 0;
        const auto result = adc_continuous_read(adc, bytes.data(), bytes.size(), &count, 100);
        if (result == ESP_ERR_TIMEOUT) {
            continue;
        }
        ESP_ERROR_CHECK(result);

        bool complete = false;
        for (uint32_t offset = 0; offset + SOC_ADC_DIGI_RESULT_BYTES <= count;
             offset += SOC_ADC_DIGI_RESULT_BYTES) {
            adc_digi_output_data_t frame{};
            std::memcpy(&frame, bytes.data() + offset, SOC_ADC_DIGI_RESULT_BYTES);
            if (frame.type1.channel == kAdcChannel) {
                int16_t sample = 0;
                if (decimator.push(int16_t(frame.type1.data) - kAdcMidpoint, sample) && capture.push(sample)) {
                    complete = true;
                    break;
                }
            }
        }
        if (!complete) {
            continue;
        }

        ESP_ERROR_CHECK(adc_continuous_stop(adc));
        ESP_ERROR_CHECK(adc_continuous_flush_pool(adc));
        makeLogMel(capture.window, input->data.int8, input->params.scale, input->params.zero_point);
        if (modelRunner.Invoke() == kTfLiteOk) {
            const auto* scores = output->data.int8;
            const auto best = std::max_element(scores, scores + 3) - scores;
            ESP_LOGI(kTag, "event=%s", kLabels[best]);
        } else {
            ESP_LOGE(kTag, "Inference failed");
        }
        decimator = Decimator{};
        capture.resume();
        ESP_ERROR_CHECK(adc_continuous_start(adc));
    }
}
