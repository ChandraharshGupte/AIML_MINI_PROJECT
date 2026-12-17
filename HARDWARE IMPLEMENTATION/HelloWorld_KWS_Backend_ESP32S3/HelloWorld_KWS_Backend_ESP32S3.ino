// =============================================================================
//  ESP32 / ESP32-S3 + INMP441
//  Offline "Hello ISRO" wake-word  ->  LED (GPIO 18) + 4 s window for 's'
//  's' received  ->  stop keyword spotting, record 15 s, set up Wi-Fi, upload WAV
//  no 's'        ->  LED off, keyword spotting continues
//
//  Anti-freeze design:
//   * ONE I2S channel (new i2s_std driver only, ESP_I2S.h is NOT used)
//   * Dedicated audio task keeps draining I2S DMA (no lost audio / stalls while
//     MFCC + TFLM inference is running in loop())
//   * Large DMA buffer + read timeouts (no portMAX_DELAY dead-waits)
//   * Audio watchdog: if no samples arrive for 2 s the I2S channel is restarted
//   * Wi-Fi, LittleFS and recording buffers are created ONLY after 's' and are
//     released afterwards, so keyword spotting never fights them for heap
// =============================================================================
#include <Arduino.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <cstring>
#include <cmath>
#include <algorithm>
#include "driver/i2s_std.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

#include "mfcc_frontend.h"   // SAMPLE_RATE, NUM_SAMPLES, N_MFCC, N_FRAMES, compute_mfcc(), mfcc_frontend_init()
#include "model_data.h"      // g_model_data

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/schema/schema_generated.h"

static const char *TAG = "kws";

// ---------------- Wi-Fi / upload (used only after 's') ----------------
static const char *WIFI_SSID     = "Galaxy";
static const char *WIFI_PASSWORD = "12345678";
static const char *UPLOAD_URL    = "http://10.249.15.151:5000/api/upload";

// ---------------- Pins ----------------
#define MIC_BCLK  (gpio_num_t)17
#define MIC_WS    (gpio_num_t)15
#define MIC_SD    (gpio_num_t)16
#define LED_PIN   18

// ---------------- Detection constants (unchanged) ----------------
#define BLOCK_SECONDS       0.50f
#define BLOCK_SAMPLES       ((int)(SAMPLE_RATE * BLOCK_SECONDS))
#define SMOOTHING_WINDOW    3
#define REQUIRED_POSITIVES  2
#define COOLDOWN_BLOCKS     4
#define THRESHOLD           0.45f

// ---------------- Wake -> 's' window / recording ----------------
#define S_WAIT_MS           4000UL
#define RECORD_SECONDS      15UL
#define EXPECTED_AUDIO_BYTES ((uint32_t)SAMPLE_RATE * RECORD_SECONDS * 2UL)
#define AUDIO_CHUNK_SAMPLES 512      // samples per I2S read (2 KB)
#define REC_STAGE_SAMPLES   2048     // 4 KB staging buffer for flash writes
static const char *WAV_PATH = "/recording.wav";

// ---------------- Quantization params (unchanged) ----------------
static const float INPUT_SCALE       = 1.766479253768921f;
static const int   INPUT_ZERO_POINT  = 48;
static const float OUTPUT_SCALE      = 0.05264526605606079f;
static const int   OUTPUT_ZERO_POINT = 3;
#define HELLO_ISRO_CLASS_ID 0

// ---------------- Globals ----------------
static i2s_chan_handle_t mic_rx = NULL;

static int16_t *g_ring   = nullptr;   // circular 1 s buffer (written by audio task)
static int16_t *g_linear = nullptr;   // linearised copy for inference
static float   *g_mfcc_buf = nullptr;
static int      g_ring_pos = 0;
static bool     g_ring_full = false;
static volatile int      g_new_samples = 0;
static volatile uint32_t g_last_audio_ms = 0;

static SemaphoreHandle_t g_ring_mutex = nullptr;
static volatile bool g_audio_pause = false;
static volatile bool g_audio_idle  = false;

// TFLM
namespace {
constexpr int kTensorArenaSize = 80 * 1024;
uint8_t *tensor_arena = nullptr;
const tflite::Model *model = nullptr;
tflite::MicroInterpreter *interpreter = nullptr;
TfLiteTensor *input = nullptr;
TfLiteTensor *output = nullptr;
}

// Detection state
static float prob_history[SMOOTHING_WINDOW] = {0};
static int hist_idx = 0, hist_count = 0;
static int positive_count = 0, cooldown = 0;

// ---------------- Helpers ----------------
static void fatal(const char *msg) {
    while (true) {
        Serial.printf("FATAL: %s\n", msg);
        delay(2000);
    }
}

static void *alloc_internal_first(size_t sz) {
    void *p = heap_caps_malloc(sz, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_malloc(sz, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    return p;
}

static bool allocate_buffers() {
    tensor_arena = (uint8_t *)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!tensor_arena) tensor_arena = (uint8_t *)malloc(kTensorArenaSize);

    g_ring     = (int16_t *)alloc_internal_first(NUM_SAMPLES * sizeof(int16_t));
    g_linear   = (int16_t *)alloc_internal_first(NUM_SAMPLES * sizeof(int16_t));
    g_mfcc_buf = (float *)alloc_internal_first(N_MFCC * N_FRAMES * sizeof(float));

    if (!tensor_arena || !g_ring || !g_linear || !g_mfcc_buf) {
        ESP_LOGE(TAG, "Failed to allocate dynamic memory buffers!");
        return false;
    }
    memset(g_ring, 0, NUM_SAMPLES * sizeof(int16_t));
    return true;
}

static bool mic_i2s_init() {
    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num  = 8;     // 8 x 512 frames x 4 B = 16 KB -> ~256 ms of slack
    chan_cfg.dma_frame_num = 512;
    if (i2s_new_channel(&chan_cfg, NULL, &mic_rx) != ESP_OK) return false;

    i2s_std_clk_config_t clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE);
    i2s_std_slot_config_t slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(
        I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO);
    slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;

    i2s_std_config_t std_cfg = {
        .clk_cfg = clk_cfg,
        .slot_cfg = slot_cfg,
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED, .bclk = MIC_BCLK, .ws = MIC_WS,
            .dout = I2S_GPIO_UNUSED, .din = MIC_SD,
            .invert_flags = {false, false, false},
        },
    };
    if (i2s_channel_init_std_mode(mic_rx, &std_cfg) != ESP_OK) return false;
    return i2s_channel_enable(mic_rx) == ESP_OK;
}

// Drop stale DMA data by restarting the channel (call only while audio task is paused)
static void i2s_flush() {
    i2s_channel_disable(mic_rx);
    i2s_channel_enable(mic_rx);
}

static int16_t convert_sample(int32_t raw) {
    int32_t s24 = (raw >> 8) & 0xFFFFFF;
    if (s24 & 0x800000) s24 |= 0xFF000000;
    return (int16_t)(s24 >> 8);
}

static bool tflm_init() {
    model = tflite::GetModel(g_model_data);
    static tflite::MicroMutableOpResolver<16> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddFullyConnected();
    resolver.AddAveragePool2D();
    resolver.AddRelu();
    resolver.AddRelu6();
    resolver.AddReshape();
    resolver.AddSoftmax();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddTranspose();
    resolver.AddPad();
    resolver.AddPadV2();
    resolver.AddMean();

    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize);
    interpreter = &static_interpreter;
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed");
        return false;
    }
    input = interpreter->input(0);
    output = interpreter->output(0);
    return true;
}

// ---------------- Audio task: only job is to keep I2S drained ----------------
static void audio_task(void *) {
    int32_t raw[AUDIO_CHUNK_SAMPLES];
    while (true) {
        if (g_audio_pause) {
            g_audio_idle = true;
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        g_audio_idle = false;

        size_t bytes_read = 0;
        esp_err_t err = i2s_channel_read(mic_rx, raw, sizeof(raw), &bytes_read, 100);
        if (err != ESP_OK || bytes_read == 0) {
            vTaskDelay(pdMS_TO_TICKS(2));
            continue;
        }
        int n = bytes_read / sizeof(int32_t);

        xSemaphoreTake(g_ring_mutex, portMAX_DELAY);
        for (int i = 0; i < n; i++) {
            g_ring[g_ring_pos] = convert_sample(raw[i]);
            g_ring_pos = (g_ring_pos + 1) % NUM_SAMPLES;
            if (g_ring_pos == 0) g_ring_full = true;
        }
        g_new_samples += n;
        xSemaphoreGive(g_ring_mutex);
        g_last_audio_ms = millis();
    }
}

static void pause_audio() {
    g_audio_pause = true;
    uint32_t t0 = millis();
    while (!g_audio_idle && millis() - t0 < 500) vTaskDelay(pdMS_TO_TICKS(5));
}

static void reset_detection() {
    xSemaphoreTake(g_ring_mutex, portMAX_DELAY);
    memset(g_ring, 0, NUM_SAMPLES * sizeof(int16_t));
    g_ring_pos = 0;
    g_ring_full = false;
    g_new_samples = 0;
    xSemaphoreGive(g_ring_mutex);

    for (int i = 0; i < SMOOTHING_WINDOW; i++) prob_history[i] = 0;
    hist_idx = 0; hist_count = 0;
    positive_count = 0; cooldown = 0;
}

static void resume_audio() {
    i2s_flush();                 // audio task is paused here
    reset_detection();
    g_last_audio_ms = millis();
    g_audio_idle = false;
    g_audio_pause = false;
}

static void recover_audio() {
    pause_audio();
    resume_audio();
}

// ---------------- Audio pre-processing (unchanged logic) ----------------
static void applyDCOffsetRemoval(int16_t *buffer, uint32_t sampleCount) {
    if (sampleCount == 0) return;
    int64_t sum = 0;
    for (uint32_t i = 0; i < sampleCount; i++) sum += buffer[i];
    int16_t dc_offset = (int16_t)(sum / sampleCount);
    for (uint32_t i = 0; i < sampleCount; i++) buffer[i] -= dc_offset;
}

static void applyAudioNormalization(int16_t *buffer, uint32_t sampleCount) {
    if (sampleCount == 0) return;
    int peak = 0;
    for (uint32_t i = 0; i < sampleCount; i++) {
        int abs_val = abs((int)buffer[i]);
        if (abs_val > peak) peak = abs_val;
    }
    if (peak > 0 && peak < 20000) {
        float gain = 25000.0f / peak;
        if (gain > 1.0f && gain < 3.0f) {
            for (uint32_t i = 0; i < sampleCount; i++) {
                int32_t sample = (int32_t)(buffer[i] * gain);
                if (sample > 32767) sample = 32767;
                if (sample < -32768) sample = -32768;
                buffer[i] = (int16_t)sample;
            }
        }
    }
}

static bool is_silence(const int16_t *buffer, uint32_t sampleCount) {
    int max_amp = 0;
    for (uint32_t i = 0; i < sampleCount; i += 16) {
        int val = abs((int)buffer[i]);
        if (val > max_amp) max_amp = val;
    }
    return (max_amp < 350);
}

// Copies the ring into g_linear (oldest -> newest). Returns false until 1 s is buffered.
static bool snapshot_ring() {
    bool full;
    xSemaphoreTake(g_ring_mutex, portMAX_DELAY);
    full = g_ring_full;
    if (full) {
        memcpy(g_linear, g_ring + g_ring_pos, (NUM_SAMPLES - g_ring_pos) * sizeof(int16_t));
        memcpy(g_linear + (NUM_SAMPLES - g_ring_pos), g_ring, g_ring_pos * sizeof(int16_t));
    }
    g_new_samples = 0;
    xSemaphoreGive(g_ring_mutex);
    return full;
}

// Runs one inference on g_linear (already a 1 s snapshot)
static float run_inference() {
    applyDCOffsetRemoval(g_linear, NUM_SAMPLES);
    applyAudioNormalization(g_linear, NUM_SAMPLES);

    compute_mfcc(g_linear, g_mfcc_buf);

    int n = N_MFCC * N_FRAMES;
    for (int i = 0; i < n; i++) {
        int32_t q = (int32_t)lroundf(g_mfcc_buf[i] / INPUT_SCALE) + INPUT_ZERO_POINT;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        input->data.int8[i] = (int8_t)q;
    }

    if (interpreter->Invoke() != kTfLiteOk) {
        ESP_LOGE(TAG, "Invoke failed");
        return 0.0f;
    }

    float logits[3];
    for (int i = 0; i < 3; i++)
        logits[i] = (output->data.int8[i] - OUTPUT_ZERO_POINT) * OUTPUT_SCALE;

    float m = std::max({logits[0], logits[1], logits[2]});
    float e0 = expf(logits[0] - m), e1 = expf(logits[1] - m), e2 = expf(logits[2] - m);
    float sum = e0 + e1 + e2;
    float probs[3] = {e0 / sum, e1 / sum, e2 / sum};
    return probs[HELLO_ISRO_CLASS_ID];
}

static void on_wake_detected(float latency_ms) {
    Serial.printf("\n⚡ *** HELLO ISRO DETECTED *** (Latency: %.2f ms)\n\n", latency_ms);
    ESP_LOGI(TAG, "*** HELLO ISRO DETECTED ***");
}

// =============================================================================
//  Recording + upload (everything here is created on demand and freed after)
// =============================================================================
static void write16(File &file, uint16_t v) {
    uint8_t b[] = {(uint8_t)v, (uint8_t)(v >> 8)};
    file.write(b, sizeof(b));
}
static void write32(File &file, uint32_t v) {
    uint8_t b[] = {(uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24)};
    file.write(b, sizeof(b));
}
static void writeWavHeader(File &file, uint32_t dataSize) {
    file.seek(0);
    file.write((const uint8_t *)"RIFF", 4);
    write32(file, 36 + dataSize);
    file.write((const uint8_t *)"WAVE", 4);
    file.write((const uint8_t *)"fmt ", 4);
    write32(file, 16);
    write16(file, 1);                    // PCM
    write16(file, 1);                    // mono
    write32(file, SAMPLE_RATE);
    write32(file, SAMPLE_RATE * 2);
    write16(file, 2);                    // block align
    write16(file, 16);                   // bits per sample
    file.write((const uint8_t *)"data", 4);
    write32(file, dataSize);
}

static bool connectWiFi() {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    Serial.print("Connecting to Wi-Fi...");
    uint32_t start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 20000) {
        delay(300);
        Serial.print(".");
    }
    Serial.println();
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("Wi-Fi connection failed.");
        return false;
    }
    Serial.print("ESP32 IP: ");
    Serial.println(WiFi.localIP());
    return true;
}

static void wifiOff() {
    WiFi.disconnect(true);
    WiFi.mode(WIFI_OFF);
}

static bool recordAudio() {
    Serial.printf("Recording %u seconds...\n", (unsigned)RECORD_SECONDS);

    size_t freeFlash = LittleFS.totalBytes() - LittleFS.usedBytes();
    if (freeFlash < EXPECTED_AUDIO_BYTES + 8192) {
        Serial.printf("ERROR: Not enough LittleFS space (%u free, need %u)\n",
                      (unsigned)freeFlash, (unsigned)(EXPECTED_AUDIO_BYTES + 8192));
        return false;
    }

    File file = LittleFS.open(WAV_PATH, "w");
    if (!file) {
        Serial.println("ERROR: Cannot create WAV file.");
        return false;
    }
    uint8_t header[44] = {};
    if (file.write(header, sizeof(header)) != sizeof(header)) {
        file.close();
        return false;
    }

    // Recording buffers: allocated now, freed at the end
    int32_t *raw = (int32_t *)malloc(AUDIO_CHUNK_SAMPLES * sizeof(int32_t));
    int16_t *pcm = (int16_t *)malloc(REC_STAGE_SAMPLES * sizeof(int16_t));
    if (!raw || !pcm) {
        Serial.println("ERROR: Cannot allocate recording buffers.");
        free(raw); free(pcm);
        file.close();
        return false;
    }

    uint32_t bytesWritten = 0;
    size_t staged = 0;
    bool ok = true;
    uint32_t start = millis();

    auto flushStage = [&]() -> bool {
        size_t bytes = staged * sizeof(int16_t);
        if (bytes == 0) return true;
        size_t w = file.write((const uint8_t *)pcm, bytes);
        if (w != bytes) {
            Serial.println("ERROR: Filesystem write failed.");
            return false;
        }
        bytesWritten += w;
        staged = 0;
        return true;
    };

    while (bytesWritten + staged * 2 < EXPECTED_AUDIO_BYTES) {
        if (millis() - start > RECORD_SECONDS * 1000UL + 5000UL) {
            Serial.println("ERROR: Recording timed out.");
            ok = false;
            break;
        }

        size_t bytesRead = 0;
        esp_err_t err = i2s_channel_read(mic_rx, raw, AUDIO_CHUNK_SAMPLES * sizeof(int32_t),
                                         &bytesRead, 1000);
        if (err != ESP_OK && err != ESP_ERR_TIMEOUT) {
            Serial.printf("ERROR: I2S read failed (%d)\n", (int)err);
            ok = false;
            break;
        }

        size_t count = bytesRead / sizeof(int32_t);
        size_t remaining = (EXPECTED_AUDIO_BYTES - bytesWritten - staged * 2) / 2;
        if (count > remaining) count = remaining;

        for (size_t i = 0; i < count; i++) {
            int32_t s = raw[i] >> 14;     // same gain as the original recorder
            if (s > 32767) s = 32767;
            if (s < -32768) s = -32768;
            pcm[staged + i] = (int16_t)s;
        }
        staged += count;

        if (staged + AUDIO_CHUNK_SAMPLES > REC_STAGE_SAMPLES) {
            if (!flushStage()) { ok = false; break; }
        }
    }

    if (ok && !flushStage()) ok = false;

    if (ok) writeWavHeader(file, bytesWritten);
    file.close();
    free(raw);
    free(pcm);

    Serial.printf("Recording complete: %lu bytes\n", (unsigned long)bytesWritten);
    if (!ok || bytesWritten == 0) {
        Serial.println("No valid audio captured.");
        return false;
    }
    return true;
}

static bool uploadAudio() {
    if (!connectWiFi()) return false;

    File file = LittleFS.open(WAV_PATH, "r");
    if (!file) {
        Serial.println("ERROR: Cannot reopen recording.");
        return false;
    }
    size_t fileSize = file.size();
    if (fileSize <= 44) {
        Serial.println("ERROR: WAV file is empty.");
        file.close();
        return false;
    }

    WiFiClient client;
    HTTPClient http;
    http.setConnectTimeout(10000);
    http.setTimeout(30000);

    if (!http.begin(client, UPLOAD_URL)) {
        Serial.println("ERROR: HTTP initialization failed.");
        file.close();
        return false;
    }
    http.addHeader("Content-Type", "audio/wav");

    Serial.printf("Uploading %u bytes...\n", (unsigned)fileSize);

    // Stream from flash instead of loading the whole WAV into RAM
    int responseCode = http.sendRequest("POST", &file, fileSize);
    String response = http.getString();

    Serial.printf("HTTP status: %d\n", responseCode);
    Serial.println(response);

    http.end();
    file.close();

    if (responseCode >= 200 && responseCode < 300) {
        Serial.println("Upload successful.");
        return true;
    }
    Serial.println("Upload failed. Check the backend logs.");
    return false;
}

// Full record -> upload session. Keyword spotting is stopped for its duration.
static void record_and_upload_session() {
    Serial.println("▶ 's' received: keyword spotting STOPPED, starting recording session.");
    pause_audio();                       // stop wake-word capture
    digitalWrite(LED_PIN, HIGH);
    i2s_flush();                         // discard stale samples

    if (LittleFS.begin(true)) {
        if (recordAudio()) {
            uploadAudio();               // Wi-Fi is set up inside, only now
        }
        LittleFS.remove(WAV_PATH);       // free the flash space again
        LittleFS.end();
    } else {
        Serial.println("ERROR: LittleFS initialization failed.");
    }

    wifiOff();                           // release Wi-Fi heap before resuming KWS
    digitalWrite(LED_PIN, LOW);

    size_t free_dram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    Serial.printf("📊 Free RAM after session: %u KB (DRAM)\n", (unsigned)(free_dram / 1024));
    Serial.println("🎧 Resuming keyword spotting...\n");
    resume_audio();
}

// LED on + wait 4 s for 's' on the serial monitor
static void wake_prompt_window() {
    digitalWrite(LED_PIN, HIGH);
    while (Serial.available()) Serial.read();    // discard old keystrokes
    Serial.println("💡 LED ON - send 's' within 4 seconds to start recording...");

    uint32_t t0 = millis();
    bool got_s = false;
    while (!got_s && millis() - t0 < S_WAIT_MS) {
        while (Serial.available()) {
            char c = (char)Serial.read();
            if (c == 's' || c == 'S') { got_s = true; break; }
        }
        vTaskDelay(pdMS_TO_TICKS(10));
    }

    if (got_s) {
        record_and_upload_session();             // handles LED + resume
    } else {
        digitalWrite(LED_PIN, LOW);
        Serial.println("⏱ No 's' received - continuing keyword spotting.\n");
        reset_detection();                       // avoid re-triggering on old audio
    }
}

// =============================================================================
void setup() {
    Serial.begin(115200);
    delay(500);

    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);

    Serial.println("\n=============================================");
    Serial.println("  ESP32-S3 Offline Wake-Word: HELLO ISRO      ");
    Serial.println("=============================================\n");

    g_ring_mutex = xSemaphoreCreateMutex();
    if (!g_ring_mutex) fatal("Mutex creation failed");
    if (!allocate_buffers()) fatal("Memory allocation failed");
    if (!mic_i2s_init())     fatal("Mic init failed");
    mfcc_frontend_init();
    if (!tflm_init())        fatal("TFLM init failed");

    size_t free_dram  = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t free_psram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    Serial.printf("📊 Initial Free RAM: %u KB (DRAM) | %u KB (PSRAM)\n",
                  (unsigned)(free_dram / 1024), (unsigned)(free_psram / 1024));

    g_last_audio_ms = millis();
    xTaskCreatePinnedToCore(audio_task, "audio", 6144, NULL, 5, NULL, 0);

    ESP_LOGI(TAG, "Listening continuously for 'Hello ISRO'...");
}

void loop() {
    // Wait until 0.5 s of new audio has arrived (audio task fills the ring)
    if (g_new_samples < BLOCK_SAMPLES) {
        if (millis() - g_last_audio_ms > 2000) {
            Serial.println("⚠ No audio for 2 s - restarting I2S.");
            recover_audio();
        }
        vTaskDelay(pdMS_TO_TICKS(5));
        return;
    }

    int64_t t_start = esp_timer_get_time();

    if (!snapshot_ring()) return;        // still filling the first 1 s

    float hello_prob;
    if (is_silence(g_linear, NUM_SAMPLES)) {
        hello_prob = 0.001f;             // skip MFCC + TFLM in silence
    } else {
        hello_prob = run_inference();
    }

    int64_t t_end = esp_timer_get_time();
    float proc_time_us = (float)(t_end - t_start);
    float latency_ms = proc_time_us / 1000.0f;
    float block_time_us = BLOCK_SECONDS * 1000000.0f;
    float cpu_usage_pct = (proc_time_us / block_time_us) * 100.0f;

    // Smooth over 3 frames
    prob_history[hist_idx] = hello_prob;
    hist_idx = (hist_idx + 1) % SMOOTHING_WINDOW;
    hist_count = std::min(hist_count + 1, SMOOTHING_WINDOW);
    float smoothed = 0;
    for (int i = 0; i < hist_count; i++) smoothed += prob_history[i];
    smoothed /= hist_count;

    bool detected = false;
    if (cooldown > 0) {
        cooldown--;
        positive_count = 0;
    } else if (smoothed >= THRESHOLD) {
        positive_count++;
        if (positive_count >= REQUIRED_POSITIVES) {
            on_wake_detected(latency_ms);
            positive_count = 0;
            cooldown = COOLDOWN_BLOCKS;
            detected = true;
        }
    } else {
        positive_count = 0;
    }

    size_t free_dram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t min_free_dram = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    Serial.printf("p=%.3f smoothed=%.3f | Latency: %.2f ms | CPU: %.1f%% | Free RAM: %u KB (Min: %u KB)\n",
                  hello_prob, smoothed, latency_ms, cpu_usage_pct,
                  (unsigned)(free_dram / 1024), (unsigned)(min_free_dram / 1024));

    if (detected) {
        wake_prompt_window();            // LED on, 4 s for 's', else carry on
    }

    vTaskDelay(1);
}