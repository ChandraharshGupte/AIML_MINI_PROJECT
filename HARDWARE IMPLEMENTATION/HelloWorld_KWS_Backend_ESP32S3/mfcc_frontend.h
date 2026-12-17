// On-device MFCC frontend replicating kws_pipeline.py's MFCC(cfg) class
// (torchaudio.transforms.MFCC defaults: mel_scale="htk", dct_type=2,
// norm="ortho", log_mels=False -> AmplitudeToDB with per-clip max
// subtraction + 80dB floor).
//
// Config values are hardcoded to match kws_pipeline.Config():
//   sample_rate=16000, n_fft=512, win_length=480, hop_length=160,
//   n_mels=40, f_min=20, f_max=4000, n_mfcc=13, seconds=1.0
//
// IMPORTANT: verify this against 03_validate_features.py before trusting
// it. FFT frame alignment and reflect-padding at clip edges are the parts
// most likely to drift from torch.stft's exact behavior.
#pragma once
#include <cstdint>

#define SAMPLE_RATE   16000
#define NUM_SAMPLES   16000   // 1 second window
#define N_FFT         512
#define WIN_LENGTH    480
#define HOP_LENGTH    160
#define N_FRAMES      101     // 1 + NUM_SAMPLES / HOP_LENGTH
#define N_MELS        40
#define N_MFCC        13

#ifdef __cplusplus
extern "C" {
#endif

// Fills mfcc_out[N_MFCC * N_FRAMES] (row-major: mfcc_out[k*N_FRAMES + t])
// pcm: NUM_SAMPLES int16 samples (one second of raw mic audio, mono)
void mfcc_frontend_init();
void compute_mfcc(const int16_t *pcm, float *mfcc_out);

#ifdef __cplusplus
}
#endif
