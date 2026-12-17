# Low Latency Voice Activator For Edge Devices

A low-latency voice activator that detects the custom wake phrase **“Hello ISRO”** using audio features and machine learning. The goal is to perform wake-word detection locally on an edge device, so audio does not need to be continuously transmitted over Wi-Fi.

## Project idea

The system is designed around an **ESP32-S3** and an **INMP441 I²S digital microphone**. The microphone captures audio, and the device continuously checks for the wake phrase **“Hello ISRO”**. When the phrase is detected, the relevant audio is prepared for transfer over Wi-Fi to a **Flask-based web backend**, where recordings can be stored and reviewed.

The project focuses on reducing unnecessary audio transmission while providing a simple way to capture and access audio after wake-word activation.

## How it is made

1. **Audio dataset:** A custom dataset of 1,934 WAV recordings was prepared in three classes: `HelloISRO`, `Others`, and `Noise`. The data was divided into 1,550 training samples and 384 testing samples.
2. **Preprocessing:** Audio files were validated, converted to mono, resampled to 16 kHz, adjusted to one second by cropping or padding, and peak-normalized.
3. **Feature extraction:** Thirteen MFCC coefficients were extracted from each clip. Their mean, standard deviation, minimum, and maximum were calculated, producing a 52-value feature vector per recording.
4. **Model training:** Several classical machine-learning classifiers were compared. HistGradientBoosting was selected and tuned using stratified five-fold cross-validation with macro-F1 as the selection metric.
5. **Model export:** The selected model was exported to C source/header files (`model.c` and `model.h`) as part of the embedded-deployment workflow.
6. **Device and backend workflow:** The intended device setup uses the ESP32-S3 to capture microphone audio and make the wake-word decision locally. After detection, the captured audio is sent over Wi-Fi to a Flask backend for recording storage and browser-based review.

## Model result

The tuned HistGradientBoosting model achieved:

- **Test accuracy:** 90.10%
- **Macro-F1:** 0.9060
- **HelloISRO detections:** 80 out of 82 test recordings (97.56%)

An additional input-feature quantization experiment achieved **90.62% test accuracy** and **99.48% prediction agreement** with the original model. This experiment quantizes the input features; it should not be interpreted as full INT8 quantization of the model.

## Current scope

The dataset preparation, feature extraction, model comparison, tuning, evaluation, and C-file export are documented in the Python notebook. The ESP32-S3 end-to-end deployment and real-device measurements—such as inference latency, RAM usage, CPU utilization, and power consumption—require hardware validation and should not be inferred from the notebook results.

## Technologies

- **Hardware target:** ESP32-S3
- **Microphone:** INMP441 I²S digital MEMS microphone
- **Programming / ML:** Python, librosa, scikit-learn
- **Audio features:** MFCC
- **Backend concept:** Flask
- **Model output:** C source and header files

*Folder names above describe a suggested organization; adjust them to match the actual repository.*
