# Voice Controlled LED

Vietnamese keyword spotting on nRF52840 using TinyML.

## Hardware
- nRF52840
- INMP441 I2S microphone
- LED

## Software
- nRF Connect SDK v3.4.1
- Zephyr RTOS
- TensorFlow Lite Micro
- CMSIS-DSP and CMSIS-NN

## Audio processing
- 16 kHz mono PCM
- 1-second audio
- 512-point FFT
- 256-sample hop length
- 13 MFCC coefficients
- CMN and Z-score normalization

## Model
- DS-CNN
- 13,060 parameters
- INT8 quantization
- Model size: approximately 32.34 KiB

## Classes
- BAT_DEN
- TAT_DEN
- unknown
- Noise

## Selected model results
- Group 5-fold CV accuracy: 76.88%
- Group CV Macro F1: 75.81%
- Random CV accuracy: approximately 93%

## Repository
- training_v3: Training and export pipeline
- experiments: Training experiments V3 to V7
- firmware_v3: Final optimized embedded firmware

Raw datasets and generated build outputs are not included.
The optional smoke test requires regenerated test vectors.
