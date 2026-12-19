cmake_minimum_required(VERSION 3.20.0)

find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})

project(nRF52840)

option(KWS_SMOKE_TEST "Chi chay kiem tra nhanh (khong can mic)" OFF)

target_include_directories(app PRIVATE dsp app export)
target_sources(app PRIVATE
    app/inference.cc
    app/kws_decision.c
    dsp/mfcc.c
    dsp/kws_features.c
    )
option(KWS_USE_CMSIS_DSP "Use CMSIS real FFT" ON)
if(KWS_USE_CMSIS_DSP)
    target_sources(app PRIVATE dsp/fft_cmsis.c)
    target_compile_definitions(app PRIVATE USE_CMSIS_DSP)
else()
    target_sources(app PRIVATE dsp/fft_portable.c)
endif()

if(KWS_SMOKE_TEST)
    target_sources(app PRIVATE app/main_smoke_test.c)
else()
    target_sources(app PRIVATE app/main.c app/audio_i2s_zephyr.c app/audio_process.c)
endif()