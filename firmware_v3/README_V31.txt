Base: firmware_v3_fix.zip (Dec 9). Model and thresholds unchanged.
Default: CMSIS-DSP real FFT + DCT clipping hoisted out of inner loop.
CMSIS-NN: optional extra config cmsis_nn.conf; verify symbol in SDK menuconfig before use. Add -DEXTRA_CONF_FILE=cmsis_nn.conf to build CMake arguments if supported. Inspect generated .config and build.ninja for actual CMSIS-NN kernels. Do not assume enabled.
First smoke build: -DKWS_SMOKE_TEST=ON. Both A/B must pass. Then pristine normal build with -DKWS_SMOKE_TEST=OFF.
Fallback FFT: -DKWS_USE_CMSIS_DSP=OFF. If SDK rejects DSP config symbols, comment them out in prj.conf.
LAT values are microseconds. Divide by 1000 for ms. Start/last are VAD processing timestamps, not physical audio onset; queue backlog and block granularity affect accuracy. REJECT is not LED latency. GPIO rc=0 means successful write, not necessarily a state transition. Test alternating commands after mic check. No on-device compilation or validation performed here.
