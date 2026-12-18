# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its kernels, its library and its tests.
add_library(mistral5_kernels STATIC src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/sdsa.cu
  src/models/mistral5/kernels/vision.cu)
target_include_directories(mistral5_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(mistral5_kernels PUBLIC ${_gpu_runtime_target})
set_target_properties(mistral5_kernels PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})   # the indexer's block-scaled mma
add_library(model_mistral5 STATIC src/models/mistral5/adapter.cpp src/models/mistral5/pack.cpp src/models/mistral5/model.cpp
  src/models/mistral5/prompt.cpp src/models/mistral5/experts.cpp src/models/mistral5/session.cpp src/models/mistral5/session_decode.cpp src/models/mistral5/session_batch.cpp
  src/models/mistral5/session_forward.cpp src/models/mistral5/session_mtp.cpp src/models/mistral5/session_prompt.cpp
  src/models/mistral5/session_state.cpp src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_mistral5 PUBLIC model tokenizer engine_session mistral5_kernels expert_tier tiers session_core kernels
  kernels_cpu mmq prefill_mxfp8 core vision_core cublas_library ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(mistral5_kernels_parity src/models/mistral5/kernels/kernels_parity.cpp)
  target_include_directories(mistral5_kernels_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kernels_parity PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_kernels_parity COMMAND mistral5_kernels_parity)
  add_executable(mistral5_mtp_draw_gpu_test src/models/mistral5/mtp_draw_gpu_test.cpp)
  target_include_directories(mistral5_mtp_draw_gpu_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_mtp_draw_gpu_test PRIVATE mistral5_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME mistral5_mtp_draw_gpu_test COMMAND mistral5_mtp_draw_gpu_test)
  add_executable(mistral5_vision_test src/models/mistral5/vision_test.cpp)
  target_link_libraries(mistral5_vision_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_vision_test COMMAND mistral5_vision_test)
  add_executable(mistral5_state_test src/models/mistral5/state_test.cpp)
  target_link_libraries(mistral5_state_test PRIVATE model_mistral5)
  basalt_cpu_test(NAME mistral5_state_test COMMAND mistral5_state_test)
  add_executable(mistral5_split_test src/models/mistral5/split_test.cpp)
  target_include_directories(mistral5_split_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  basalt_cpu_test(NAME mistral5_split_test COMMAND mistral5_split_test)
  # the session's checkpoints, parked cells and EMB on a real pack (GPU; the owner's window): configure with
  # -DBASALT_MISTRAL5_MODEL=/path/to/pack.basalt and optional -DBASALT_MISTRAL5_ARGS="--gpu;0,1;--gpu-mode;peer;..."
  find_package(Python3 3.12 COMPONENTS Interpreter QUIET)
  if(BASALT_MISTRAL5_MODEL AND Python3_Interpreter_FOUND)
    basalt_gpu_test(NAME mistral5_session_state_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mistral5/session_state_gpu_test.py
                            $<TARGET_FILE:basalt> ${BASALT_MISTRAL5_MODEL} ${BASALT_MISTRAL5_ARGS})
    set_tests_properties(mistral5_session_state_test PROPERTIES TIMEOUT 3600)
    # N slots in turns over one KV pool: identity per slot against one slot, reuse, park and restore, the budget's refusal (GPU)
    basalt_gpu_test(NAME mistral5_multislot_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mistral5/multislot_gpu_test.py
                            $<TARGET_FILE:basalt> ${BASALT_MISTRAL5_MODEL} -- ${BASALT_MISTRAL5_ARGS})
    set_tests_properties(mistral5_multislot_test PROPERTIES TIMEOUT 7200)
    # the batch window (P1): --diag-batch-check bitwise, the served tokens' identity and the speed against the slots in turns (GPU)
    basalt_gpu_test(NAME mistral5_batch_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mistral5/batch_gpu_test.py
                            $<TARGET_FILE:basalt> ${BASALT_MISTRAL5_MODEL} -- ${BASALT_MISTRAL5_ARGS})
    set_tests_properties(mistral5_batch_test PROPERTIES TIMEOUT 7200)
    # the host KV tier (--kv-host-cells): identity against the card's own KV at 32K and 128K, 4 slots filled together, the experts' copies, speed (GPU)
    basalt_gpu_test(NAME mistral5_kvint_test
                    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/mistral5/kvint_gpu_test.py
                            $<TARGET_FILE:basalt> ${BASALT_MISTRAL5_MODEL} -- ${BASALT_MISTRAL5_ARGS})
    set_tests_properties(mistral5_kvint_test PROPERTIES TIMEOUT 14400)
  endif()
endif()

# the host KV tier (src/models/mistral5/kvtier.hpp): its kernels join mistral5_kernels, its host side is its own library (linked into
# model_mistral5: --kv-host-cells); the CPU test replays the policy, the GPU test (the owner's window) checks the kernels against it
target_sources(mistral5_kernels PRIVATE src/models/mistral5/kernels/kvtier.cu)
add_library(mistral5_kvtier STATIC src/models/mistral5/kvtier.cpp)
target_include_directories(mistral5_kvtier PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src PRIVATE ${_gpu_include_directories})
target_link_libraries(mistral5_kvtier PUBLIC mistral5_kernels core expert_tier ${_gpu_runtime_target})
target_link_libraries(model_mistral5 PUBLIC mistral5_kvtier)
if(BUILD_TESTING)
  add_executable(mistral5_kvtier_test src/models/mistral5/kvtier_test.cpp)
  target_link_libraries(mistral5_kvtier_test PRIVATE mistral5_kvtier)
  basalt_cpu_test(NAME mistral5_kvtier_test COMMAND mistral5_kvtier_test)
  add_executable(mistral5_kvtier_gpu_test src/models/mistral5/kvtier_gpu_test.cpp)
  target_include_directories(mistral5_kvtier_gpu_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(mistral5_kvtier_gpu_test PRIVATE mistral5_kvtier)
  basalt_gpu_test(NAME mistral5_kvtier_gpu_test COMMAND mistral5_kvtier_gpu_test)
endif()

# the phase recorder (phase.hpp): off unless --exp phase_log=1 / MISTRAL5_PHASE=1; one M5PH line per window on stderr
add_library(mistral5_phase STATIC src/models/mistral5/phase.cpp)
target_include_directories(mistral5_phase PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${_gpu_include_directories})
target_link_libraries(mistral5_phase PUBLIC core ${_gpu_runtime_target})
target_link_libraries(model_mistral5 PUBLIC mistral5_phase)
if(BUILD_TESTING)
  add_executable(mistral5_phase_test src/models/mistral5/phase_test.cpp)
  target_link_libraries(mistral5_phase_test PRIVATE mistral5_phase)
  basalt_cpu_test(NAME mistral5_phase_test COMMAND mistral5_phase_test)
  # captured graphs' spans (event nodes) read only in the windows that launch them (GPU; the lead's window, ~1 s)
  add_executable(mistral5_phase_gpu_test src/models/mistral5/phase_gpu_test.cpp)
  target_link_libraries(mistral5_phase_gpu_test PRIVATE mistral5_phase)
  basalt_gpu_test(NAME mistral5_phase_gpu_test COMMAND mistral5_phase_gpu_test)
endif()
