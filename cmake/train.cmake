# cmake/train.cmake - libbasalt_train.so (src/train): the routed experts with a backward pass, for the trainer (train/).
# The engine does not link it.  -DBASALT_TRAIN=ON adds it to a build.
option(BASALT_TRAIN "Build libbasalt_train.so, the frozen experts of LoRA training" OFF)
if(BASALT_TRAIN)
  add_library(basalt_train SHARED src/train/experts.cpp src/train/experts_cpu.cpp src/train/experts_ram.cpp src/train/guard.cpp src/train/experts_card.cu src/train/streams.cu)
  target_include_directories(basalt_train PRIVATE include src)
  target_link_libraries(basalt_train PRIVATE model_file platform cublas_library ggml_quants warnings ${_gpu_runtime_target} Threads::Threads)
  set_source_files_properties(src/train/experts_cpu.cpp PROPERTIES COMPILE_OPTIONS "${_isa_avx2_flags};-mbmi2;-O3")
  set_target_properties(basalt_train PROPERTIES CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden
                        POSITION_INDEPENDENT_CODE ON LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_SOURCE_DIR}/bin>")
  # the static libraries it takes in
  set_target_properties(model_file platform cublas_library PROPERTIES POSITION_INDEPENDENT_CODE ON)
endif()
