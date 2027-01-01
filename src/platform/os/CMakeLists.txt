# The OS leaves. The Linux build and the Windows platform-only build
# (GUFO_PLATFORM_ONLY) share this list.
add_library(gufo_platform STATIC
  env.cpp
  gpu_runtime_defaults.cpp
  library.cpp
  module.cpp
  mapped_file.cpp
  net.cpp
  shutdown_signal.cpp
  process.cpp
  publish.cpp
  os_info.cpp
  program_path.cpp
  cpu_topology.cpp
  storage_medium.cpp
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/fs_posix.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/pages_posix.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/page_pin_linux.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/kfd_map_linux.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_queue_remap_linux.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/process_posix.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_budget_posix.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/rdma_linux.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/storage_medium_linux.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:${CMAKE_CURRENT_SOURCE_DIR}/utf8_console_posix.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/fs_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/pages_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/page_pin_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/kfd_map_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_queue_remap_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/process_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/gpu_budget_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/rdma_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/storage_medium_windows.cpp>"
  "$<$<PLATFORM_ID:Windows>:${CMAKE_CURRENT_SOURCE_DIR}/utf8_console_windows.cpp>")
target_include_directories(gufo_platform PRIVATE ${PROJECT_SOURCE_DIR})
# <linux/kfd_ioctl.h> includes <drm/drm.h>. Nix and newer Arch linux-api-headers
# (7.x) ship it at /usr/include/drm; libdrm installs the same header flat in
# /usr/include/libdrm, and older linux-api-headers (SteamOS 6.15) ship none.
# Stage a drm/ directory over libdrm's copy so such a host still builds.
if(NOT WIN32)
  find_path(GUFO_KFD_DRM_INCLUDE_DIR NAMES drm/drm.h)
  if(NOT GUFO_KFD_DRM_INCLUDE_DIR)
    find_path(GUFO_LIBDRM_INCLUDE_DIR NAMES drm.h PATH_SUFFIXES libdrm)
    if(GUFO_LIBDRM_INCLUDE_DIR)
      set(GUFO_KFD_DRM_SHIM_DIR "${CMAKE_CURRENT_BINARY_DIR}/kfd-drm-shim")
      file(WRITE "${GUFO_KFD_DRM_SHIM_DIR}/drm/drm.h" "#include <drm.h>\n")
      set(GUFO_KFD_DRM_INCLUDE_DIR "${GUFO_KFD_DRM_SHIM_DIR}")
    endif()
  endif()
  if(GUFO_KFD_DRM_INCLUDE_DIR)
    target_include_directories(gufo_platform PRIVATE "${GUFO_KFD_DRM_INCLUDE_DIR}")
  endif()
  if(GUFO_LIBDRM_INCLUDE_DIR)
    target_include_directories(gufo_platform PRIVATE "${GUFO_LIBDRM_INCLUDE_DIR}")
  endif()
endif()
target_compile_definitions(gufo_platform PRIVATE
  GUFO_FFMPEG_EXECUTABLE="${GUFO_FFMPEG_EXECUTABLE}"
  GUFO_FFPROBE_EXECUTABLE="${GUFO_FFPROBE_EXECUTABLE}")
target_link_libraries(gufo_platform PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
if (WIN32)
  # WinSock (net), process memory counters (logging), BCrypt and the registry
  # (os_info). The leaf owns them so every project adding it links them,
  # including the platform-only build and the isolated extension fixture.
  set(GUFO_PLATFORM_LIBS ws2_32 iphlpapi bcrypt advapi32)
  set(GUFO_PLATFORM_LIBS ${GUFO_PLATFORM_LIBS} PARENT_SCOPE)
  target_link_libraries(gufo_platform PUBLIC ${GUFO_PLATFORM_LIBS})
endif()
