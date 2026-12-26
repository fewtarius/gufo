#ifndef GUFO_TESTS_SUPPORT_HIP_DEVICE_BUFFER_HPP_
#define GUFO_TESTS_SUPPORT_HIP_DEVICE_BUFFER_HPP_

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <utility>
#include <vector>

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include "src/runtime/hip/hip_utils.hpp"

namespace gufo::test {

/// Page-locked host storage, the host side of a copy.
///
/// Pageable host memory that is freed and reallocated at the same address is
/// not reliably readable by a GPU copy on these UMA parts: a copy faults on a
/// page inside the buffer, or returns contents a kernel had already replaced.
/// Two tests hit this before it was pinned down (the HC mixer's readback and
/// the matrix-core decode's cache upload), both with a buffer the allocator
/// had recycled. Pinned memory keeps its mapping for as long as it lives, so
/// it is what every copy stages through.
template<typename T>
class HostBuffer {
public:
  explicit HostBuffer(std::size_t size) : size_(size) {
    if (size_ != 0) {
      HIP_CHECK(
          hipHostMalloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T)));
    }
  }

  ~HostBuffer() {
    if (data_ != nullptr) {
      (void)hipFreeHost(data_);
    }
  }

  HostBuffer(const HostBuffer&) = delete;
  HostBuffer& operator=(const HostBuffer&) = delete;

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return size_ * sizeof(T); }

private:
  T* data_{nullptr};
  std::size_t size_{0};
};

/// Small move-only owner for test-only HIP allocations.
template<typename T>
class DeviceBuffer {
public:
  DeviceBuffer() = default;

  explicit DeviceBuffer(std::size_t size) : size_(size) {
    if (size_ != 0) {
      HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&data_), size_ * sizeof(T)));
    }
  }

  explicit DeviceBuffer(std::span<const T> values)
      : DeviceBuffer(values.size()) {
    CopyFrom(values);
  }

  explicit DeviceBuffer(const std::vector<T>& values)
      : DeviceBuffer(std::span<const T>(values)) {}

  ~DeviceBuffer() {
    if (data_ != nullptr) {
      (void)hipFree(data_);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0)) {}

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      if (data_ != nullptr) {
        (void)hipFree(data_);
      }
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  [[nodiscard]] T* data() noexcept { return data_; }
  [[nodiscard]] const T* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

  void CopyFrom(std::span<const T> values) {
    if (values.size() != size_) {
      std::abort();
    }
    if (values.empty()) {
      return;
    }
    HostBuffer<T> staged(size_);
    std::copy(values.begin(), values.end(), staged.data());
    HIP_CHECK(
        hipMemcpy(data_, staged.data(), staged.bytes(), hipMemcpyHostToDevice));
  }

  [[nodiscard]] std::vector<T> CopyToHost() const {
    if (size_ == 0) {
      return {};
    }
    HostBuffer<T> staged(size_);
    HIP_CHECK(
        hipMemcpy(staged.data(), data_, staged.bytes(), hipMemcpyDeviceToHost));
    return std::vector<T>(staged.data(), staged.data() + size_);
  }

private:
  T* data_{nullptr};
  std::size_t size_{0};
};

}  // namespace gufo::test
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_TESTS_SUPPORT_HIP_DEVICE_BUFFER_HPP_
