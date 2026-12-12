#pragma once

#include <NvInfer.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace velotrack {

// Move-only RAII wrapper around cudaMalloc / cudaFree.
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(size_t bytes);
  ~DeviceBuffer();

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

  void* data() const { return ptr_; }
  size_t bytes() const { return bytes_; }

  void copyFromHostAsync(const void* src, size_t nbytes, cudaStream_t stream) const;
  void copyToHostAsync(void* dst, size_t nbytes, cudaStream_t stream) const;
  void zeroAsync(cudaStream_t stream) const;

 private:
  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

// Move-only RAII wrapper around a non-default cudaStream_t.
class CudaStream {
 public:
  CudaStream();
  ~CudaStream();
  CudaStream(const CudaStream&) = delete;
  CudaStream& operator=(const CudaStream&) = delete;

  cudaStream_t get() const { return stream_; }
  void synchronize() const;

 private:
  cudaStream_t stream_ = nullptr;
};

// Modern TensorRT 10/11 C++17 wrapper using setTensorAddress() + enqueueV3().
class TrtEngine {
 public:
  explicit TrtEngine(const std::string& engine_path);
  ~TrtEngine() = default;

  TrtEngine(const TrtEngine&) = delete;
  TrtEngine& operator=(const TrtEngine&) = delete;

  void setInputShape(const std::string& name, const nvinfer1::Dims& dims);
  void setTensorAddress(const std::string& name, void* device_ptr);
  nvinfer1::Dims getTensorShape(const std::string& name) const;
  void enqueue(cudaStream_t stream);

  std::vector<std::string> tensorNames() const;

 private:
  class Logger : public nvinfer1::ILogger {
   public:
    void log(Severity severity, const char* msg) noexcept override;
  };

  // Destruction order matters: context -> engine -> runtime -> logger.
  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

}  // namespace velotrack
