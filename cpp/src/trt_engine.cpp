#include "velotrack/trt_engine.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace velotrack {

namespace {
void checkCuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}
}  // namespace

// --- DeviceBuffer ---

DeviceBuffer::DeviceBuffer(size_t bytes) : bytes_(bytes) {
  if (bytes_ > 0) checkCuda(cudaMalloc(&ptr_, bytes_), "cudaMalloc");
}

DeviceBuffer::~DeviceBuffer() {
  if (ptr_) cudaFree(ptr_);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : ptr_(std::exchange(other.ptr_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
  if (this != &other) {
    if (ptr_) cudaFree(ptr_);
    ptr_ = std::exchange(other.ptr_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
  }
  return *this;
}

void DeviceBuffer::copyFromHostAsync(const void* src, size_t nbytes, cudaStream_t stream) const {
  if (nbytes > bytes_) throw std::runtime_error("DeviceBuffer::copyFromHostAsync overflow");
  if (nbytes > 0) {
    checkCuda(cudaMemcpyAsync(ptr_, src, nbytes, cudaMemcpyHostToDevice, stream), "cudaMemcpy H2D");
  }
}

void DeviceBuffer::copyToHostAsync(void* dst, size_t nbytes, cudaStream_t stream) const {
  if (nbytes > bytes_) throw std::runtime_error("DeviceBuffer::copyToHostAsync overflow");
  if (nbytes > 0) {
    checkCuda(cudaMemcpyAsync(dst, ptr_, nbytes, cudaMemcpyDeviceToHost, stream), "cudaMemcpy D2H");
  }
}

void DeviceBuffer::zeroAsync(cudaStream_t stream) const {
  if (bytes_ > 0) checkCuda(cudaMemsetAsync(ptr_, 0, bytes_, stream), "cudaMemsetAsync");
}

// --- CudaStream ---

CudaStream::CudaStream() {
  checkCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
}

CudaStream::~CudaStream() {
  if (stream_) cudaStreamDestroy(stream_);
}

void CudaStream::synchronize() const { checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSync"); }

// --- TrtEngine ---

void TrtEngine::Logger::log(Severity severity, const char* msg) noexcept {
  if (severity <= Severity::kWARNING) {
    std::cerr << "[TRT] " << msg << "\n";
  }
}

TrtEngine::TrtEngine(const std::string& engine_path) {
  std::ifstream file(engine_path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("Cannot open TensorRT engine: " + engine_path);
  const std::streamsize size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char> blob(static_cast<size_t>(size));
  if (!file.read(blob.data(), size)) {
    throw std::runtime_error("Failed reading TensorRT engine: " + engine_path);
  }

  runtime_.reset(nvinfer1::createInferRuntime(logger_));
  if (!runtime_) throw std::runtime_error("createInferRuntime returned null");

  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) throw std::runtime_error("deserializeCudaEngine failed for: " + engine_path);

  context_.reset(engine_->createExecutionContext());
  if (!context_) throw std::runtime_error("createExecutionContext failed");
}

void TrtEngine::setInputShape(const std::string& name, const nvinfer1::Dims& dims) {
  if (!context_->setInputShape(name.c_str(), dims)) {
    throw std::runtime_error("setInputShape failed for tensor: " + name);
  }
}

void TrtEngine::setTensorAddress(const std::string& name, void* device_ptr) {
  if (!context_->setTensorAddress(name.c_str(), device_ptr)) {
    throw std::runtime_error("setTensorAddress failed for tensor: " + name);
  }
}

nvinfer1::Dims TrtEngine::getTensorShape(const std::string& name) const {
  return context_->getTensorShape(name.c_str());
}

void TrtEngine::enqueue(cudaStream_t stream) {
  if (!context_->enqueueV3(stream)) {
    throw std::runtime_error("TensorRT enqueueV3 returned false");
  }
}

std::vector<std::string> TrtEngine::tensorNames() const {
  std::vector<std::string> names;
  const int32_t n = engine_->getNbIOTensors();
  names.reserve(static_cast<size_t>(n));
  for (int32_t i = 0; i < n; ++i) names.emplace_back(engine_->getIOTensorName(i));
  return names;
}

}  // namespace velotrack
