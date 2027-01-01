#pragma once
#include <algorithm>
#include <cstdio>
#include <hip/hip_runtime.h>
#include <stdexcept>
#include <utility>

inline void ok(hipError_t e)
{
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}

template <class T = float> class HipBuf
{
public:
  HipBuf() = default;
  explicit HipBuf(size_t n, bool zero = true) : ptr_(alloc_mem(n, zero)) {}
  ~HipBuf() { reset(); }
  HipBuf(const HipBuf &) = delete;
  HipBuf &operator=(const HipBuf &) = delete;
  HipBuf(HipBuf &&o) noexcept : ptr_(o.ptr_) { o.ptr_ = nullptr; }
  HipBuf &operator=(HipBuf &&o) noexcept
  {
    if (this != &o)
      reset(), ptr_ = o.ptr_, o.ptr_ = nullptr;
    return *this;
  }
  void reset() noexcept
  {
    if (ptr_)
    {
      (void)hipFree(ptr_);
      ptr_ = nullptr;
    }
  }
  T *get() const noexcept { return ptr_; }
  operator T *() const noexcept { return ptr_; }

private:
  T *ptr_ = nullptr;
  static T *alloc_mem(size_t n, bool zero)
  {
    if (n > SIZE_MAX / sizeof(T))
      throw std::runtime_error("device allocation overflow");
    if (n == 0)
      return nullptr;
    T *p = nullptr;
    ok(hipMalloc(&p, n * sizeof(T)));
    if (zero)
    {
      const hipError_t e = hipMemset(p, 0, n * sizeof(T));
      if (e != hipSuccess)
      {
        (void)hipFree(p);
        ok(e);
      }
    }
    return p;
  }
};

inline _Float16 *f16(const HipBuf<unsigned char> &b) { return reinterpret_cast<_Float16 *>(b.get()); }

struct FileGuard
{
  FILE *f = nullptr;
  explicit FileGuard(FILE *p) : f(p) {}
  ~FileGuard()
  {
    if (f)
      fclose(f);
  }
  FileGuard(const FileGuard &) = delete;
  FileGuard &operator=(const FileGuard &) = delete;
};
