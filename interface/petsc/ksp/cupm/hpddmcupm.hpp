#pragma once

#define HPDDM_MIXED_PRECISION 1
#include <petsc/private/petschpddm.h>
#include <petsc/private/deviceimpl.h>
#include <../src/sys/objects/device/impls/cupm/cupmthrustutility.hpp>
#include <../src/sys/objects/device/impls/cupm/kernels.hpp>
#include <thrust/device_ptr.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/find.h>
#include <thrust/transform.h>

#include <petsc/private/cupmobject.hpp>

#if PetscDefined(USING_NVCC)
  #include <cub/block/block_reduce.cuh>
using KSPHPDDMDotReduce = cub::BlockReduce<PetscScalar, 256>;
#else
  #include <hipcub/block/block_reduce.hpp>
using KSPHPDDMDotReduce = hipcub::BlockReduce<PetscScalar, 256>;
#endif

// Basis block i and RHS nu produce output i * mu + nu. Split long local columns across blocks.
static __global__ void KSPHPDDMBatchedDotKernel(int n, int mu, size_t count, const PetscScalar *basis, const PetscScalar *x, PetscScalar *partial)
{
  __shared__ KSPHPDDMDotReduce::TempStorage storage;

  for (size_t pair = blockIdx.x; pair < count; pair += gridDim.x) {
    const PetscScalar *const a   = basis + pair * n;
    const PetscScalar *const b   = x + (pair % mu) * n;
    PetscScalar              sum = 0;

    for (size_t row = blockIdx.y * blockDim.x + threadIdx.x; row < static_cast<size_t>(n); row += gridDim.y * blockDim.x) sum += PetscConj(a[row]) * b[row];
    sum = KSPHPDDMDotReduce(storage).Sum(sum);
    if (!threadIdx.x) partial[pair * gridDim.y + blockIdx.y] = sum;
    __syncthreads();
  }
}

// Prevent NVCC from copying dynamically indexed kernel arguments to each thread's stack.
#if defined(__grid_constant__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
  #define KSPHPDDM_GRID_CONSTANT __grid_constant__
#else
  #define KSPHPDDM_GRID_CONSTANT
#endif

// Pass short tiles of coefficients and convergence dimensions by value.
static constexpr int KSPHPDDMColumns = 32;

// Limit the kernel argument to 2 KiB for both real and complex coefficients.
template <typename T>
using KSPHPDDMCoefficients = Petsc::device::cupm::kernels::util::Coefficients<T[2048 / sizeof(T)]>;

using KSPHPDDMGMRESDimensions = Petsc::device::cupm::kernels::util::Coefficients<short[KSPHPDDMColumns]>;
using KSPHPDDMScales          = Petsc::device::cupm::kernels::util::Coefficients<PetscReal[KSPHPDDMColumns]>;

// Projection uses k basis vectors. For correction, k is zero and each RHS supplies its own dimension.
template <class Coefficients = const PetscScalar *>
static __global__ void KSPHPDDMGMRESBasisKernel(int n, int mu, int k, size_t count, const KSPHPDDM_GRID_CONSTANT KSPHPDDMGMRESDimensions dimensions, const PetscScalar *basis, const KSPHPDDM_GRID_CONSTANT Coefficients coeff, bool add, PetscScalar *v)
{
  const size_t i      = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(n) * mu;

  if (i < count) {
    const int   col = i / n, dim = k ? k : PetscAbsInt(dimensions[col]);
    PetscScalar sum = 0;
    for (int j = 0; j < dim; ++j) sum += basis[j * stride + i] * coeff[static_cast<size_t>(j) * mu + col];
    if (k) v[i] -= sum;
    else if (!add) v[i] = sum;
    else if (dim) v[i] += sum;
  }
}

static __global__ void KSPHPDDMScaleKernel(int n, size_t size, unsigned int mask, const KSPHPDDM_GRID_CONSTANT KSPHPDDMScales scale, bool normalize, PetscScalar *v, PetscScalar *p)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (i < size) {
    const int j = i / n;

    if (mask & (1u << j)) {
      v[i] = 0;
      if (p) p[i] = 0;
    } else if (normalize) v[i] *= scale[j];
  }
}

static __global__ void KSPHPDDMCGUpdateSolutionKernel(int n, size_t size, const KSPHPDDM_GRID_CONSTANT KSPHPDDMScales alpha, const PetscScalar *p, const PetscScalar *ap, PetscScalar *x, PetscScalar *r)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (i < size) {
    const PetscReal a = alpha[i / n];

    if (a != 0) {
      x[i] += a * p[i];
      r[i] -= a * ap[i];
    }
  }
}

static __global__ void KSPHPDDMCGUpdateDirectionKernel(int n, int columns, size_t stride, int k, const KSPHPDDM_GRID_CONSTANT KSPHPDDMCoefficients<PetscReal> beta, const PetscScalar *z, const PetscScalar *basis, PetscScalar *p)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (i < static_cast<size_t>(n) * columns) {
    const int   nu    = i / n;
    PetscScalar value = z[i];

    for (int j = 0; j < k; ++j) {
      const PetscReal b = beta[j * columns + nu];

      if (b != 0) value += b * basis[static_cast<size_t>(j) * stride + i];
    }
    p[i] = value;
  }
}

#undef KSPHPDDM_GRID_CONSTANT

struct KSPHPDDMNonzero {
  PETSC_HOSTDEVICE_INLINE_DECL bool operator()(const PetscScalar &v) const noexcept { return PetscAbsScalar(v) > HPDDM_EPS; }
};

template <Petsc::device::cupm::DeviceType T>
class KSPHPDDMCUPM : Petsc::device::cupm::impl::CUPMObject<T> {
  PETSC_CUPMOBJECT_HEADER(T);
  // HPDDM uses the host BLAS and MPI scalar representation for its small dense systems.
  template <class Scalar>
  using HostScalar            = std::conditional_t<PetscDefined(USE_COMPLEX), std::complex<HPDDM::underlying_type<Scalar>>, Scalar>;
  using K                     = HostScalar<PetscScalar>;
  PetscDeviceContext context_ = nullptr;
  cupmBlasHandle_t   handle_  = nullptr;
  cupmStream_t       stream_  = nullptr;
  PetscMPIInt        size_    = 1;
  K                 *vectors_ = nullptr, *coefficients_ = nullptr;
  K                 *dotPartial_ = nullptr, *split_ = nullptr;
  size_t             dotCapacity_ = 0, coefficientCapacity_ = 0;
  std::vector<K>     hostScalars_;

  static const cupmScalar_t *cast(const K *p) { return cupmScalarPtrCast(scalar(p)); }
  static cupmScalar_t       *cast(K *p) { return cupmScalarPtrCast(scalar(p)); }
  static PetscScalar        *scalar(K *p) { return reinterpret_cast<PetscScalar *>(p); }
  static const PetscScalar  *scalar(const K *p) { return reinterpret_cast<const PetscScalar *>(p); }

  template <class Scalar>
  PetscErrorCode copyToHost(Scalar *dst, const Scalar *src, size_t count)
  {
    PetscFunctionBegin;
    PetscCall(PetscCUPMMemcpyAsync(dst, src, count, cupmMemcpyDeviceToHost, stream_, true));
    PetscCallCUPM(cupmStreamSynchronize(stream_));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode reserve(K *&p, size_t &capacity, size_t count)
  {
    PetscFunctionBegin;
    if (count > capacity) {
      count = PetscMax(count, 2 * capacity);
      PetscCall(PetscDeviceFree(context_, p));
      PetscCall(PetscDeviceMalloc(context_, PETSC_MEMTYPE_CUPM(), count, alignof(PetscScalar), &p));
      capacity = count;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static int dotGroups(int n, size_t count) { return n && count > 1 ? PetscMin(64, 1 + (n - 1) / 2048) : 1; }

  static void sumDots(const K *partial, size_t count, int groups, PetscReal *dots)
  {
    for (size_t i = 0; i < count; ++i, partial += groups) {
      PetscReal sum = HPDDM::real(partial[0]);

      for (int j = 1; j < groups; ++j) sum += HPDDM::real(partial[j]);
      dots[i] = sum;
    }
  }

  PetscErrorCode dot(int n, const K *basis, const K *x, K *dots, int mu, int k, bool partials = false)
  {
    const size_t count = static_cast<size_t>(mu) * k;

    PetscFunctionBegin;
    if (n && count == 1) {
      CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_DEVICE);

      PetscCallCUPMBLAS(cupmBlasXdot(handle_, n, cast(basis), 1, cast(x), 1, cast(dots)));
    } else if (n && count) {
      const int  groups = dotGroups(n, count);
      const bool reduce = groups > 1 && !partials;
      const dim3 grid(static_cast<unsigned>(PetscMin(count, size_t(65535))), groups);

      if (reduce) PetscCall(reserve(dotPartial_, dotCapacity_, count * groups));
      PetscCallCUPM(cupmLaunchKernel(KSPHPDDMBatchedDotKernel, grid, 256, 0, stream_, n, mu, count, scalar(basis), scalar(x), scalar(reduce ? dotPartial_ : dots)));
      if (reduce) PetscCallCUPM(cupmLaunchKernel(Petsc::device::cupm::kernels::sum_dots<PetscScalar>, (grid.x + 127) / 128, 128, 0, stream_, count, groups, scalar(dotPartial_), scalar(dots)));
    } else PetscCall(PetscCUPMMemsetAsync(dots, 0, count, stream_, true));
    if (n) PetscCall(PetscLogGpuFlops((2.0 * n - 1) * count));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

public:
  PetscErrorCode orthogonalization(char id, int n, int k, int mu, const K *basis, K *v, K *h, const HPDDM::underlying_type<K> *, K *, MPI_Comm comm, HPDDM::underlying_type<K> *squared = nullptr)
  {
    const int    group  = id == HPDDM_ORTHOGONALIZATION_MGS ? 1 : k;
    const bool   staged = size_ > 1 && !use_gpu_aware_mpi;
    const size_t count  = static_cast<size_t>(k) * mu;
    const size_t stride = static_cast<size_t>(n) * mu;
    const int    groups = squared ? dotGroups(n, mu) : 0;
    const size_t tail   = static_cast<size_t>(groups) * mu;
    K *const     column = groups > 1 ? hostScalars_.data() : h;

    PetscFunctionBegin;
    PetscCall(reserve(coefficients_, coefficientCapacity_, count + tail));
    PetscCall(PetscLogGpuTimeBegin());
    // MGS requires a reduction and update before the next basis vector. CGS can use all k at once.
    for (int i = 0; i < k; i += group) {
      const size_t   offset = static_cast<size_t>(i) * mu;
      const K *const block  = basis + offset * n;
      K *const       coeff  = coefficients_ + offset;

      PetscCall(dot(n, block, v, coeff, mu, group));
      if (size_ > 1) {
        const size_t width = static_cast<size_t>(group) * mu;
        K *const     buf   = staged ? h + offset : coeff;

        if (staged) PetscCall(copyToHost(buf, coeff, width));
        else PetscCallCUPM(cupmStreamSynchronize(stream_));
        PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, buf, width, MPIU_SCALAR, MPIU_SUM, comm));
        if (staged) PetscCall(PetscCUPMMemcpyAsync(coeff, buf, width, cupmMemcpyHostToDevice, stream_));
      }
      if (n) PetscCall(PetscCUPMLaunchKernel1D(stride, 0, stream_, KSPHPDDMGMRESBasisKernel<>, n, mu, group, stride, KSPHPDDMGMRESDimensions{}, scalar(block), scalar(coeff), true, scalar(v)));
    }
    // Pack norm partials after the projections. The Arnoldi column itself has room for only one norm per RHS.
    if (squared) PetscCall(dot(n, v, v, coefficients_ + count, mu, 1, true));
    if (!staged) PetscCall(copyToHost(column, coefficients_, count + tail));
    else if (squared) PetscCall(copyToHost(column + count, coefficients_ + count, tail));
    else PetscCallCUPM(cupmStreamSynchronize(stream_));
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * n * k * mu));
    if (!staged && groups > 1) std::copy_n(column, count, h);
    if (squared) sumDots(column + count, mu, groups, squared);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  ~KSPHPDDMCUPM()
  {
    if (context_ == nullptr) return;
    PetscCallAbort(PETSC_COMM_SELF, PetscDeviceFree(context_, vectors_));
    PetscCallAbort(PETSC_COMM_SELF, PetscDeviceFree(context_, split_));
    PetscCallAbort(PETSC_COMM_SELF, PetscDeviceFree(context_, coefficients_));
    PetscCallAbort(PETSC_COMM_SELF, PetscDeviceFree(context_, dotPartial_));
  }

  PetscErrorCode setup(PetscInt restart, PetscInt mu, const HPDDM::PETScDeviceOperator &op)
  {
    PetscFunctionBegin;
    static_assert(sizeof(K) == sizeof(PetscScalar), "Matching scalar precision required");
    PetscCall(GetHandles_(&context_, &handle_, &stream_));
    PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)op.ksp_), &size_));
    hostScalars_.resize((static_cast<size_t>(restart) + dotGroups(op.getDof(), mu)) * mu);
    PetscCall(reserve(coefficients_, coefficientCapacity_, hostScalars_.size()));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode allocate(K *&p, size_t count)
  {
    PetscFunctionBegin;
    PetscCall(PetscDeviceMalloc(context_, PETSC_MEMTYPE_CUPM(), PetscMax(count, size_t(1)), alignof(PetscScalar), &vectors_));
    p = vectors_;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode release(K *&p)
  {
    PetscFunctionBegin;
    PetscCall(PetscDeviceFree(context_, vectors_));
    p = nullptr;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode scale(int n, K alpha, K *x)
  {
    CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_HOST);

    PetscFunctionBegin;
    if (n) {
      PetscCall(PetscLogGpuTimeBegin());
      PetscCallCUPMBLAS(cupmBlasXscal(handle_, n, cast(&alpha), cast(x), 1));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuFlops(n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  template <class Flag>
  PetscErrorCode scaleColumns(int n, int mu, const Flag *dimensions, Flag active, K *v, K *p, const K *norms)
  {
    int scaled = 0;

    PetscFunctionBegin;
    if (!n) PetscFunctionReturn(PETSC_SUCCESS);
    for (int first = 0; first < mu; first += KSPHPDDMColumns) {
      const int      columns = PetscMin(mu - first, KSPHPDDMColumns);
      const size_t   count   = static_cast<size_t>(n) * columns;
      const size_t   offset  = static_cast<size_t>(first) * n;
      unsigned int   mask    = 0;
      KSPHPDDMScales scale{};

      for (int j = 0; j < columns; ++j) {
        if (dimensions[first + j] != active || (norms && norms[first + j] == K())) mask |= 1u << j;
        else if (norms) {
          scale[j] = 1 / HPDDM::real(norms[first + j]);
          ++scaled;
        }
      }
      if (mask || norms) PetscCall(PetscCUPMLaunchKernel1D(count, 0, stream_, KSPHPDDMScaleKernel, n, count, mask, scale, norms != nullptr, scalar(v + offset), p ? scalar(p + offset) : nullptr));
    }
    if (scaled) PetscCall(PetscLogGpuFlops(static_cast<double>(n) * scaled));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode zeroLocked(int n, int mu, K *r, K *p, const PetscBool *locked) { return scaleColumns(n, mu, locked, PETSC_FALSE, r, p, nullptr); }

  PetscErrorCode updateCGSolution(int n, int mu, const PetscReal *alpha, const K *p, const K *ap, K *x, K *r)
  {
    PetscFunctionBegin;
    if (!n) PetscFunctionReturn(PETSC_SUCCESS);
    PetscCall(PetscLogGpuTimeBegin());
    for (int first = 0; first < mu; first += KSPHPDDMColumns) {
      KSPHPDDMScales a{};
      const int      columns = PetscMin(mu - first, KSPHPDDMColumns);
      const size_t   count   = static_cast<size_t>(n) * columns;
      const size_t   offset  = static_cast<size_t>(first) * n;

      std::copy_n(alpha + first, columns, a.data());
      PetscCall(PetscCUPMLaunchKernel1D(count, 0, stream_, KSPHPDDMCGUpdateSolutionKernel, n, count, a, scalar(p + offset), scalar(ap + offset), scalar(x + offset), scalar(r + offset)));
    }
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(4.0 * n * (mu - std::count(alpha, alpha + mu, PetscReal(0)))));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode updateCGDirection(int n, int mu, const K *z, const K *basis, int k, const PetscReal *beta, K *p)
  {
    const size_t stride = static_cast<size_t>(n) * mu;

    PetscFunctionBegin;
    if (!n) PetscFunctionReturn(PETSC_SUCCESS);
    PetscCall(PetscLogGpuTimeBegin());
    for (int first = 0; first < mu; first += KSPHPDDMColumns) {
      const int    columns = PetscMin(mu - first, KSPHPDDMColumns);
      const int    rows    = PetscMin(KSPHPDDMColumns, static_cast<int>(KSPHPDDMCoefficients<PetscReal>::size()) / columns);
      const size_t count   = static_cast<size_t>(n) * columns;
      const size_t offset  = static_cast<size_t>(first) * n;

      for (int h = 0; h < k; h += rows) {
        KSPHPDDMCoefficients<PetscReal> b{};
        const int                       history = PetscMin(k - h, rows);

        for (int j = 0; j < history; ++j) std::copy_n(beta + static_cast<size_t>(h + j) * mu + first, columns, b.data() + j * columns);
        PetscCall(PetscCUPMLaunchKernel1D(count, 0, stream_, KSPHPDDMCGUpdateDirectionKernel, n, columns, stride, history, b, scalar((h ? p : z) + offset), scalar(basis + h * stride + offset), scalar(p + offset)));
      }
    }
    PetscCall(PetscLogGpuTimeEnd());
    PetscCall(PetscLogGpuFlops(2.0 * n * k * mu));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode copy(int n, const K *x, K *y) { return PetscCUPMMemcpyAsync(y, x, n, cupmMemcpyDeviceToDevice, stream_); }

  PetscErrorCode copyColumns(int n, int cols, const K *src, int lds, K *dst, int ldd) { return PetscCUPMMemcpy2DAsync(dst, ldd, src, lds, n, cols, cupmMemcpyDeviceToDevice, stream_); }

  PetscErrorCode splitStorage(size_t count, K *&b, K *&x)
  {
    PetscFunctionBegin;
    PetscCall(PetscDeviceCalloc(context_, PETSC_MEMTYPE_CUPM(), PetscMax(2 * count, size_t(1)), alignof(PetscScalar), &split_));
    b = split_;
    x = split_ + count;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode nonzeros(int n, const K *column, unsigned int limit, unsigned int &count)
  {
    const thrust::device_ptr<const PetscScalar> first = thrust::device_pointer_cast(scalar(column));

    PetscFunctionBegin;
    count = 0;
    if (n) {
      PetscCallThrust(count = THRUST_CALL(thrust::count_if, stream_, first, first + n, KSPHPDDMNonzero{}));
      count = PetscMin(count, limit);
      PetscCall(PetscLogGpuToCpu(sizeof(count)));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode firstNonzero(int n, const K *column, int &row)
  {
    const thrust::device_ptr<const PetscScalar> first = thrust::device_pointer_cast(scalar(column));

    PetscFunctionBegin;
    PetscCallThrust(row = THRUST_CALL(thrust::find_if, stream_, first, first + n, KSPHPDDMNonzero{}) - first);
    PetscCall(PetscLogGpuToCpu(sizeof(row)));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode sumColumns(int n, int columns, const K *x, K *sum)
  {
    PetscFunctionBegin;
    hostScalars_.resize(PetscMax(hostScalars_.size(), static_cast<size_t>(columns)));
    std::fill_n(hostScalars_.data(), columns, K(1));
    PetscCall(blockProduct(n, columns, 1, K(1), x, hostScalars_.data(), columns, K(0), sum));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode zero(int n, K *x) { return PetscCUPMMemsetAsync(x, 0, n, stream_, true); }

  PetscErrorCode axpby(int n, K alpha, const K *x, K beta, K *y)
  {
    PetscFunctionBegin;
    if (n && alpha == K(1) && beta == K(-1)) {
      PetscCallThrust(THRUST_CALL(thrust::transform, stream_, scalar(x), scalar(x) + n, scalar(y), scalar(y), Petsc::device::cupm::functors::minus<PetscScalar>{}));
      PetscCall(PetscLogGpuFlops(n));
    } else if (n) {
      CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_HOST);

      PetscCall(PetscLogGpuTimeBegin());
      if (beta == K()) PetscCall(zero(n, y));
      else if (beta != K(1)) PetscCallCUPMBLAS(cupmBlasXscal(handle_, n, cast(&beta), cast(y), 1));
      PetscCallCUPMBLAS(cupmBlasXaxpy(handle_, n, cast(&alpha), cast(x), 1, cast(y), 1));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuFlops((beta == K(1) ? 2.0 : 3.0) * n));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode realDots(int n, const K *x, const K *basis, HPDDM::underlying_type<K> *norm, int mu, int k, const HPDDM::underlying_type<K> *)
  {
    const size_t count    = static_cast<size_t>(mu) * k;
    const int    groups   = dotGroups(n, count);
    const size_t partials = count * groups;

    PetscFunctionBegin;
    PetscCall(reserve(coefficients_, coefficientCapacity_, partials));
    if (hostScalars_.size() < partials) hostScalars_.resize(partials);
    PetscCall(PetscLogGpuTimeBegin());
    PetscCall(dot(n, basis, x, coefficients_, mu, k, true));
    PetscCall(copyToHost(hostScalars_.data(), coefficients_, partials));
    PetscCall(PetscLogGpuTimeEnd());
    sumDots(hostScalars_.data(), count, groups, norm);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode realDot(int n, const K *x, const K *y, HPDDM::underlying_type<K> *norm, int mu, const HPDDM::underlying_type<K> *d) { return realDots(n, y, x, norm, mu, 1, d); }

  PetscErrorCode normSquared(int n, const K *x, HPDDM::underlying_type<K> *norm, int mu, const HPDDM::underlying_type<K> *d) { return realDot(n, x, x, norm, mu, d); }

  PetscErrorCode clearLocked(int n, int mu, short active, const short *dimensions, K *v) { return scaleColumns(n, mu, dimensions, active, v, nullptr, nullptr); }

  PetscErrorCode normalize(int n, int mu, const K *norms, short active, const short *dimensions, K *v) { return scaleColumns(n, mu, dimensions, active, v, nullptr, norms); }

  PetscErrorCode basisProduct(int n, int mu, const K *v, const K *s, const short *converged, bool add, K *out)
  {
    int k = 0;

    PetscFunctionBegin;
    if (n) {
      KSPHPDDMCoefficients<PetscScalar> panel{};
      size_t                            size;
      bool                              byValue;

      for (int nu = 0; nu < mu; ++nu) k = PetscMax(k, std::abs(converged[nu]));
      size    = static_cast<size_t>(k) * mu;
      byValue = mu <= KSPHPDDMColumns && size <= panel.size();
      PetscCall(PetscLogGpuTimeBegin());
      if (byValue) PetscCall(PetscArraycpy(panel.data(), scalar(s), size));
      else {
        PetscCall(PetscCUPMMemcpyAsync(coefficients_, s, size, cupmMemcpyHostToDevice, stream_));
        PetscCallCUPM(cupmStreamSynchronize(stream_)); // Complete the coefficient upload before HPDDM reuses s.
      }
      for (int first = 0; first < mu; first += KSPHPDDMColumns) {
        KSPHPDDMGMRESDimensions dimensions{};
        const int               columns = PetscMin(mu - first, KSPHPDDMColumns);
        const size_t            count   = static_cast<size_t>(n) * columns;
        const size_t            offset  = static_cast<size_t>(first) * n;

        std::copy_n(converged + first, columns, dimensions.data());
        if (byValue) PetscCall(PetscCUPMLaunchKernel1D(count, 0, stream_, KSPHPDDMGMRESBasisKernel<decltype(panel)>, n, mu, 0, count, dimensions, scalar(v), panel, add, scalar(out)));
        else PetscCall(PetscCUPMLaunchKernel1D(count, 0, stream_, KSPHPDDMGMRESBasisKernel<>, n, mu, 0, count, dimensions, scalar(v + offset), scalar(coefficients_ + first), add, scalar(out + offset)));
      }
      PetscCall(PetscLogGpuTimeEnd());
      for (int nu = 0; nu < mu; ++nu) PetscCall(PetscLogGpuFlops(2.0 * n * std::abs(converged[nu])));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode gram(int n, int nx, int ny, const K *x, const K *y, K *h, const HPDDM::underlying_type<K> *, K *, int ldx = 0, int ldy = 0)
  {
    CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_HOST);
    const K                  one(1), zero(0);
    const size_t             count = static_cast<size_t>(nx) * ny;

    PetscFunctionBegin;
    if (n) {
      PetscCall(reserve(coefficients_, coefficientCapacity_, count));
      PetscCall(PetscLogGpuTimeBegin());
      PetscCallCUPMBLAS(cupmBlasXgemm(handle_, CUPMBLAS_OP_C, CUPMBLAS_OP_N, nx, ny, n, cast(&one), cast(x), ldx ? ldx : n, cast(y), ldy ? ldy : n, cast(&zero), cast(coefficients_), nx));
      PetscCall(copyToHost(h, coefficients_, count));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuFlops((2.0 * n - 1) * count));
    } else std::fill_n(h, count, K());
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode uploadBlock(int rows, int columns, const K *h, int ldh)
  {
    const size_t count = static_cast<size_t>(rows) * columns;

    PetscFunctionBegin;
    PetscCall(reserve(coefficients_, coefficientCapacity_, count));
    PetscCall(PetscCUPMMemcpy2DAsync(coefficients_, rows, h, ldh, rows, columns, cupmMemcpyHostToDevice, stream_));
    PetscCallCUPM(cupmStreamSynchronize(stream_));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode blockProduct(int n, int nx, int ny, K alpha, const K *x, const K *h, int ldh, K beta, K *y, int ldx = 0, int ldy = 0, int inc = 1)
  {
    CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_HOST);

    PetscFunctionBegin;
    if (n && nx && ny) {
      PetscCall(PetscLogGpuTimeBegin());
      if (ny == 1) {
        if (inc == 1) PetscCall(uploadBlock(nx, 1, h, nx));
        else PetscCall(uploadBlock(1, nx, h, inc));
        PetscCallCUPMBLAS(cupmBlasXgemv(handle_, CUPMBLAS_OP_N, n, nx, cast(&alpha), cast(x), ldx ? ldx : n, cast(coefficients_), 1, cast(&beta), cast(y), 1));
      } else {
        PetscCall(uploadBlock(nx, ny, h, ldh));
        PetscCallCUPMBLAS(cupmBlasXgemm(handle_, CUPMBLAS_OP_N, CUPMBLAS_OP_N, n, ny, nx, cast(&alpha), cast(x), ldx ? ldx : n, cast(coefficients_), nx, cast(&beta), cast(y), ldy ? ldy : n));
      }
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuFlops(2.0 * n * nx * ny));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode blockAdd(int n, int nx, int ny, K alpha, const K *x, const K *h, K *y) { return blockProduct(n, nx, ny, alpha, x, h, nx, K(1), y); }

  PetscErrorCode rightSolve(int n, int k, const K *r, int ldr, K *x, int ldx = 0)
  {
    CUPMBlasPointerModeGuard guard(handle_, CUPMBLAS_POINTER_MODE_HOST);
    const K                  one(1);

    PetscFunctionBegin;
    if (n && k) {
      PetscCall(PetscLogGpuTimeBegin());
      PetscCall(uploadBlock(k, k, r, ldr));
      PetscCallCUPMBLAS(cupmBlasXtrsm(handle_, CUPMBLAS_SIDE_RIGHT, CUPMBLAS_FILL_MODE_UPPER, CUPMBLAS_OP_N, CUPMBLAS_DIAG_NON_UNIT, n, k, cast(&one), cast(coefficients_), k, cast(x), ldx ? ldx : n));
      PetscCall(PetscLogGpuTimeEnd());
      PetscCall(PetscLogGpuFlops(1.0 * n * k * k));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode permute(bool forward, int n, int mu, K *x, const int *piv, K *work)
  {
    PetscFunctionBegin;
    if (n) {
      int first = 0;
      while (first < mu && piv[first] == first + 1) ++first;
      if (first < mu) {
        PetscCall(copy(n * (mu - first), x + first * n, work + first * n));
        for (int j = first; j < mu; ++j) {
          const int k = piv[j] - 1;

          if (j != k) PetscCall(copy(n, work + (forward ? k : j) * n, x + (forward ? j : k) * n));
        }
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode isZero(int n, const K *x, MPI_Comm comm, bool &zero)
  {
    int nonzero = 0;

    PetscFunctionBegin;
    if (n) {
      const thrust::device_ptr<const PetscScalar> first = thrust::device_pointer_cast(scalar(x));

      PetscCallThrust(nonzero = THRUST_CALL(thrust::count, stream_, first, first + n, PetscScalar{}) != n);
      PetscCall(PetscLogGpuToCpu(sizeof(std::ptrdiff_t)));
    }
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &nonzero, 1, MPI_INT, MPI_MAX, comm));
    zero = nonzero == 0;
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  PetscErrorCode cholesky(int n, int mu, const K *q, K *r, const HPDDM::underlying_type<K> *d, K *work, MPI_Comm comm, int &rank, int *piv, HPDDM::underlying_type<K> tol)
  {
    const size_t count = static_cast<size_t>(mu) * mu;

    PetscFunctionBegin;
    PetscCall(gram(n, mu, mu, q, q, r, d, work));
    PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, r, count, MPIU_SCALAR, MPIU_SUM, comm));
    if (piv && hostScalars_.size() < 2 * static_cast<size_t>(mu)) hostScalars_.resize(2 * static_cast<size_t>(mu));
    rank = HPDDM::IterativeMethod::factorGram(mu, r, mu, hostScalars_.data(), piv, tol);
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  static PetscErrorCode Solve(KSP_HPDDM *data, const PetscScalar *b, PetscScalar *x, PetscInt n, MPI_Comm comm)
  {
    const PetscCount   N = static_cast<PetscCount>(data->op->getDof()) * n;
    PetscDeviceContext dctx;
    cupmStream_t       stream;
    using Mixed          = std::conditional_t<PetscDefined(USE_REAL_DOUBLE), HPDDM::downscaled_type<PetscScalar>, HPDDM::upscaled_type<PetscScalar>>;
    const char method    = data->cntl[0];
    const bool blockCG   = method == HPDDM_KRYLOV_METHOD_BCG || method == HPDDM_KRYLOV_METHOD_BFBCG;
    const bool recycling = method == HPDDM_KRYLOV_METHOD_GCRODR || method == HPDDM_KRYLOV_METHOD_BGCRODR;

    PetscFunctionBegin;
    if (data->precision == PETSC_SCALAR_PRECISION && (!blockCG || data->scntl[0] <= 1)) {
      auto        &op  = HPDDM::PETScDeviceOperator::get(*data->op, PETSC_MEMTYPE_CUPM());
      const K     *rhs = reinterpret_cast<const K *>(b);
      K           *sol = reinterpret_cast<K *>(x);
      KSPHPDDMCUPM operations;

      PetscCall(PetscInfo(op.ksp_, "Using device Krylov vectors (%s)\n", PetscMemTypeToString(PETSC_MEMTYPE_CUPM())));
      if (recycling) PetscCall(data->op->setRecycleMemType(PETSC_MEMTYPE_CUPM()));
      if (method != HPDDM_KRYLOV_METHOD_NONE) PetscCall(operations.setup(method == HPDDM_KRYLOV_METHOD_GMRES || method == HPDDM_KRYLOV_METHOD_GCRODR ? data->scntl[0] : 0, n, op));
      PetscCall(HPDDM::IterativeMethod::solve(op, rhs, sol, n, comm, operations));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    if (recycling) PetscCall(data->op->setRecycleMemType(PETSC_MEMTYPE_HOST));
    PetscCall(PetscInfo(data->op->ksp_, "Using host Krylov vectors with %s PETSc operators for this method or precision\n", PetscMemTypeToString(PETSC_MEMTYPE_CUPM())));
    PetscCall(GetHandles_(&dctx, &stream));
    if (data->precision != PETSC_SCALAR_PRECISION) {
      const PetscCount                            inputs = data->op->ksp_->guess_zero ? N : 2 * N;
      const thrust::device_ptr<const PetscScalar> db     = thrust::device_pointer_cast(b);
      const thrust::device_ptr<PetscScalar>       dx     = thrust::device_pointer_cast(x);
      Mixed                                      *ptr, *host_ptr;
      HostScalar<Mixed>                          *hb;
      thrust::device_ptr<Mixed>                   dptr[2];

      PetscCall(PetscMalloc1(PetscMax(2 * N, PetscCount(1)), &host_ptr));
      PetscCall(PetscDeviceMalloc(dctx, PETSC_MEMTYPE_CUPM(), PetscMax(2 * N, PetscCount(1)), alignof(Mixed), &ptr));
      dptr[0] = thrust::device_pointer_cast(ptr);
      dptr[1] = thrust::device_pointer_cast(ptr + N);
      PetscCallThrust(THRUST_CALL(thrust::copy_n, stream, db, N, dptr[0]));
      if (data->op->ksp_->guess_zero) std::fill_n(host_ptr + N, N, Mixed{});
      else PetscCallThrust(THRUST_CALL(thrust::copy_n, stream, dx, N, dptr[1]));
      PetscCall(PetscCUPMMemcpyAsync(host_ptr, ptr, inputs, cupmMemcpyDeviceToHost, stream, true));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      hb = reinterpret_cast<HostScalar<Mixed> *>(host_ptr);
      PetscCall(HPDDM::IterativeMethod::solve(*data->op, hb, hb + N, n, comm));
      PetscCall(PetscCUPMMemcpyAsync(ptr + N, host_ptr + N, N, cupmMemcpyHostToDevice, stream));
      PetscCallThrust(THRUST_CALL(thrust::copy_n, stream, dptr[1], N, dx));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscDeviceFree(dctx, ptr));
      PetscCall(PetscFree(host_ptr));
    } else {
      PetscScalar *host_ptr;
      K           *hb;

      PetscCall(PetscMalloc1(PetscMax(2 * N, PetscCount(1)), &host_ptr));
      PetscCall(PetscCUPMMemcpyAsync(host_ptr, b, N, cupmMemcpyDeviceToHost, stream, true));
      if (data->op->ksp_->guess_zero) std::fill_n(host_ptr + N, N, PetscScalar{});
      else PetscCall(PetscCUPMMemcpyAsync(host_ptr + N, x, N, cupmMemcpyDeviceToHost, stream, true));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      hb = reinterpret_cast<K *>(host_ptr);
      PetscCall(HPDDM::IterativeMethod::solve(*data->op, hb, hb + N, n, comm));
      PetscCall(PetscCUPMMemcpyAsync(x, host_ptr + N, N, cupmMemcpyHostToDevice, stream));
      PetscCall(PetscDeviceContextSynchronize(dctx));
      PetscCall(PetscFree(host_ptr));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
};
