/*
   This file is part of HPDDM.

   Author(s): Pierre Jolivet <pierre@joliv.et>
        Date: 2018-02-05

   Copyright (C) 2018-     Centre National de la Recherche Scientifique

   HPDDM is free software: you can redistribute it and/or modify
   it under the terms of the GNU Lesser General Public License as published
   by the Free Software Foundation, either version 3 of the License, or
   (at your option) any later version.

   HPDDM is distributed in the hope that it will be useful,
   but WITHOUT ANY WARRANTY; without even the implied warranty of
   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
   GNU Lesser General Public License for more details.

   You should have received a copy of the GNU Lesser General Public License
   along with HPDDM.  If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include <petscksp.h>
#if defined(PETSC_PCHPDDM_MAXLEVELS) && PetscDefined(HAVE_CUPM) && PETSC_VERSION_GE(3, 27, 0)
  #include <petsc/private/vecimpl.h>
#endif

#include "HPDDM_iterative.hpp"

namespace HPDDM
{
class PETScOperator : public EmptyOperator<PetscScalar, PetscInt> {
public:
  using super = EmptyOperator<PetscScalar, PetscInt>;
  const KSP ksp_;

private:
  mutable Vec b_{}, x_{};
  mutable Mat X_[2]{}, C_{}, Y_{};

#if defined(PETSC_PCHPDDM_MAXLEVELS) && PetscDefined(HAVE_CUPM) && PETSC_VERSION_GE(3, 27, 0)
  std::unique_ptr<class PETScDeviceOperator> device_;
  friend class PETScDeviceOperator;
  struct RecycleSpace {
    Mat                                       basis{};
    PetscScalar                              *array{};
    PetscMemType                              type = PETSC_MEMTYPE_HOST;
    std::pair<unsigned short, unsigned short> dimensions{};

    PetscErrorCode clear()
    {
      PetscFunctionBeginUser;
      if (array) PetscCall(MatDenseRestoreArrayAndMemType(basis, &array));
      PetscCall(MatDestroy(&basis));
      dimensions = {};
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    ~RecycleSpace() { PetscCallAbort(PETSC_COMM_SELF, clear()); }
  } local_;
  RecycleSpace *recycle_ = &local_;

  // A device view owns its aliases and borrows the configured KSP and recycle space.
  explicit PETScOperator(const PETScOperator *owner) : super(owner->getDof()), ksp_(owner->ksp_), recycle_(owner->recycle_) { }
#endif

public:
  PETScOperator(const PETScOperator &) = delete;

#if defined(PETSC_PCHPDDM_MAXLEVELS) && PetscDefined(HAVE_CUPM) && PETSC_VERSION_GE(3, 27, 0)
  PetscErrorCode setRecycleMemType(PetscMemType type)
  {
    RecycleSpace &r = *recycle_;
    PetscFunctionBeginUser;
    if (r.basis && r.type != type) {
      PetscCall(MatDenseRestoreArrayAndMemType(r.basis, &r.array));
      if (PetscMemTypeDevice(r.type)) PetscCall(MatConvert(r.basis, MATSEQDENSE, MAT_INPLACE_MATRIX, &r.basis));
      if (PetscMemTypeDevice(type)) PetscCall(MatConvert(r.basis, PetscMemTypeCUDA(type) ? MATSEQDENSECUDA : MATSEQDENSEHIP, MAT_INPLACE_MATRIX, &r.basis));
      PetscCall(MatDenseGetArrayAndMemType(r.basis, &r.array, nullptr));
    }
    r.type = type;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscScalar *allocate(int n, unsigned short mu, unsigned short k)
  {
    RecycleSpace &r = *recycle_;
    PetscInt      cols;
    PetscCallNull(r.clear());
    PetscCallNull(PetscIntCast(n ? 2 * static_cast<PetscInt64>(mu) * k : 1, &cols));
    PetscCallNull(MatCreateDenseWithMemType(PETSC_COMM_SELF, r.type, PETSC_DECIDE, PETSC_DECIDE, std::max(n, 1), cols, PETSC_DECIDE, nullptr, &r.basis));
    PetscCallNull(MatDenseGetArrayAndMemType(r.basis, &r.array, nullptr));
    r.dimensions = {mu, k};
    return r.array;
  }
  bool         recycling() const { return recycle_->array != nullptr; }
  PetscScalar *storage(PetscMemType *type = nullptr) const
  {
    if (type) *type = recycle_->type;
    return recycle_->array;
  }
  std::pair<unsigned short, unsigned short> k() const { return recycle_->dimensions; }
  void                                      destroy() { PetscCallVoid(recycle_->clear()); }
#endif
  PETScOperator(const KSP &ksp, PetscInt n) : super(n), ksp_(ksp)
  {
    PC pc;
    PetscCallVoid(KSPGetPC(ksp, &pc));
    PetscCallVoid(PCSetFromOptions(pc));
    PetscCallVoid(PCSetUp(pc));
  }
  PETScOperator(const KSP &ksp, PetscInt n, PetscInt) : PETScOperator(ksp, n) { }
  ~PETScOperator()
  {
    PetscCallVoid(MatDestroy(&Y_));
    PetscCallVoid(MatDestroy(&C_));
    PetscCallVoid(MatDestroy(X_));
    PetscCallVoid(MatDestroy(X_ + 1));
    PetscCallVoid(VecDestroy(&x_));
    PetscCallVoid(VecDestroy(&b_));
  }
  template <class K>
  PetscErrorCode GMV(const K *const in, K *const out, const int &mu = 1) const
  {
    Mat       A, *x = const_cast<Mat *>(X_);
    PetscBool flg;
    VecType   vtype = VECSTANDARD;
    PetscBool host  = PETSC_TRUE;

    PetscFunctionBeginUser;
    PetscCall(KSPGetOperators(ksp_, &A, nullptr));
    PetscCall(PetscObjectTypeCompareAny((PetscObject)A, &flg, MATSEQKAIJ, MATMPIKAIJ, ""));
    if (flg) {
      PetscCall(MatKAIJGetScaledIdentity(A, &flg));
      if (flg) {
        Mat                a;
        const PetscScalar *S, *T;
        PetscInt           bs, n, N;
        PetscCall(MatGetBlockSize(A, &bs));
        PetscCall(MatGetLocalSize(A, &n, nullptr));
        PetscCall(MatGetSize(A, &N, nullptr));
        const unsigned short eta = mu / bs;
        PetscCheck(eta * bs == mu, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Unhandled case %d != %d", static_cast<int>(eta * bs), static_cast<int>(mu));
        PetscCall(MatKAIJGetSRead(A, nullptr, nullptr, &S));
        PetscCall(MatKAIJGetTRead(A, nullptr, nullptr, &T));
        const PetscBLASInt m    = eta * n;
        PetscScalar       *work = new PetscScalar[m]();
        if (!T) std::copy_n(in, m, work);
        else if (m) Blas<PetscScalar>::axpy(&m, T, in, &i_1, work, &i_1);
        PetscInt P = 0, Q = 0;
        bool     reset = false;
        if (X_[1]) PetscCall(MatGetSize(X_[1], &P, &Q));
        if (P != N / bs || Q != mu) {
          PetscCall(MatDestroy(x));
          PetscCall(MatDestroy(x + 1));
          PetscCall(MatCreateDense(PetscObjectComm((PetscObject)ksp_), n / bs, PETSC_DECIDE, N / bs, mu, work, x + 1));
          PetscCall(MatCreateDense(PetscObjectComm((PetscObject)ksp_), n / bs, PETSC_DECIDE, N / bs, mu,
                                   std::is_same<PetscScalar, K>::value ? reinterpret_cast<PetscScalar *>(out) : nullptr, x));
#if PETSC_VERSION_LT(3, 27, 0)
          PetscCall(MatKAIJGetAIJ(A, &a));
#else
          PetscCall(MatKAIJGetA(A, &a));
#endif
          PetscCall(MatProductCreateWithMat(a, X_[1], nullptr, X_[0]));
          PetscCall(MatProductSetType(X_[0], MATPRODUCT_AB));
          PetscCall(MatProductSetFromOptions(X_[0]));
          PetscCall(MatProductSymbolic(X_[0]));
        } else {
          PetscCall(MatDensePlaceArray(X_[1], work));
          if (std::is_same<PetscScalar, K>::value) PetscCall(MatDensePlaceArray(X_[0], reinterpret_cast<PetscScalar *>(out)));
          reset = true;
        }
        PetscCall(MatProductNumeric(X_[0]));
        if (m && S) Blas<PetscScalar>::axpy(&m, S, in, &i_1, out, &i_1);
        delete[] work;
        PetscCall(MatKAIJRestoreTRead(A, &T));
        PetscCall(MatKAIJRestoreSRead(A, &S));
        if (reset) {
          if (std::is_same<PetscScalar, K>::value) PetscCall(MatDenseResetArray(X_[0]));
          PetscCall(MatDenseResetArray(X_[1]));
        }
        if (!std::is_same<PetscScalar, K>::value) {
          const PetscScalar *work;
          PetscCall(MatDenseGetArrayRead(X_[0], &work));
          HPDDM::copy_n(work, m, out);
          PetscCall(MatDenseRestoreArrayRead(X_[0], &work));
        }
        PetscFunctionReturn(PETSC_SUCCESS);
      }
    }
    if (PetscDefined(HAVE_CUPM)) {
      PetscCall(MatGetVecType(A, &vtype));
      PetscCall(PetscStrcmpAny(vtype, &host, VECSTANDARD, VECMPI, VECSEQ, ""));
    }
    if (mu == 1) {
      const PetscScalar *read;
      PetscScalar       *write;
      if (!b_) {
        PetscInt N;
        PetscCall(MatGetSize(A, &N, nullptr));
        if (host) {
          if (std::is_same<PetscScalar, K>::value) {
            PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, const_cast<Vec *>(&b_)));
            PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, const_cast<Vec *>(&x_)));
          } else {
            PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)ksp_), super::n_, N, const_cast<Vec *>(&b_)));
            PetscCall(VecDuplicate(b_, const_cast<Vec *>(&x_)));
          }
        } else PetscCall(MatCreateVecs(A, const_cast<Vec *>(&b_), const_cast<Vec *>(&x_)));
      }
      if (std::is_same<PetscScalar, K>::value && host) {
        PetscCall(VecPlaceArray(b_, reinterpret_cast<const PetscScalar *>(in)));
        PetscCall(VecPlaceArray(x_, reinterpret_cast<PetscScalar *>(out)));
      } else {
        PetscCall(VecGetArrayWrite(b_, &write));
        std::copy_n(in, super::n_, write);
        PetscCall(VecRestoreArrayWrite(b_, &write));
      }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      PetscCall(KSP_MatMult(ksp_, A, b_, x_));
#else
      PetscCall(MatMult(A, b_, x_));
#endif
      if (std::is_same<PetscScalar, K>::value && host) {
        PetscCall(VecResetArray(x_));
        PetscCall(VecResetArray(b_));
      } else {
        PetscCall(VecGetArrayRead(x_, &read));
        HPDDM::copy_n(read, super::n_, out);
        PetscCall(VecRestoreArrayRead(x_, &read));
      }
    } else {
      PC             pc;
      Mat           *ptr;
      PetscContainer container = nullptr;
      PetscInt       M         = 0;
      bool           reset     = false;
      PetscCall(KSPGetPC(ksp_, &pc));
      PetscCall(PetscObjectTypeCompare((PetscObject)pc, PCHPDDM, &flg));
      if (flg) {
        PetscCall(PetscObjectQuery((PetscObject)A, "_HPDDM_MatProduct", (PetscObject *)&container));
        if (container) {
          PetscCall(PetscContainerGetPointer(container, static_cast<void *>(&ptr)));
          if (ptr[1] != X_[1])
            for (unsigned short i = 0; i < 2; ++i) {
              PetscCall(MatDestroy(x + i));
              x[i] = ptr[i];
              PetscCall(PetscObjectReference((PetscObject)x[i]));
            }
        }
      }
      if (X_[0]) PetscCall(MatGetSize(X_[0], nullptr, &M));
      if (M != mu) {
        PetscInt N;
        PetscCall(MatGetSize(A, &N, nullptr));
        PetscCall(MatDestroy(x));
        PetscCall(MatDestroy(x + 1));
        PetscCall(
          MatCreateDenseFromVecType(PetscObjectComm((PetscObject)ksp_), vtype, super::n_, PETSC_DECIDE, N, mu, PETSC_DECIDE,
                                    !flg && std::is_same<PetscScalar, K>::value && host ? reinterpret_cast<PetscScalar *>(const_cast<K *>(in)) : nullptr,
                                    x + 1));
        PetscCall(MatCreateDenseFromVecType(PetscObjectComm((PetscObject)ksp_), vtype, super::n_, PETSC_DECIDE, N, mu, PETSC_DECIDE,
                                            std::is_same<PetscScalar, K>::value && host ? reinterpret_cast<PetscScalar *>(out) : nullptr, x));
        PetscCall(MatProductCreateWithMat(A, X_[1], nullptr, X_[0]));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        PetscCall(MatProductSetType(X_[0], !ksp_->transpose_solve ? MATPRODUCT_AB : MATPRODUCT_AtB));
#else
        PetscCall(MatProductSetType(X_[0], MATPRODUCT_AB));
#endif
        PetscCall(MatProductSetFromOptions(X_[0]));
        PetscCall(MatProductSymbolic(X_[0]));
        if (flg) {
          reset = true;
          if (!container) PetscCall(PetscObjectContainerCompose((PetscObject)A, "_HPDDM_MatProduct", static_cast<void *>(x), nullptr));
          else PetscCall(PetscContainerSetPointer(container, static_cast<void *>(x)));
        }
      } else {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        MatProductType type;
        bool           change = false;
        PetscCall(MatProductGetType(X_[0], &type));
        if (type == MATPRODUCT_AB && ksp_->transpose_solve) {
          change = true;
          PetscCall(MatProductSetType(X_[0], MATPRODUCT_AtB));
        } else if (type == MATPRODUCT_AtB && !ksp_->transpose_solve) {
          change = true;
          PetscCall(MatProductSetType(X_[0], MATPRODUCT_AB));
        }
        if (change) {
          PetscCall(MatProductSetFromOptions(X_[0]));
          PetscCall(MatProductSymbolic(X_[0]));
        }
#endif
        reset = true;
        if (container) PetscCall(MatProductReplaceMats(nullptr, X_[1], nullptr, X_[0]));
      }
      if (std::is_same<PetscScalar, K>::value && host) {
        if (reset) {
          PetscCall(MatDensePlaceArray(X_[1], reinterpret_cast<PetscScalar *>(const_cast<K *>(in))));
          PetscCall(MatDensePlaceArray(X_[0], reinterpret_cast<PetscScalar *>(out)));
        }
      } else {
        PetscScalar *work;
        PetscCall(MatDenseGetArrayWrite(X_[1], &work));
        std::copy_n(in, mu * super::n_, work);
        PetscCall(MatDenseRestoreArrayWrite(X_[1], &work));
      }
      PetscCall(MatProductNumeric(X_[0]));
      if (std::is_same<PetscScalar, K>::value && host) {
        if (reset) {
          PetscCall(MatDenseResetArray(X_[0]));
          PetscCall(MatDenseResetArray(X_[1]));
        }
      } else {
        const PetscScalar *work;
        PetscCall(MatDenseGetArrayRead(X_[0], &work));
        HPDDM::copy_n(work, mu * super::n_, out);
        PetscCall(MatDenseRestoreArrayRead(X_[0], &work));
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
#if !PetscDefined(HAVE_HPDDM) || defined(PETSC_PCHPDDM_MAXLEVELS) || defined(PETSCSUB)
  template <bool = false, class K>
  PetscErrorCode apply(const K *const in, K *const out, const unsigned short &mu = 1, K * = nullptr, const unsigned short & = 0) const
  {
    PC                 pc;
    Mat                A;
    const PetscScalar *read;
    PetscScalar       *write;
    PetscInt           N;
    PetscBool          flg;
    VecType            vtype = VECSTANDARD;
    PetscBool          host  = PETSC_TRUE;

    PetscFunctionBeginUser;
    PetscCall(KSPGetPC(ksp_, &pc));
    PetscCall(KSPGetOperators(ksp_, &A, nullptr));
    PetscCall(MatGetSize(A, &N, nullptr));
    PetscCall(PetscObjectTypeCompareAny((PetscObject)A, &flg, MATSEQKAIJ, MATMPIKAIJ, ""));
    if (flg) {
      PetscInt bs, n;
      PetscCall(MatGetLocalSize(A, &n, nullptr));
      PetscCall(MatGetBlockSize(A, &bs));
      PetscCall(MatKAIJGetScaledIdentity(A, &flg));
      const unsigned short eta = (flg == PETSC_TRUE ? mu / bs : mu);
      PetscCheck(flg != PETSC_TRUE || eta * bs == mu, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ, "Unhandled case %d != %d", static_cast<int>(eta * bs),
                 static_cast<int>(mu));
      if (!b_) {
        if (std::is_same<PetscScalar, K>::value) {
          PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, n, N, nullptr, const_cast<Vec *>(&b_)));
          PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, n, N, nullptr, const_cast<Vec *>(&x_)));
        } else {
          PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)ksp_), n, N, const_cast<Vec *>(&b_)));
          PetscCall(VecDuplicate(b_, const_cast<Vec *>(&x_)));
        }
      }
      if (!std::is_same<PetscScalar, K>::value) {
        PetscCall(VecGetArrayWrite(b_, &write));
        PetscCall(VecGetArrayRead(x_, &read));
      }
      for (unsigned short nu = 0; nu < eta; ++nu) {
        if (flg) Wrapper<K>::template imatcopy<'T'>(bs, super::n_, const_cast<K *>(in + nu * n), super::n_, bs);
        if (std::is_same<PetscScalar, K>::value) {
          PetscCall(VecPlaceArray(b_, reinterpret_cast<const PetscScalar *>(in + nu * n)));
          PetscCall(VecPlaceArray(x_, reinterpret_cast<PetscScalar *>(out + nu * n)));
        } else std::copy_n(in + nu * n, n, write);
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
        PetscCall(KSP_PCApply(ksp_, b_, x_));
  #else
        PetscCall(PCApply(pc, b_, x_));
  #endif
        if (std::is_same<PetscScalar, K>::value) {
          PetscCall(VecResetArray(x_));
          PetscCall(VecResetArray(b_));
        } else HPDDM::copy_n(read, n, out + nu * n);
        if (flg) {
          Wrapper<K>::template imatcopy<'T'>(super::n_, bs, const_cast<K *>(in + nu * n), bs, super::n_);
          Wrapper<K>::template imatcopy<'T'>(super::n_, bs, out + nu * n, bs, super::n_);
        }
      }
      if (!std::is_same<PetscScalar, K>::value) {
        PetscCall(VecRestoreArrayRead(x_, &read));
        PetscCall(VecRestoreArrayWrite(b_, &write));
      }
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    if (PetscDefined(HAVE_CUPM)) {
      PetscCall(MatGetVecType(A, &vtype));
      PetscCall(PetscStrcmpAny(vtype, &host, VECSTANDARD, VECMPI, VECSEQ, ""));
    }
    if (mu > 1) {
      PetscInt M     = 0;
      bool     reset = false;
      if (Y_) PetscCall(MatGetSize(Y_, nullptr, &M));
      if (M != mu) {
        PetscCall(MatDestroy(const_cast<Mat *>(&Y_)));
        PetscCall(MatDestroy(const_cast<Mat *>(&C_)));
        PetscCall(MatCreateDenseFromVecType(PetscObjectComm((PetscObject)ksp_), vtype, super::n_, PETSC_DECIDE, N, mu, PETSC_DECIDE,
                                            std::is_same<PetscScalar, K>::value && host ? reinterpret_cast<PetscScalar *>(const_cast<K *>(in)) : nullptr,
                                            const_cast<Mat *>(&C_)));
        PetscCall(MatCreateDenseFromVecType(PetscObjectComm((PetscObject)ksp_), vtype, super::n_, PETSC_DECIDE, N, mu, PETSC_DECIDE,
                                            std::is_same<PetscScalar, K>::value && host ? reinterpret_cast<PetscScalar *>(out) : nullptr,
                                            const_cast<Mat *>(&Y_)));
      } else if (std::is_same<PetscScalar, K>::value && host) {
        PetscCall(MatDensePlaceArray(C_, reinterpret_cast<PetscScalar *>(const_cast<K *>(in))));
        PetscCall(MatDensePlaceArray(Y_, reinterpret_cast<PetscScalar *>(out)));
        reset = true;
      }
      if (!std::is_same<PetscScalar, K>::value || !host) {
        PetscScalar *work;
        PetscCall(MatDenseGetArrayWrite(C_, &work));
        std::copy_n(in, mu * super::n_, work);
        PetscCall(MatDenseRestoreArrayWrite(C_, &work));
      }
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
      PetscCall(KSP_PCMatApply(ksp_, C_, Y_));
  #else
      PetscCall(PCMatApply(pc, C_, Y_));
  #endif
      if (reset) {
        PetscCall(MatDenseResetArray(Y_));
        PetscCall(MatDenseResetArray(C_));
      } else if (!std::is_same<PetscScalar, K>::value || !host) {
        const PetscScalar *work;
        PetscCall(MatDenseGetArrayRead(Y_, &work));
        HPDDM::copy_n(work, mu * super::n_, out);
        PetscCall(MatDenseRestoreArrayRead(Y_, &work));
      }
    } else {
      if (!b_) {
        if (host) {
          if (std::is_same<PetscScalar, K>::value) {
            PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, const_cast<Vec *>(&b_)));
            PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, const_cast<Vec *>(&x_)));
          } else {
            PetscCall(VecCreateMPI(PetscObjectComm((PetscObject)ksp_), super::n_, N, const_cast<Vec *>(&b_)));
            PetscCall(VecDuplicate(b_, const_cast<Vec *>(&x_)));
          }
        } else PetscCall(MatCreateVecs(A, const_cast<Vec *>(&b_), const_cast<Vec *>(&x_)));
      }
      if (std::is_same<PetscScalar, K>::value && host) {
        PetscCall(VecPlaceArray(b_, reinterpret_cast<const PetscScalar *>(in)));
        PetscCall(VecPlaceArray(x_, reinterpret_cast<PetscScalar *>(out)));
      } else {
        PetscCall(VecGetArrayWrite(b_, &write));
        std::copy_n(in, super::n_, write);
        PetscCall(VecRestoreArrayWrite(b_, &write));
      }
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
      PetscCall(KSP_PCApply(ksp_, b_, x_));
  #else
      PetscCall(PCApply(pc, b_, x_));
  #endif
      if (std::is_same<PetscScalar, K>::value && host) {
        PetscCall(VecResetArray(x_));
        PetscCall(VecResetArray(b_));
      } else {
        PetscCall(VecGetArrayRead(x_, &read));
        HPDDM::copy_n(read, super::n_, out);
        PetscCall(VecRestoreArrayRead(x_, &read));
      }
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
#endif
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  std::string prefix() const
  {
    const char *prefix = nullptr;
    if (ksp_) PetscCallAbort(PETSC_COMM_SELF, KSPGetOptionsPrefix(ksp_, &prefix));
    return prefix ? prefix : "";
  }
};

#if defined(PETSC_PCHPDDM_MAXLEVELS) && PetscDefined(HAVE_CUPM) && PETSC_VERSION_GE(3, 27, 0)
class PETScDeviceOperator : public PETScOperator {
private:
  const PetscMemType       mtype_;
  mutable PetscObjectState nonzero_ = -1;

  PetscErrorCode multiplyBlock(Mat A, Mat B, Mat Y) const
  {
    Mat              productA = nullptr;
    MatProductType   type, requested = ksp_->transpose_solve ? MATPRODUCT_AtB : MATPRODUCT_AB;
    PetscObjectState nonzero;

    PetscFunctionBeginUser;
    PetscCall(MatProductGetType(Y, &type));
    if (type != MATPRODUCT_UNSPECIFIED) PetscCall(MatProductGetMats(Y, &productA, nullptr, nullptr));
    PetscCall(MatGetNonzeroState(A, &nonzero));
    if (productA != A || type != requested || nonzero_ != nonzero) {
      PetscCall(MatProductClear(Y));
      PetscCall(MatProductCreateWithMat(A, B, nullptr, Y));
      PetscCall(MatProductSetType(Y, requested));
      PetscCall(MatProductSetFromOptions(Y));
      PetscCall(MatProductSymbolic(Y));
      nonzero_ = nonzero;
    }
    PetscCall(MatProductNumeric(Y));
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  template <bool place>
  PetscErrorCode vecArray(Vec v, const PetscScalar *p = nullptr) const
  {
    PetscFunctionBeginUser;
  #if PetscDefined(HAVE_CUDA)
    if (PetscMemTypeCUDA(mtype_)) PetscFunctionReturn(place ? VecCUDAPlaceArray(v, p) : VecCUDAResetArray(v));
  #endif
  #if PetscDefined(HAVE_HIP)
    if (PetscMemTypeHIP(mtype_)) PetscFunctionReturn(place ? VecHIPPlaceArray(v, p) : VecHIPResetArray(v));
  #endif
    SETERRQ(PetscObjectComm((PetscObject)v), PETSC_ERR_SUP, "Unsupported device memory type %s", PetscMemTypeToString(mtype_));
  }

  template <class K>
  PetscErrorCode applyDevice(const K *input, K *output, const int mu, const bool multiply) const
  {
    static_assert(std::is_same<K, PetscScalar>::value || (PetscDefined(USE_COMPLEX) && std::is_same<K, std::complex<PetscReal>>::value),
                  "Device operations require PETSc scalar precision");
    static_assert(sizeof(K) == sizeof(PetscScalar), "Incompatible device scalar representation");
    const PetscScalar *const in  = reinterpret_cast<const PetscScalar *>(input);
    PetscScalar *const       out = reinterpret_cast<PetscScalar *>(output);
    Mat                      A;
    PetscBool                batch = PETSC_TRUE;

    PetscFunctionBeginUser;
    PetscCall(KSPGetOperators(ksp_, &A, nullptr));
    if (multiply && mu > 1) {
      // Other products either stage dense arrays on the host or only loop over columns.
      PetscCall(PetscObjectTypeCompareAny((PetscObject)A, &batch, MATSEQAIJCUSPARSE, MATMPIAIJCUSPARSE, MATSEQDENSECUDA, MATSEQAIJHIPSPARSE, MATMPIAIJHIPSPARSE,
                                          MATSEQDENSEHIP, ""));
    }
    if (mu > 1 && batch) {
      Mat        &B = multiply ? X_[1] : C_, &Y = multiply ? X_[0] : Y_;
      PetscLayout rmap;
      PetscInt    rows = 0, columns = 0;

      PetscCall(MatGetLayouts(A, &rmap, nullptr));
      PetscCheck(rmap->n == getDof(), rmap->comm, PETSC_ERR_ARG_SIZ, "Incompatible device operator and matrix row sizes");
      if (Y) PetscCall(MatGetSize(Y, &rows, &columns));
      if (rows != rmap->N || columns != mu) {
        PetscLayout cmap = nullptr;

        if (ksp_->mat_rhs) PetscCall(MatGetLayouts(ksp_->mat_rhs, nullptr, &cmap));
        for (Mat *M : {&Y, &B}) {
          PetscScalar *array = M == &Y ? out : const_cast<PetscScalar *>(in);

          PetscCall(MatDestroy(M));
          PetscCall(MatCreate(PetscObjectComm((PetscObject)ksp_), M));
          if (cmap && cmap->N == mu) PetscCall(MatSetLayouts(*M, rmap, cmap));
          else PetscCall(MatSetSizes(*M, getDof(), PETSC_DECIDE, rmap->N, mu));
          PetscCall(MatSetType(*M, PetscMemTypeCUDA(mtype_) ? MATDENSECUDA : MATDENSEHIP));
  #if PetscDefined(HAVE_CUDA)
          if (PetscMemTypeCUDA(mtype_)) PetscCall(MatDenseCUDASetPreallocation(*M, array));
  #endif
  #if PetscDefined(HAVE_HIP)
          if (PetscMemTypeHIP(mtype_)) PetscCall(MatDenseHIPSetPreallocation(*M, array));
  #endif
          PetscCall(MatDenseReplaceArrayWithMemType(*M, mtype_, nullptr));
        }
      }
      PetscCall(MatDensePlaceArrayWithMemType(B, mtype_, in));
      PetscCall(MatDensePlaceArrayWithMemType(Y, mtype_, out));
      if (multiply) PetscCall(multiplyBlock(A, B, Y));
      else PetscCall(KSP_PCMatApply(ksp_, B, Y));
      PetscCall(MatDenseResetArrayWithMemType(Y, mtype_));
      PetscCall(MatDenseResetArrayWithMemType(B, mtype_));
      PetscFunctionReturn(PETSC_SUCCESS);
    }
    if (!b_) {
      PetscLayout rows;
      PetscCall(MatGetLayouts(A, &rows, nullptr));
      PetscCheck(rows->n == getDof(), rows->comm, PETSC_ERR_ARG_SIZ, "Incompatible device operator and matrix row sizes");
      if (rows->size > 1) {
        PetscCall(VecCreateMPIWithLayoutAndArray_Private(rows, nullptr, &b_));
        PetscCall(VecSetType(b_, PetscMemTypeCUDA(mtype_) ? VECMPICUDA : VECMPIHIP));
      } else PetscCall(VecCreateMPIWithArrayAndMemType(rows->comm, mtype_, rows->bs, rows->n, rows->N, nullptr, &b_));
      PetscCall(VecDuplicate(b_, &x_));
    }
    for (int nu = 0; nu < mu; ++nu) {
      PetscCall(vecArray<true>(b_, getDof() ? in + static_cast<std::size_t>(nu) * getDof() : in));
      PetscCall(vecArray<true>(x_, getDof() ? out + static_cast<std::size_t>(nu) * getDof() : out));
      if (multiply) PetscCall(KSP_MatMult(ksp_, A, b_, x_));
      else PetscCall(KSP_PCApply(ksp_, b_, x_));
      PetscCall(vecArray<false>(x_));
      PetscCall(vecArray<false>(b_));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

public:
  PETScDeviceOperator(PETScOperator &owner, PetscMemType mtype) : PETScOperator(&owner), mtype_(mtype) { }
  static PETScDeviceOperator &get(PETScOperator &owner, PetscMemType mtype)
  {
    if (!owner.device_ || owner.device_->mtype_ != mtype) owner.device_.reset(new PETScDeviceOperator(owner, mtype));
    return *owner.device_;
  }
  template <class K>
  PetscErrorCode GMV(const K *const in, K *const out, const int &mu = 1) const
  {
    return applyDevice(in, out, mu, true);
  }
  template <bool = false, class K>
  PetscErrorCode apply(const K *const in, K *const out, const unsigned short &mu = 1, K * = nullptr, const unsigned short & = 0) const
  {
    return applyDevice(in, out, mu, false);
  }
};
#endif

template <class K>
inline PetscErrorCode convert(MatrixCSR<K> *const &A, Mat &P)
{
  PetscFunctionBeginUser;
  PetscCall(MatCreate(PETSC_COMM_SELF, &P));
  PetscCall(MatSetSizes(P, A->n_, A->m_, A->n_, A->m_));
  if (!A->sym_) {
    PetscCall(MatSetType(P, MATSEQAIJ));
    if (std::is_same<int, PetscInt>::value) {
      PetscCall(MatSeqAIJSetPreallocationCSR(P, reinterpret_cast<PetscInt *>(A->ia_), reinterpret_cast<PetscInt *>(A->ja_), A->a_));
    } else {
      PetscInt *I = new PetscInt[A->n_ + 1];
      PetscInt *J = new PetscInt[A->nnz_];
      std::copy_n(A->ia_, A->n_ + 1, I);
      std::copy_n(A->ja_, A->nnz_, J);
      PetscCall(MatSeqAIJSetPreallocationCSR(P, I, J, A->a_));
      delete[] J;
      delete[] I;
    }
  } else {
    PetscInt    *I = new PetscInt[A->n_ + 1];
    PetscInt    *J = new PetscInt[A->nnz_];
    PetscScalar *C = new PetscScalar[A->nnz_];
    static_assert(sizeof(int) <= sizeof(PetscInt), "Unsupported PetscInt type");
    Wrapper<K>::template csrcsc<'C', 'C'>(&A->n_, A->a_, A->ja_, A->ia_, C, reinterpret_cast<int *>(J), reinterpret_cast<int *>(I));
    PetscCall(MatSetType(P, MATSEQSBAIJ));
    if (!std::is_same<int, PetscInt>::value) {
      int *ia = reinterpret_cast<int *>(I);
      int *ja = reinterpret_cast<int *>(J);
      for (unsigned int i = A->n_ + 1; i-- > 0;) I[i] = ia[i];
      for (unsigned int i = A->nnz_; i-- > 0;) J[i] = ja[i];
    }
    PetscCall(MatSeqSBAIJSetPreallocationCSR(P, 1, I, J, C));
    delete[] C;
    delete[] J;
    delete[] I;
  }
  PetscFunctionReturn(PETSC_SUCCESS);
}

#if defined(PETSCSUB)
  #undef HPDDM_CHECK_COARSEOPERATOR
  #define HPDDM_CHECK_SUBDOMAIN
  #include "HPDDM_preprocessor_check.hpp"
  #define SUBDOMAIN HPDDM::PetscSub
template <class K>
class PetscSub {
private:
  PETScOperator *op_{};

public:
  PetscSub()                 = default;
  PetscSub(const PetscSub &) = delete;
  ~PetscSub() { dtor(); }
  static constexpr char numbering_ = 'C';
  PetscErrorCode        dtor()
  {
    PetscFunctionBeginUser;
    if (op_) PetscCall(KSPDestroy(const_cast<KSP *>(&op_->ksp_)));
    delete op_;
    op_ = nullptr;
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  template <char N = HPDDM_NUMBERING>
  PetscErrorCode numfact(MatrixCSR<K> *const &A, bool = false, K *const & = nullptr)
  {
    static_assert(N == 'C' || N == 'F', "Unknown numbering");
    KSP           ksp;
    PC            pc;
    Mat           P;
    const Option &opt = *Option::get();
    PetscFunctionBeginUser;
    if (!op_) PetscCall(KSPCreate(PETSC_COMM_SELF, &ksp));
    else ksp = op_->ksp_;
    if (N == 'C') PetscCall(convert(A, P));
    else {
      P = nullptr;
      std::cerr << "Not implemented" << std::endl;
    }
    std::string prefix("petsc_" + std::string(HPDDM_PREFIX) + opt.getPrefix());
    PetscCall(MatSetOptionsPrefix(P, prefix.c_str()));
    PetscCall(KSPSetOptionsPrefix(ksp, prefix.c_str()));
    PetscCall(KSPSetOperators(ksp, P, P));
    PetscCall(MatDestroy(&P));
    PetscCall(KSPSetType(ksp, KSPPREONLY));
    PetscCall(KSPGetPC(ksp, &pc));
    PetscCall(PCSetType(pc, A->sym_ ? PCCHOLESKY : PCLU));
    PetscCall(KSPSetFromOptions(ksp));
    PetscCall(KSPSetUp(ksp));
    if (opt.val<char>("verbosity", 0) >= 4) PetscCall(KSPView(ksp, PETSC_VIEWER_STDOUT_SELF));
    if (!op_) op_ = new PETScOperator(ksp, A->n_);
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscErrorCode solve(K *const x, const unsigned short &n = 1) const
  {
    PetscFunctionBeginUser;
    if (op_) {
      K *b = new K[static_cast<std::size_t>(n) * op_->super::n_];
      PetscCallCXX(std::copy_n(x, n * op_->super::n_, b));
      PetscCall(op_->apply(b, x, n));
      delete[] b;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  PetscErrorCode solve(const K *const b, K *const x, const unsigned short &n = 1) const
  {
    PetscFunctionBeginUser;
    if (op_) PetscCall(op_->apply(b, x, n));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
};
#endif // PETSCSUB
} // namespace HPDDM
