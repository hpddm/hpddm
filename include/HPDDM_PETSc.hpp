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
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_HAVE_HPDDM) && PETSC_VERSION_GE(3, 27, 0)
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

  template <class K>
  PetscErrorCode applyVector(Mat A, PC pc, PetscBool host, const K *in, K *out) const
  {
    const bool place = host && std::is_same<PetscScalar, K>::value;

    PetscFunctionBeginUser;
    if (!b_) {
      if (place) {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_HAVE_HPDDM) && PETSC_VERSION_GE(3, 27, 0)
        PetscLayout rows;
        PetscCall(MatGetLayouts(A, &rows, nullptr));
        PetscCheck(rows->n == super::n_, rows->comm, PETSC_ERR_ARG_SIZ, "Incompatible operator and matrix row sizes");
        PetscCall(VecCreateMPIWithLayoutAndArray_Private(rows, nullptr, &b_));
        PetscCall(VecCreateMPIWithLayoutAndArray_Private(rows, nullptr, &x_));
#else
        PetscInt N;
        PetscCall(MatGetSize(A, &N, nullptr));
        PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, &b_));
        PetscCall(VecCreateMPIWithArray(PetscObjectComm((PetscObject)ksp_), 1, super::n_, N, nullptr, &x_));
#endif
      } else PetscCall(MatCreateVecs(A, &b_, &x_));
    }
    if (place) {
      PetscCall(VecPlaceArray(b_, reinterpret_cast<const PetscScalar *>(in)));
      PetscCall(VecPlaceArray(x_, reinterpret_cast<PetscScalar *>(out)));
    } else {
      PetscScalar *write;
      PetscCall(VecGetArrayWrite(b_, &write));
      std::copy_n(in, super::n_, write);
      PetscCall(VecRestoreArrayWrite(b_, &write));
    }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    if (pc) PetscCall(KSP_PCApply(ksp_, b_, x_));
    else PetscCall(KSP_MatMult(ksp_, A, b_, x_));
#else
    if (pc) PetscCall(PCApply(pc, b_, x_));
    else PetscCall(MatMult(A, b_, x_));
#endif
    if (place) {
      PetscCall(VecResetArray(x_));
      PetscCall(VecResetArray(b_));
    } else {
      const PetscScalar *read;
      PetscCall(VecGetArrayRead(x_, &read));
      HPDDM::copy_n(read, super::n_, out);
      PetscCall(VecRestoreArrayRead(x_, &read));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

  template <class K>
  PetscErrorCode createDensePair(Mat A, VecType vtype, PetscBool host, int mu, const K *in, K *out, Mat &B, Mat &Y) const
  {
    const MPI_Comm comm  = PetscObjectComm((PetscObject)ksp_);
    const bool     place = host && std::is_same<PetscScalar, K>::value;
    PetscLayout    rows;

    PetscFunctionBeginUser;
    PetscCall(MatGetLayouts(A, &rows, nullptr));
    PetscCheck(rows->n == super::n_, comm, PETSC_ERR_ARG_SIZ, "Incompatible operator and matrix row sizes");
#if defined(PETSC_PCHPDDM_MAXLEVELS) && PETSC_VERSION_GE(3, 27, 0)
    PetscLayout cols = nullptr;
    if (host && ksp_->mat_rhs) PetscCall(MatGetLayouts(ksp_->mat_rhs, nullptr, &cols));
#endif
    for (Mat *M : {&Y, &B}) {
      PetscScalar *array = place ? reinterpret_cast<PetscScalar *>(M == &Y ? out : const_cast<K *>(in)) : nullptr;
      PetscCall(MatDestroy(M));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && PETSC_VERSION_GE(3, 27, 0)
      if (cols && cols->N == mu) {
        PetscCall(MatCreate(comm, M));
        PetscCall(MatSetLayouts(*M, rows, cols));
        PetscCall(MatSetType(*M, MATDENSE));
        PetscCall(MatSeqDenseSetPreallocation(*M, array));
        PetscCall(MatMPIDenseSetPreallocation(*M, array));
      } else
#endif
        PetscCall(MatCreateDenseFromVecType(comm, vtype, super::n_, PETSC_DECIDE, rows->N, mu, PETSC_DECIDE, array, M));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
  }

public:
  PETScOperator(const PETScOperator &) = delete;
  PETScOperator(const KSP &ksp, PetscInt n) : super(n), ksp_(ksp)
  {
    PC pc;
    PetscCallVoid(KSPGetPC(ksp, &pc));
    PetscCallVoid(PCSetFromOptions(pc));
    PetscCallVoid(PCSetUp(pc));
  }
  PETScOperator(const KSP &ksp, PetscInt n, PetscInt) : PETScOperator(ksp, n) { }
  ~PETScOperator() { PetscCallVoid(reset()); }
  PetscErrorCode reset()
  {
    PetscFunctionBeginUser;
    PetscCall(MatDestroy(&Y_));
    PetscCall(MatDestroy(&C_));
    PetscCall(MatDestroy(X_));
    PetscCall(MatDestroy(X_ + 1));
    PetscCall(VecDestroy(&x_));
    PetscCall(VecDestroy(&b_));
    PetscFunctionReturn(PETSC_SUCCESS);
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
    if (mu == 1) PetscCall(applyVector(A, nullptr, host, in, out));
    else {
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
        PetscCall(createDensePair(A, vtype, host, mu, flg ? nullptr : in, out, X_[1], X_[0]));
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
#if !defined(PETSC_HAVE_HPDDM) || defined(PETSC_PCHPDDM_MAXLEVELS) || defined(PETSCSUB)
  template <bool = false, class K>
  PetscErrorCode apply(const K *const in, K *const out, const unsigned short &mu = 1, K * = nullptr, const unsigned short & = 0) const
  {
    PC                 pc;
    Mat                A;
    const PetscScalar *read;
    PetscScalar       *write;
    PetscBool          flg;
    VecType            vtype = VECSTANDARD;
    PetscBool          host  = PETSC_TRUE;

    PetscFunctionBeginUser;
    PetscCall(KSPGetPC(ksp_, &pc));
    PetscCall(KSPGetOperators(ksp_, &A, nullptr));
    PetscCall(PetscObjectTypeCompareAny((PetscObject)A, &flg, MATSEQKAIJ, MATMPIKAIJ, ""));
    if (flg) {
      PetscInt bs, n, N;
      PetscCall(MatGetSize(A, &N, nullptr));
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
        PetscCall(createDensePair(A, vtype, host, mu, in, out, C_, Y_));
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
    } else PetscCall(applyVector(A, pc, host, in, out));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
#endif
  // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
  std::string prefix() const
  {
    const char *prefix = nullptr;
    if (ksp_) PetscCallContinue(KSPGetOptionsPrefix(ksp_, &prefix));
    return prefix ? prefix : "";
  }
};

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
