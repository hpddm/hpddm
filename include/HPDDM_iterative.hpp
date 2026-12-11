/*
   This file is part of HPDDM.

   Author(s): Pierre Jolivet <pierre@joliv.et>
        Date: 2014-11-05

   Copyright (C) 2011-2014 Université de Grenoble
                 2015      Eidgenössische Technische Hochschule Zürich
                 2016-     Centre National de la Recherche Scientifique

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

#include <cassert>

#include "HPDDM_LAPACK.hpp"

#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  #define HPDDM_CALL(arg) \
    do { \
      int ierr = (arg); \
      if (ierr < 0) return (ierr); \
    } while (0)
  #define HPDDM_TOL(tol, A)    tol
  #define HPDDM_MAX_IT(max, A) max
  #define HPDDM_IT(i, A)       i
  #define HPDDM_RET(i)         i
  #define HPDDM_GUESS_ZERO(A)  false
#else
  #define HPDDM_CALL(arg)      PetscCall(PetscErrorCode(arg))
  #define HPDDM_TOL(tol, A)    (static_cast<underlying_type<K>>(A.ksp_->rtol))
  #define HPDDM_MAX_IT(max, A) (A.ksp_->max_it)
  #define HPDDM_IT(i, A)       (A.ksp_->its)
  #define HPDDM_RET(i)         0
  #define HPDDM_GUESS_ZERO(A)  (A.ksp_->guess_zero)
#endif

namespace HPDDM
{
template <class K, class T = int>
struct EmptyOperator : OptionsPrefix<K> {
  using integer_type = T;
  const T n_;
  explicit EmptyOperator(T n) : OptionsPrefix<K>(), n_(n) { }
  constexpr T                          getDof() const { return n_; }
  static constexpr underlying_type<K> *getScaling() { return nullptr; }
  template <bool, class U>
  static constexpr bool start(const U *const, U *const, const unsigned short & = 1)
  {
    return false;
  }
  static std::unordered_map<unsigned int, K> boundaryConditions() { return std::unordered_map<unsigned int, K>(); }
  static constexpr bool                      end(const bool) { return false; }
};
template <class Operator, class K, class T = int>
struct CustomOperator : EmptyOperator<K> {
  const Operator *const A_;
  CustomOperator(const Operator *const A, T n) : EmptyOperator<K, T>(n), A_(A) { }
  int GMV(const K *const in, K *const out, const int &mu = 1) const;
};
template <class K>
class CustomOperator<MatrixCSR<K>, K> : public EmptyOperator<K> {
private:
  const MatrixCSR<K> *A_;

public:
  explicit CustomOperator(const MatrixCSR<K> *const A) : EmptyOperator<K>(A ? A->n_ : 0), A_(A) { }
  const MatrixCSR<K> *getMatrix() const { return A_; }
  void                setMatrix(MatrixCSR<K> *const A)
  {
    if (A && A->n_ == EmptyOperator<K>::n_) {
      delete A_;
      A_ = A;
    }
  }
  int GMV(const K *const in, K *const out, const int &mu = 1) const
  {
    Wrapper<K>::csrmm(A_->sym_, &(EmptyOperator<K>::n_), &mu, A_->a_, A_->ia_, A_->ja_, in, out);
    return 0;
  }
};

/* Class: Iterative method
 *  A class that implements various iterative methods. */
class IterativeMethod {
private:
  /* Function: outputResidual
         *  Prints information about the residual at a given iteration. */
  template <char T, class K>
  static void checkConvergence(const char verbosity, const unsigned short j, const unsigned short i, const underlying_type<K> &tol, const int &mu,
                               const underlying_type<K> *const norm, const K *const res, short *const conv, const short sentinel)
  {
    for (unsigned short nu = 0; nu < mu; ++nu)
      if (conv[nu] == -sentinel &&
          ((tol > underlying_type<K>() && HPDDM::abs(res[nu]) / norm[nu] <= tol) || (tol < underlying_type<K>() && HPDDM::abs(res[nu]) <= -tol)))
        conv[nu] = i;
#if !HPDDM_PETSC || defined(PETSCSUB) || defined(MU_SLEPC)
    if (verbosity > 2) {
      constexpr auto     method = (T == 2 ? "CG" : (T == 4 ? "GCRODR" : "GMRES"));
      unsigned short     tmp[2]{0, 0};
      underlying_type<K> beta = conv[0] == -sentinel || conv[0] == i ? std::abs(res[0]) : underlying_type<K>();
      for (unsigned short nu = 0; nu < mu; ++nu) {
        if (conv[nu] != -sentinel) ++tmp[0];
        else if (std::abs(res[nu]) > beta) {
          beta   = std::abs(res[nu]);
          tmp[1] = nu;
        }
      }
      if (tol > 0.0) std::cout << method << ": " << std::setw(3) << j << " " << beta << " " << norm[tmp[1]] << " " << beta / norm[tmp[1]] << " < " << tol;
      else std::cout << method << ": " << std::setw(3) << j << " " << beta << " < " << -tol;
      if (mu > 1) {
        std::cout << " (rhs #" << tmp[1] + 1;
        if (tmp[0]) std::cout << ", " << tmp[0] << " converged rhs";
        std::cout << ")";
      }
      std::cout << std::endl;
    }
#else
    ignore(verbosity, j);
#endif
  }
  template <char T, class K>
  static unsigned short checkBlockConvergence(const char verbosity, const int i, const underlying_type<K> &tol, const int mu, const int d,
                                              const underlying_type<K> *const norm, const K *const res, const int ldh, K *const work, const unsigned short t,
                                              const bool recycle = T == 5, const K *const reconstruction = nullptr)
  {
    underlying_type<K> *pt   = reinterpret_cast<underlying_type<K> *>(work);
    unsigned short      conv = 0;
    if (T == 3 || T == 6) {
      for (unsigned short nu = 0; nu < mu / t; ++nu) {
        pt[nu] = HPDDM::sqrt(HPDDM::real(res[nu]));
        if (((tol > underlying_type<K>() && (norm[nu] != underlying_type<K>() ? pt[nu] / norm[nu] <= tol : pt[nu] == underlying_type<K>())) ||
             (tol < underlying_type<K>() && pt[nu] <= -tol)))
          ++conv;
      }
    } else if (t <= 1) {
      conv = mu - d;
      for (unsigned short nu = 0; nu < d; ++nu) {
        int dim = nu + 1;
        pt[nu]  = Blas<K>::nrm2(&dim, res + nu * ldh, &i_1);
        if (((tol > underlying_type<K>() && pt[nu] / norm[nu] <= tol) || (tol < underlying_type<K>() && pt[nu] <= -tol))) ++conv;
      }
    } else {
      std::fill_n(work, d, K());
      for (unsigned short nu = 0; nu < d; ++nu) {
        const int length = nu + 1;
        K         weight(1);
        for (int j = d; j < t; ++j) weight += reconstruction[nu + j * ldh];
        Blas<K>::axpy(&length, &weight, res + nu * ldh, &i_1, work, &i_1);
      }
      *pt = Blas<K>::nrm2(&d, work, &i_1);
      if (((tol > underlying_type<K>() && *pt / *norm <= tol) || (tol < underlying_type<K>() && *pt <= -tol))) ++conv;
    }
#if !HPDDM_PETSC || defined(PETSCSUB) || defined(MU_SLEPC)
    if (verbosity > 2) {
      const char *const   method = (T == 3 ? "BCG" : (recycle ? "BGCRODR" : (T == 6 ? "BFBCG" : "BGMRES")));
      underlying_type<K> *max;
      if (tol > 0.0) {
        unsigned short j = 0;
        for (unsigned short k = 1; k < d / t; ++k) {
          if (pt[j] / norm[j] < pt[k] / norm[k]) j = k;
        }
        max = pt + j;
        std::cout << method << ": " << std::setw(3) << i << " " << *max << " " << norm[j] << " " << *max / norm[j] << " < " << tol;
      } else {
        max = std::max_element(pt, pt + d / t);
        std::cout << method << ": " << std::setw(3) << i << " " << *max << " < " << -tol;
      }
      if (d != t || t != mu) {
        std::cout << " (rhs #" << std::distance(pt, max) + 1;
        if (conv > d) std::cout << ", " << t * conv - d << " converged rhs";
        if (d != mu) std::cout << ", " << mu - d << " deflated rhs";
        std::cout << ")";
      }
      std::cout << std::endl;
    }
#else
    ignore(verbosity, i, recycle);
#endif
    return t * conv;
  }
  template <char T>
  static void convergence(const char verbosity, const unsigned short i, const unsigned short m)
  {
    if (verbosity) {
      constexpr auto method = (T == 1
                                 ? "BGMRES"
                                 : (T == 2 ? "CG"
                                           : (T == 3 ? "BCG" : (T == 4 ? "GCRODR" : (T == 5 ? "BGCRODR" : (T == 6 ? "BFBCG" : (T == 7 ? "PCG" : "GMRES")))))));
      if (i != m + 1) std::cout << method << " converges after " << i << " iteration" << (i > 1 ? "s" : "") << std::endl;
      else std::cout << method << " does not converge after " << m << " iteration" << (m > 1 ? "s" : "") << std::endl;
    }
  }
  template <char T, class K, class Operator>
  static void options(const Operator &A, K *const d, int *const i, unsigned short *const m, char *const id)
  {
#if !HPDDM_PETSC
    const std::string prefix                                                 = A.prefix();
    const Option     &opt                                                    = *Option::get();
    m[T == 1 || T == 5 ? 2 : (T == 0 || T == 3 || T == 4 || T == 6 ? 1 : 0)] = std::min(opt.val<short>(prefix + "max_it", 100),
                                                                                        std::numeric_limits<short>::max());
    if (T == 7) {
      d[0] = opt.val(prefix + "richardson_damping_factor", 1.0);
      return;
    }
    d[T == 1 || T == 5 || T == 6] = opt.val(prefix + "tol", 1.0e-6);
    id[0]                         = opt.val<char>(prefix + "verbosity", 0);
    if (T == 1 || T == 5 || T == 6) {
      d[0]      = opt.val(prefix + "deflation_tol", -1.0);
      m[T != 6] = opt.val<unsigned short>(prefix + "enlarge_krylov_subspace", 1);
    }
    if (T == 0 || T == 1 || T == 4 || T == 5) {
      id[2] = opt.val<char>(prefix + "orthogonalization", HPDDM_ORTHOGONALIZATION_CGS) + (opt.val<char>(prefix + "qr", HPDDM_QR_CHOLQR) << 2);
      m[0]  = std::min(
        {static_cast<unsigned short>(std::numeric_limits<short>::max()), opt.val<unsigned short>(prefix + "gmres_restart", 40), m[T == 1 || T == 5 ? 2 : 1]});
    }
    if (T == 0 || T == 1 || T == 2 || T == 4 || T == 5) id[1] = opt.val<char>(prefix + "variant", HPDDM_VARIANT_RIGHT);
    if (T == 3 || T == 6) id[1] = opt.val<char>(prefix + "qr", HPDDM_QR_CHOLQR);
    if (T == 4 || T == 5) {
      *i    = std::min(m[0] - 1, opt.val<int>(prefix + "recycle", 0));
      id[3] = opt.val<char>(prefix + "recycle_target", HPDDM_RECYCLE_TARGET_SM);
      id[4] = opt.val<char>(prefix + "recycle_strategy", HPDDM_RECYCLE_STRATEGY_A) +
              4 * (std::min(opt.val<unsigned short>(prefix + "recycle_same_system"), static_cast<unsigned short>(2)));
    }
    if (std::abs(d[T == 1 || T == 5 || T == 6]) < std::numeric_limits<underlying_type<K>>::epsilon()) {
      if (id[0])
        std::cout << "WARNING -- the tolerance of the iterative method was set to " << d[T == 1 || T == 5 || T == 6]
  #if __cpp_rtti || defined(__GXX_RTTI) || defined(__INTEL_RTTI__) || defined(_CPPRTTI)
                  << " which is lower than the machine epsilon for type " << demangle(typeid(underlying_type<K>).name())
  #endif
                  << ", forcing the tolerance to " << 4 * std::numeric_limits<underlying_type<K>>::epsilon() << std::endl;
      d[T == 1 || T == 5 || T == 6] = 4 * std::numeric_limits<underlying_type<K>>::epsilon();
    }
#else
    ignore(A, d, i, m, id);
#endif
  }
  /* Function: allocate
         *  Allocates workspace arrays for <Iterative method::CG>. */
  /* Function: updateSol
         *
         *  Updates a solution vector after convergence of <Iterative method::GMRES>.
         *
         * Template Parameters:
         *    excluded       - True if the main processes are excluded from the domain decomposition, false otherwise.
         *    K              - Scalar type.
         *
         * Parameters:
         *    variant        - Type of preconditioning.
         *    n              - Size of the vector.
         *    x              - Solution vector.
         *    k              - Dimension of the Hessenberg matrix.
         *    h              - Hessenberg matrix.
         *    s              - Coefficients in the Krylov subspace.
         *    v              - Basis of the Krylov subspace. */
  template <class K>
  static void computeMin(const K *const *const h, K *const s, const short *const hasConverged, const int &mu, const int &deflated = -1, const int &shift = 0,
                         const int leadingDimension = 0)
  {
    int ldh = leadingDimension ? leadingDimension : std::distance(h[0], h[1]) / std::abs(deflated);
    if (deflated != -1) {
      int dim = std::abs(*hasConverged) - deflated * shift;
      int info;
      Lapack<K>::trtrs("U", "N", "N", &dim, &deflated, *h + deflated * shift * (1 + ldh), &ldh, s, &ldh, &info);
    } else
      for (unsigned short nu = 0; nu < mu; ++nu) {
        int dim = std::abs(hasConverged[nu]);
        if (dim) Blas<K>::trsv("U", "N", "N", &(dim -= shift), *h + shift * (1 + ldh) + (ldh / mu) * nu, &ldh, s + nu, &mu);
      }
  }
  template <bool excluded, class Operator, class K, class T, class Operations>
  static int addSol(const Operator &A, const char variant, const int n, K *const x, const int ldh, const K *const s, T *const *const v,
                    const short *const hasConverged, const int mu, K *const work, Operations &ops, const int deflated = -1)
  {
    const int  width      = deflated < 0 ? mu : deflated;
    const bool direct     = variant == HPDDM_VARIANT_LEFT && width == mu;
    K *const   out        = direct ? x : work;
    K *const   correction = variant == HPDDM_VARIANT_RIGHT ? (std::is_const<T>::value ? work + mu * n : const_cast<K *>(v[ldh / width - 1])) : work;
    if (deflated < 0) {
      for (int j = 0; j < mu; ++j) {
        const int dim = std::abs(hasConverged[j]);
        if (dim) HPDDM_CALL(ops.blockProduct(n, dim, 1, K(1), *v + j * n, s + j, dim, K(direct), out + j * n, mu * n, n, mu));
        else if (!direct) HPDDM_CALL(ops.zero(n, out + j * n));
      }
    } else HPDDM_CALL(ops.blockProduct(n, *hasConverged, width, K(1), *v, s, ldh, K(direct), out));
    if (variant == HPDDM_VARIANT_RIGHT) HPDDM_CALL(A.template apply<excluded>(work, correction, width));
    if (!direct) {
      if (width < mu) HPDDM_CALL(ops.blockProduct(n, width, mu - width, K(1), correction, s + width * ldh, ldh, K(1), x + width * n));
      if (deflated < 0) {
        for (int j = 0; j < mu; ++j)
          if (hasConverged[j]) HPDDM_CALL(ops.axpby(n, K(1), correction + j * n, K(1), x + j * n));
      } else HPDDM_CALL(ops.axpby(width * n, K(1), correction, K(1), x));
    }
    return 0;
  }
  template <bool excluded, class Operator, class K, class T, class Operations>
  static int updateSolRecycling(const Operator &A, const char variant, const int &n, K *const x, const K *const *const h, K *const s, K *const *const v,
                                T *const norm, const K *const C, const K *const U, const short *const hasConverged, const int shift, const int mu,
                                K *const work, const MPI_Comm &comm, const int ldh, Operations &ops, std::vector<K> &coefficients, const int &deflated = -1)
  {
#if !HPDDM_PETSC
    const bool same = Option::get()->template val<unsigned short>(A.prefix("recycle_same_system"));
#else
    const bool same = false;
#endif
    const int dim = ldh / (deflated == -1 ? mu : deflated);
    if (C && U) {
      computeMin(h, s + shift * (deflated == -1 ? mu : deflated), hasConverged, mu, deflated, shift, ldh);
      const int ldv = (deflated == -1 ? mu : deflated) * n;
      if (deflated == -1) {
        if (same) std::fill_n(s, shift * mu, K());
        else {
          coefficients.resize(shift);
          for (int nu = 0; nu < mu; ++nu) {
            if (hasConverged[nu])
              HPDDM_CALL(ops.gram(n, shift, 1, C + nu * n, v[shift] + nu * n, coefficients.data(), reinterpret_cast<const underlying_type<K> *>(A.getScaling()),
                                  work, ldv));
            for (int i = 0; i < shift; ++i) s[i * mu + nu] = hasConverged[nu] ? norm[nu] * coefficients[i] : K();
          }
          ignore(MPI_Allreduce(MPI_IN_PLACE, s, shift * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
        }
        if (!excluded && n)
          for (unsigned short nu = 0; nu < mu; ++nu) {
            if (std::abs(hasConverged[nu])) {
              int diff = std::abs(hasConverged[nu]) - shift;
              Blas<K>::gemv("N", &shift, &diff, &(Wrapper<K>::d_2), h[shift] + nu * dim, &ldh, s + shift * mu + nu, &mu, &(Wrapper<K>::d_1), s + nu, &mu);
            }
          }
      } else {
        int bK   = deflated * shift;
        K   beta = K();
        if (!same) {
          coefficients.resize(static_cast<std::size_t>(bK) * deflated);
          HPDDM_CALL(ops.gram(n, bK, deflated, C, v[shift], coefficients.data(), reinterpret_cast<const underlying_type<K> *>(A.getScaling()), work));
          ignore(MPI_Allreduce(MPI_IN_PLACE, coefficients.data(), bK * deflated, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
          Blas<K>::trmm("R", "U", "N", "N", &bK, &deflated, &(Wrapper<K>::d_1), reinterpret_cast<const K *>(norm), &ldh, coefficients.data(), &bK);
          for (int j = 0; j < deflated; ++j) std::copy_n(coefficients.data() + j * bK, bK, s + j * ldh);
          beta = Wrapper<K>::d_1;
        }
        int diff = *hasConverged - deflated * shift;
        Blas<K>::gemm("N", "N", &bK, &deflated, &diff, &(Wrapper<K>::d_2), h[shift], &ldh, s + shift * deflated, &ldh, &beta, s, &ldh);
      }
      HPDDM_CALL(ops.copy(shift * ldv, U, v[variant == HPDDM_VARIANT_FLEXIBLE ? dim : 0]));
    } else if (!excluded) computeMin(h, s, hasConverged, mu, deflated, 0, ldh);
    return addSol<excluded>(A, variant, n, x, ldh, s, static_cast<const K *const *>(v + dim * (variant == HPDDM_VARIANT_FLEXIBLE)), hasConverged, mu, work, ops,
                            deflated);
  }
  template <class T, std::enable_if_t<std::is_pointer<T>::value> * = nullptr>
  static void clean(T *const &pt)
  {
    delete[] *pt;
    delete[] pt;
  }
  template <class T, std::enable_if_t<!std::is_pointer<T>::value> * = nullptr>
  static void clean(T *const &pt)
  {
    delete[] pt;
  }
  template <class K, class T, std::enable_if_t<std::is_pointer<T>::value> * = nullptr>
  static void axpy(const int *const n, const K *const a, const T *const x, const int *const incx, T *const y, const int *const incy)
  {
    static_assert(std::is_same<std::remove_pointer_t<T>, K>::value, "Wrong types");
    Blas<std::remove_pointer_t<T>>::axpy(n, a, *x, incx, *y, incy);
  }
  template <class K, class T, std::enable_if_t<std::is_pointer<T>::value> * = nullptr>
  static void axpy(const int *const, const K *const, const T *const, const int *const, T const, const int *const)
  {
  }
  template <class K, class T, std::enable_if_t<!std::is_pointer<T>::value> * = nullptr>
  static void axpy(const int *const n, const K *const a, const T *const x, const int *const incx, T *const y, const int *const incy)
  {
    static_assert(std::is_same<T, K>::value, "Wrong types");
    Blas<T>::axpy(n, a, x, incx, y, incy);
  }
  template <class T, std::enable_if_t<std::is_pointer<T>::value> * = nullptr>
  static std::remove_pointer_t<T> dot(const int *const n, const T *const x, const int *const incx, const T *const y, const int *const incy)
  {
    return Blas<std::remove_pointer_t<T>>::dot(n, *x, incx, *y, incy) / 2.0;
  }
  template <class T, std::enable_if_t<!std::is_pointer<T>::value> * = nullptr>
  static T dot(const int *const n, const T *const x, const int *const incx, const T *const y, const int *const incy)
  {
    return Blas<T>::dot(n, x, incx, y, incy);
  }
  template <class T, class U, std::enable_if_t<std::is_pointer<T>::value> * = nullptr>
  static void diag(const int &, const U *const *const, T *const, T *const = nullptr)
  {
  }
  template <class T, std::enable_if_t<!std::is_pointer<T>::value> * = nullptr>
  static void diag(const int &n, const underlying_type<T> *const d, T *const in, T *const out = nullptr)
  {
    if (out) Wrapper<T>::diag(n, d, in, out);
    else Wrapper<T>::diag(n, d, in);
  }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  static PetscErrorCode initializeConvergence(KSP ksp, const int mu, const PetscReal *const norm, const PetscReal *const residual)
  {
    PetscFunctionBegin;
    PetscCall(KSPHPDDMConvergenceSetUp_Private(ksp, mu, norm, residual));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
  template <class K>
  static PetscErrorCode initializeConvergence(KSP ksp, const int mu, const K *const norm, const PetscReal *const residual)
  {
    std::unique_ptr<PetscReal[]> buffer(new PetscReal[mu]);

    PetscFunctionBegin;
    for (unsigned short nu = 0; nu < mu; ++nu) buffer[nu] = static_cast<PetscReal>(norm[nu]);
    PetscCall(initializeConvergence(ksp, mu, buffer.get(), residual));
    PetscFunctionReturn(PETSC_SUCCESS);
  }
#endif
  template <char method, bool excluded, class Operator, class K, class Operations, class Iteration, class Step, class Update>
  static int restartedGMRES(const Operator &A, const K *b, K *x, int mu, const MPI_Comm &comm, const unsigned short *m, const char *id, Iteration &it,
                            underlying_type<K> tol, K *const *v, K *Ax, K *s, underlying_type<K> *norm, Operations &ops, const Step &step, const Update &update,
                            K *const &U = nullptr, const int &k = 0, K *last = nullptr);
  template <bool excluded, class Operator, class K>
  static int applyArnoldiOperator(const Operator &A, char variant, K *const *v, int i, int restart, int mu, K *work)
  {
    if (variant == HPDDM_VARIANT_LEFT) {
      if (!excluded) HPDDM_CALL(A.GMV(v[i], work, mu));
      HPDDM_CALL(A.template apply<excluded>(work, v[i + 1], mu));
    } else {
      K *const z = variant == HPDDM_VARIANT_FLEXIBLE ? v[i + restart + 1] : work;
      HPDDM_CALL(A.template apply<excluded>(v[i], z, mu, v[i + 1]));
      if (!excluded) HPDDM_CALL(A.GMV(z, v[i + 1], mu));
    }
    return 0;
  }
  template <bool excluded, class Operator, class K, class Operations>
  static int computeResidual(const Operator &A, char variant, const K *b, K *x, K *v, int n, int mu, K *work, Operations &ops, bool zeroGuess = false)
  {
    K *const r = variant == HPDDM_VARIANT_LEFT ? work : v;
    if (zeroGuess) HPDDM_CALL(ops.copy(n * mu, b, r));
    else {
      if (!excluded) HPDDM_CALL(A.GMV(x, r, mu));
      HPDDM_CALL(ops.axpby(n * mu, K(1), b, K(-1), r));
    }
    if (variant == HPDDM_VARIANT_LEFT) HPDDM_CALL(A.template apply<excluded>(r, v, mu));
    return 0;
  }
  template <bool excluded, class Operator, class K>
  static int initializeNorm(const Operator &A, const char variant, const K *const b, K *const x, K *const v, const int n, K *work,
                            underlying_type<K> *const norm, const unsigned short mu, const unsigned short k, bool &allocate)
  {
    allocate                          = A.template start<excluded>(b, x, mu);
    const underlying_type<K> *const d = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
    if (variant == HPDDM_VARIANT_LEFT) HPDDM_CALL(A.template apply<excluded>(b, v, mu, work));
    const K *rhs = variant == HPDDM_VARIANT_LEFT ? v : b;
    if (k > 1) {
      for (int group = 0; group < mu / k; ++group)
        HPDDM_CALL((KrylovOperations<excluded, Operator, K>::sumColumns(n, k, rhs + group * k * n, work + group * n)));
      rhs = work;
    }
    if (variant == HPDDM_VARIANT_LEFT) {
      for (int j = 0; j < mu / k; ++j) {
        if (d) {
          norm[j] = 0;
          for (int i = 0; i < n; ++i) norm[j] += d[i] * HPDDM::norm(rhs[i + j * n]);
        } else norm[j] = HPDDM::real(Blas<K>::dot(&n, rhs + j * n, &i_1, rhs + j * n, &i_1));
      }
    } else {
      const std::unordered_map<unsigned int, typename Operator::scalar_type> map = A.boundaryConditions();
      for (unsigned short nu = 0; nu < mu / k; ++nu) {
        norm[nu] = 0.0;
        for (int i = 0; i < n; ++i) {
          if (HPDDM::abs(rhs[nu * n + i]) > underlying_type<K>(HPDDM_PEN * HPDDM_EPS) && map.find(i) != map.cend())
            norm[nu] += (d ? d[i] : underlying_type<K>(1.0)) * HPDDM::norm(rhs[nu * n + i] / underlying_type<K>(HPDDM_PEN));
          else norm[nu] += (d ? d[i] : underlying_type<K>(1.0)) * HPDDM::norm(rhs[nu * n + i]);
        }
      }
    }
    return 0;
  }
  template <bool excluded, class Operator, class K>
  struct KrylovOperations {
    std::unique_ptr<K[]> vectors;
    std::vector<K>       qrWork;
    static int           sumColumns(int n, int columns, const K *x, K *sum)
    {
      std::copy_n(x, n, sum);
      for (int j = 1; j < columns; ++j) Blas<K>::axpy(&n, &(Wrapper<K>::d_1), x + j * n, &i_1, sum, &i_1);
      return 0;
    }
    int splitStorage(std::size_t count, K *&b, K *&x) const
    {
      b = new K[count]();
      x = new K[count]();
      return 0;
    }
    int nonzeros(int n, const K *column, unsigned int limit, unsigned int &count) const
    {
      count = 0;
      for (int i = 0; i < n && count < limit; ++i) count += HPDDM::abs(column[i]) > underlying_type<K>(HPDDM_EPS);
      return 0;
    }
    int firstNonzero(int n, const K *column, int &row) const
    {
      row = std::find_if(column, column + n, [](const K &v) { return HPDDM::abs(v) > underlying_type<K>(HPDDM_EPS); }) - column;
      return 0;
    }
    int allocate(K *&ptr, const std::size_t count)
    {
      vectors.reset(new K[count]);
      ptr = vectors.get();
      return 0;
    }
    int release(K *&ptr)
    {
      vectors.reset();
      ptr = nullptr;
      return 0;
    }
    int initializeNorm(const Operator &A, const char variant, const K *const b, K *const x, K *const v, const int n, K *const work,
                       underlying_type<K> *const norm, const unsigned short mu, bool &allocate, const unsigned short enlargement = 1) const
    {
      return IterativeMethod::initializeNorm<excluded>(A, variant, b, x, v, n, work, norm, mu, enlargement, allocate);
    }
    int copy(const int n, const K *const x, K *const y) const
    {
      std::copy_n(x, n, y);
      return 0;
    }
    int copyColumns(int n, int cols, const K *src, int lds, K *dst, int ldd) const
    {
      for (int j = 0; j < cols; ++j) std::copy_n(src + static_cast<std::size_t>(j) * lds, n, dst + static_cast<std::size_t>(j) * ldd);
      return 0;
    }
    int realDot(const int n, const K *const x, const K *const y, underlying_type<K> *const dots, const int mu, const underlying_type<K> *const d) const
    {
      for (int nu = 0; nu < mu; ++nu) {
        if (excluded || !n) dots[nu] = underlying_type<K>();
        else if (d) {
          K sum = K();
          for (int j = 0; j < n; ++j) sum += d[j] * Wrapper<K>::conj(x[nu * n + j]) * y[nu * n + j];
          dots[nu] = HPDDM::real(sum);
        } else dots[nu] = HPDDM::real(Blas<K>::dot(&n, x + nu * n, &i_1, y + nu * n, &i_1));
      }
      return 0;
    }
    int realDots(const int n, const K *const x, const K *const basis, underlying_type<K> *const dots, const int mu, const int k,
                 const underlying_type<K> *const d) const
    {
      for (int j = 0; j < k; ++j) HPDDM_CALL(realDot(n, x, basis + static_cast<std::size_t>(j) * n * mu, dots + static_cast<std::size_t>(j) * mu, mu, d));
      return 0;
    }
    template <class Bool>
    int zeroLocked(const int n, const int mu, K *const r, K *const p, const Bool *const locked) const
    {
      for (int nu = 0; nu < mu; ++nu)
        if (locked[nu]) {
          HPDDM_CALL(zero(n, r + nu * n));
          HPDDM_CALL(zero(n, p + nu * n));
        }
      return 0;
    }
    int updateCGSolution(const int n, const int mu, const underlying_type<K> *const alpha, const K *const p, const K *const ap, K *const x, K *const r) const
    {
      for (int nu = 0; nu < mu; ++nu)
        if (alpha[nu] != underlying_type<K>()) {
          HPDDM_CALL(axpby(n, K(alpha[nu]), p + nu * n, K(1), x + nu * n));
          HPDDM_CALL(axpby(n, K(-alpha[nu]), ap + nu * n, K(1), r + nu * n));
        }
      return 0;
    }
    int updateCGDirection(const int n, const int mu, const K *const z, const K *const basis, const int k, const underlying_type<K> *const beta,
                          K *const p) const
    {
      if (!excluded && n) {
        if (p == basis) {
          for (int nu = 0; nu < mu; ++nu) HPDDM_CALL(axpby(n, K(1), z + nu * n, K(beta[nu]), p + nu * n));
        } else {
          HPDDM_CALL(copy(n * mu, z, p));
          for (int nu = 0; nu < mu; ++nu)
            for (int j = 0; j < k; ++j) {
              const underlying_type<K> a = beta[static_cast<std::size_t>(j) * mu + nu];
              if (a != underlying_type<K>()) HPDDM_CALL(axpby(n, K(a), basis + (static_cast<std::size_t>(j) * mu + nu) * n, K(1), p + nu * n));
            }
        }
      }
      return 0;
    }
    int gram(const int n, const int nx, const int ny, const K *const x, const K *const y, K *const h, const underlying_type<K> *const d, K *const work,
             int ldx = 0, int ldy = 0) const
    {
      if (!excluded && n) {
        if (!ldx) ldx = n;
        if (!ldy) ldy = n;
        if (d) {
          for (int j = 0; j < ny; ++j) Wrapper<K>::diag(n, d, y + j * ldy, work + j * n);
          ldy = n;
        }
        Blas<K>::gemm(&(Wrapper<K>::transc), "N", &nx, &ny, &n, &(Wrapper<K>::d_1), x, &ldx, d ? work : y, &ldy, &(Wrapper<K>::d_0), h, &nx);
      } else std::fill_n(h, nx * ny, K());
      return 0;
    }
    int blockProduct(const int n, const int nx, const int ny, K alpha, const K *x, const K *h, int ldh, K beta, K *y, int ldx = 0, int ldy = 0,
                     int inc = 1) const
    {
      if (!excluded && n) {
        if (!ldx) ldx = n;
        if (!ldy) ldy = n;
        if (ny == 1) Blas<K>::gemv("N", &n, &nx, &alpha, x, &ldx, h, &inc, &beta, y, &i_1);
        else Blas<K>::gemm("N", "N", &n, &ny, &nx, &alpha, x, &ldx, h, &ldh, &beta, y, &ldy);
      }
      return 0;
    }
    int blockAdd(const int n, const int nx, const int ny, K alpha, const K *x, const K *h, K *y) const
    {
      return blockProduct(n, nx, ny, alpha, x, h, nx, K(1), y);
    }
    int rightSolve(int n, int k, const K *r, int ldr, K *x, int ldx = 0) const
    {
      if (!ldx) ldx = n;
      if (!excluded && n && k) Blas<K>::trsm("R", "U", "N", "N", &n, &k, &(Wrapper<K>::d_1), r, &ldr, x, &ldx);
      return 0;
    }
    int factorQR(const char id, const int n, const int mu, K *const q, K *const r, const underlying_type<K> *const d, K *work, const MPI_Comm &comm, int &rank,
                 int *const piv = nullptr, const underlying_type<K> tol = 0, bool update = true)
    {
      /* Even a rank with no vector entries participates in the small dense QR. */
      const std::size_t needed = piv ? 2 * static_cast<std::size_t>(mu) : (id == HPDDM_QR_CHOLQR ? 0 : static_cast<std::size_t>(mu) * mu + (d ? n : 0));
      if (needed > static_cast<std::size_t>(n) * mu) {
        qrWork.resize(needed);
        work = qrWork.data();
      }
      if (piv) IterativeMethod::RRQR<excluded>(id, n, mu, q, r, tol, rank, piv, d, work, comm);
      else rank = IterativeMethod::QR<excluded>(id, n, mu, q, r, mu, d, work, comm, update);
      return 0;
    }
    int permute(const bool forward, const int n, const int mu, K *const x, int *const piv, K *) const
    {
      if (n) Lapack<K>::lapmt(forward ? &i_1 : &i_0, &n, &mu, x, &n, piv);
      return 0;
    }
    int isZero(const int n, const K *const x, const MPI_Comm &comm, bool &zero) const
    {
      zero = IterativeMethod::isZero(x, n, comm);
      return 0;
    }
    int axpby(const int n, const K alpha, const K *const x, const K beta, K *const y) const
    {
      Blas<K>::axpby(n, alpha, x, 1, beta, y, 1);
      return 0;
    }
    int normSquared(const int n, const K *const x, underlying_type<K> *const norm, const int mu, const underlying_type<K> *const d) const
    {
      if (excluded || !n) std::fill_n(norm, mu, underlying_type<K>());
      else if (d)
        for (unsigned short nu = 0; nu < mu; ++nu) {
          norm[nu] = underlying_type<K>();
          for (int j = 0; j < n; ++j) norm[nu] += d[j] * HPDDM::norm(x[nu * n + j]);
        }
      else
        for (unsigned short nu = 0; nu < mu; ++nu) norm[nu] = HPDDM::real(Blas<K>::dot(&n, x + nu * n, &i_1, x + nu * n, &i_1));
      return 0;
    }
    int scale(const int n, const K alpha, K *const x) const
    {
      Blas<K>::scal(&n, &alpha, x, &i_1);
      return 0;
    }
    int zero(const int n, K *const x) const
    {
      std::fill_n(x, n, K());
      return 0;
    }
    int clearLocked(int n, int mu, short active, const short *dimensions, K *v) const
    {
      for (int nu = 0; nu < mu; ++nu)
        if (dimensions[nu] != active) HPDDM_CALL(zero(n, v + static_cast<std::size_t>(nu) * n));
      return 0;
    }
    int normalize(int n, int mu, const K *norms, short active, const short *dimensions, K *v, bool = false) const
    {
      for (int nu = 0; nu < mu; ++nu) {
        K *const column = v + static_cast<std::size_t>(nu) * n;
        if ((dimensions && dimensions[nu] != active) || norms[nu] == K()) HPDDM_CALL(zero(n, column));
        else HPDDM_CALL(scale(n, K(1) / norms[nu], column));
      }
      return 0;
    }
    int orthogonalization(const char id, const int n, const int k, const int mu, const K *const B, K *const v, K *const H, const underlying_type<K> *const d,
                          K *const work, const MPI_Comm &comm) const
    {
      IterativeMethod::orthogonalization<excluded>(id, n, k, mu, B, v, H, d, work, comm);
      return 0;
    }
    int arnoldi(const char id, const unsigned short m, K *const *const H, K *const *const v, K *const s, underlying_type<K> *const sn, const int n, const int i,
                const int mu, const underlying_type<K> *const d, K *const work, const MPI_Comm &comm, const short *const hasConverged = nullptr) const
    {
      return IterativeMethod::Arnoldi<excluded>(id, m, H, v, s, sn, n, i, mu, d, work, comm, *this, hasConverged);
    }
    int updateSolution(const Operator &A, const char variant, const int n, K *const x, const int ldh, K *const *const H, K *const s, K *const *const v,
                       const short *const hasConverged, const int mu, K *const work) const
    {
      if (!excluded) IterativeMethod::computeMin(H, s, hasConverged, mu, -1, 0, ldh);
      return IterativeMethod::addSol<excluded>(A, variant, n, x, ldh, s, v, hasConverged, mu, work, *this);
    }
  };
  template <class K, class Operations>
  static int blockResidual(const int n, const int mu, const int enlargement, const K *const z, const underlying_type<K> *const d, K *const work,
                           underlying_type<K> *const squared, K *const out, Operations &ops)
  {
    if (enlargement <= 1) {
      HPDDM_CALL(ops.normSquared(n, z, squared, mu, d));
      for (int nu = 0; nu < mu; ++nu) out[nu] = squared[nu];
    } else {
      HPDDM_CALL(ops.copy(n, z, work));
      for (int nu = 1; nu < enlargement; ++nu) HPDDM_CALL(ops.axpby(n, K(1), z + nu * n, K(1), work));
      HPDDM_CALL(ops.normSquared(n, work, squared, 1, d));
      out[0] = squared[0];
    }
    return 0;
  }
  /* Function: orthogonalization
         *
         *  Orthogonalizes a block of vectors against a contiguous set of block of vectors.
         *
         * Template Parameters:
         *    excluded       - True if the main processes are excluded from the domain decomposition, false otherwise.
         *    K              - Scalar type.
         *
         * Parameters:
         *    id             - Type of orthogonalization procedure.
         *    n              - Size of the vectors to orthogonalize.
         *    k              - Size of the basis to orthogonalize against.
         *    mu             - Number of vectors in each block.
         *    B              - Pointer to the basis.
         *    v              - Input block of vectors.
         *    H              - Dot products.
         *    comm           - Global MPI communicator. */
  template <bool excluded, class K>
  static void orthogonalization(const char id, const int n, const int k, const int mu, const K *const B, K *const v, K *const H,
                                const underlying_type<K> *const d, K *const work, const MPI_Comm &comm)
  {
    if (excluded || !n) {
      std::fill_n(H, k * mu, K());
      if (id == 1)
        for (unsigned short i = 0; i < k; ++i) ignore(MPI_Allreduce(MPI_IN_PLACE, H + i * mu, mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
      else ignore(MPI_Allreduce(MPI_IN_PLACE, H, k * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    } else {
      if (id == 1) {
        for (unsigned short i = 0; i < k; ++i) {
          if (d)
            for (unsigned short nu = 0; nu < mu; ++nu) {
              H[i * mu + nu] = K();
              for (int j = 0; j < n; ++j) H[i * mu + nu] += d[j] * Wrapper<K>::conj(B[(i * mu + nu) * n + j]) * v[nu * n + j];
            }
          else
            for (unsigned short nu = 0; nu < mu; ++nu) H[i * mu + nu] = Blas<K>::dot(&n, B + (i * mu + nu) * n, &i_1, v + nu * n, &i_1);
          ignore(MPI_Allreduce(MPI_IN_PLACE, H + i * mu, mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
          for (unsigned short nu = 0; nu < mu; ++nu) {
            K alpha = -H[i * mu + nu];
            Blas<K>::axpy(&n, &alpha, B + (i * mu + nu) * n, &i_1, v + nu * n, &i_1);
          }
        }
      } else {
        int      ldb = mu * n;
        K *const pt  = d ? work : v;
        if (d) Wrapper<K>::diag(n, d, v, work, mu);
        for (unsigned short nu = 0; nu < mu; ++nu)
          Blas<K>::gemv(&(Wrapper<K>::transc), &n, &k, &(Wrapper<K>::d_1), B + nu * n, &ldb, pt + nu * n, &i_1, &(Wrapper<K>::d_0), H + nu, &mu);
        ignore(MPI_Allreduce(MPI_IN_PLACE, H, k * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
        for (unsigned short nu = 0; nu < mu; ++nu)
          Blas<K>::gemv("N", &n, &k, &(Wrapper<K>::d_2), B + nu * n, &ldb, H + nu, &mu, &(Wrapper<K>::d_1), v + nu * n, &i_1);
      }
    }
  }
  template <class K, class Operator>
  static K *allocate(const Operator &A, const int n, const int mu, const int k)
  {
    using S                   = std::remove_pointer_t<decltype(A.storage())>;
    const std::uintmax_t rows = (static_cast<std::uintmax_t>(n) * sizeof(K) + sizeof(S) - 1) / sizeof(S);
    if (n < 0 || rows > std::numeric_limits<int>::max()) throw std::bad_array_new_length();
    return reinterpret_cast<K *>(const_cast<Operator &>(A).allocate(static_cast<int>(rows), mu, k));
  }
  template <class K>
  static bool recycleFullRank(const int rank, const int k, const K *const r)
  {
    if (rank != k) return false;
    const underlying_type<K> tol = HPDDM::sqrt(k * std::numeric_limits<underlying_type<K>>::epsilon());
    for (int j = 0; j < k; ++j) {
      const int length = j + 1;
      if (!(HPDDM::abs(r[j * (k + 1)]) > tol * Blas<K>::nrm2(&length, r + j * k, &i_1))) return false;
    }
    return true;
  }
  template <class K, class Operations>
  static int formRecycleImage(const int n, const int rows, const int k, const K *const reflectors, const int ldr, const K *const tau, K *const work,
                              const int lwork, const K *const basis, const int ldb, K *const C, const int ldc, Operations &ops, std::vector<K> &thinQ)
  {
    int info;
    thinQ.assign(static_cast<std::size_t>(rows) * k, K());
    for (int j = 0; j < k; ++j) thinQ[static_cast<std::size_t>(j) * (rows + 1)] = K(1);
    Lapack<K>::mqr("L", "N", &rows, &k, &k, reflectors, &ldr, tau, thinQ.data(), &rows, work, &lwork, &info);
    return ops.blockProduct(n, rows, k, K(1), basis, thinQ.data(), rows, K(0), C, ldb, ldc);
  }
  template <class K, class Operations>
  static int blockOrthogonalization(const char id, const int n, const int k, const int mu, const K *const basis, K *const v, K *const H, const int ldh,
                                    const underlying_type<K> *const d, K *const work, K *const coefficients, const MPI_Comm &comm, Operations &ops)
  {
    const int group = id == HPDDM_ORTHOGONALIZATION_MGS ? mu : k * mu;
    for (int first = 0; first < k * mu; first += group) {
      const K *const q = basis + static_cast<std::size_t>(first) * n;
      HPDDM_CALL(ops.gram(n, group, mu, q, v, coefficients, d, work));
      ignore(MPI_Allreduce(MPI_IN_PLACE, coefficients, group * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
      HPDDM_CALL(ops.blockProduct(n, group, mu, K(-1), q, coefficients, group, K(1), v));
      Wrapper<K>::template omatcopy<'N'>(mu, group, coefficients, group, H + first, ldh);
    }
    return 0;
  }
  /* Function: VR
         *  Computes the inverse of the upper triangular matrix of a QR decomposition using the Cholesky QR method. */
  template <bool excluded, class K>
  static void VR(const int n, const int k, const int mu, const K *const V, K *const R, const int ldr, const underlying_type<K> *const d, K *work,
                 const MPI_Comm &comm)
  {
    K *const  pt  = work != R && ldr != k ? work + k * k * mu : work;
    const int ldv = mu * n;
    if (ldr == k) work = R;
    else if (mu > 1) std::cout << "WARNING -- not implemented" << std::endl;
    if (!excluded && n)
      for (unsigned short nu = 0; nu < mu; ++nu) {
        if (!d)
          Blas<K>::herk("U", "C", &k, &n, &(Wrapper<underlying_type<K>>::d_1), V + nu * n, &ldv, &(Wrapper<underlying_type<K>>::d_0),
                        work + nu * (k * (k + 1)) / 2, &k);
        else {
          if (mu == 1) Wrapper<K>::diag(n, d, V, pt, k);
          else {
            for (unsigned short xi = 0; xi < k; ++xi) Wrapper<K>::diag(n, d, V + nu * n + xi * ldv, pt + xi * n);
          }
          Blas<K>::gemmt("U", &(Wrapper<K>::transc), "N", &k, &n, &(Wrapper<K>::d_1), V + nu * n, &ldv, pt, &n, &(Wrapper<K>::d_0),
                         work + nu * (k * (k + 1)) / 2, &k);
        }
        for (unsigned short xi = 1; xi < k; ++xi)
          std::copy_n(work + nu * (k * (k + 1)) / 2 + xi * k, xi + 1, work + nu * (k * (k + 1)) / 2 + (xi * (xi + 1)) / 2);
      }
    else std::fill_n(work, mu * (k * (k + 1)) / 2, K());
    ignore(MPI_Allreduce(MPI_IN_PLACE, work, mu * (k * (k + 1)) / 2, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    for (unsigned short nu = mu; nu-- > 0;)
      for (unsigned short xi = k; xi > 0; --xi)
        std::copy_backward(work + nu * (k * (k + 1)) / 2 + (xi * (xi - 1)) / 2, work + nu * (k * (k + 1)) / 2 + (xi * (xi + 1)) / 2,
                           R + nu * k * k + xi * ldr - (ldr - xi));
  }
  template <class K>
  static bool isZero(const K *const entries, const int n, const MPI_Comm &comm)
  {
    int nonzero = n > 0 && std::any_of(entries, entries + n, [](const K &y) { return y != K(); });
    ignore(MPI_Allreduce(MPI_IN_PLACE, &nonzero, 1, MPI_INT, MPI_MAX, comm));
    return nonzero == 0;
  }
  template <bool excluded, class K>
  static bool RRQR(const char id, const int n, const int k, K *const Q, K *const R, const underlying_type<K> tol, int &rank, int *const piv,
                   const underlying_type<K> *const d, K *const work, const MPI_Comm &comm)
  {
    if (tol < underlying_type<K>(-0.9)) {
      rank = QR<excluded>(id, n, k, Q, R, k, d, work, comm);
      return false;
    } else {
      VR<excluded>(n, k, 1, Q, R, k, d, work, comm);
      int info;
      Lapack<K>::pstrf("U", &k, R, &k, piv, &rank, &(Wrapper<underlying_type<K>>::d_0), reinterpret_cast<underlying_type<K> *>(work), &info);
      while (rank > 1 && HPDDM::abs(R[(static_cast<std::ptrdiff_t>(rank) - 1) * (k + 1)] / R[0]) <= tol) --rank;
      Lapack<K>::lapmt(&i_1, &n, &k, Q, &n, piv);
      if (!excluded && n) Blas<K>::trsm("R", "U", "N", "N", &n, &rank, &(Wrapper<K>::d_1), R, &k, Q, &n);
      return true;
    }
  }
  template <char T, class K>
  static void diagonal(const char verbosity, const K *const R, const int k, const underlying_type<K> tol = -1.0, const int *const piv = nullptr)
  {
    if (verbosity > 3 && k > 0) {
      constexpr auto method = (T == 3 ? "BCG" : (T == 5 ? "BGCRODR" : (T == 6 ? "BFBCG" : "BGMRES")));
      if (tol < underlying_type<K>(-0.9)) {
        std::cout << method << " diag(R), QR = block residual: ";
        std::cout << *R;
        if (k > 1) {
          if (k > 2) std::cout << "\t...";
          std::cout << "\t" << R[(static_cast<std::ptrdiff_t>(k) - 1) * (k + 1)];
        }
        std::cout << std::endl;
      } else {
        std::cout << method << " diag(R), QR = block residual, with pivoting: ";
        std::cout << *R << " (" << *piv << ")";
        if (k > 1) {
          if (k > 2) std::cout << "\t...";
          std::cout << "\t" << R[(static_cast<std::ptrdiff_t>(k) - 1) * (k + 1)] << " (" << piv[k - 1] << ")";
        }
        std::cout << std::endl;
      }
    }
  }
  /* Function: QR
         *  Computes a QR decomposition of a distributed matrix. */
  template <bool excluded, class K>
  static int QR(const char id, const int n, const int k, K *const Q, K *const R, const int ldr, const underlying_type<K> *const d, K *work,
                const MPI_Comm &comm, bool update = true, const int mu = 1)
  {
    const int ldv  = mu * n;
    int       rank = k;
    if (id == HPDDM_QR_CHOLQR) {
      VR<excluded>(n, k, mu, Q, R, ldr, d, work, comm);
      int info;
      for (unsigned short nu = 0; nu < mu; ++nu) {
        Lapack<K>::potrf("U", &k, R + nu * k * ldr, &ldr, &info);
        if (info > 0) rank = info - 1;
      }
      if (!excluded && n && update)
        for (unsigned short nu = 0; nu < mu; ++nu) Blas<K>::trsm("R", "U", "N", "N", &n, &rank, &(Wrapper<K>::d_1), R + nu * k * ldr, &ldr, Q + nu * n, &ldv);
    } else {
      if (!work) work = R;
      K *const pt = (d || work == R) ? work + k * k * mu : work;
      for (unsigned short xi = 0; xi < rank; ++xi) {
        if (xi > 0) orthogonalization<excluded>(id - 1, n, xi, mu, Q, Q + xi * ldv, work + xi * k * mu, d, pt, comm);
        if (d)
          for (unsigned short nu = 0; nu < mu; ++nu) {
            work[xi * (k + 1) * mu + nu] = K();
            for (int j = 0; j < n; ++j) work[xi * (k + 1) * mu + nu] += d[j] * HPDDM::norm(Q[xi * ldv + nu * n + j]);
          }
        else
          for (unsigned short nu = 0; nu < mu; ++nu) work[xi * (k + 1) * mu + nu] = Blas<K>::dot(&n, Q + xi * ldv + nu * n, &i_1, Q + xi * ldv + nu * n, &i_1);
        ignore(MPI_Allreduce(MPI_IN_PLACE, work + xi * (k + 1) * mu, mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
        for (unsigned short nu = 0; nu < mu; ++nu) {
          work[xi * (k + 1) * mu + nu] = HPDDM::sqrt(work[xi * (k + 1) * mu + nu]);
          if (HPDDM::real(work[xi * (k + 1) * mu + nu]) < underlying_type<K>(HPDDM_EPS)) rank = xi;
        }
        if (rank != xi)
          for (unsigned short nu = 0; nu < mu; ++nu) {
            K alpha = K(1.0) / work[xi * (k + 1) * mu + nu];
            Blas<K>::scal(&n, &alpha, Q + xi * ldv + nu * n, &i_1);
          }
      }
      if (work != R) {
        for (unsigned short nu = 0; nu < mu; ++nu)
          for (unsigned short i = 0; i < rank; ++i)
            for (unsigned short j = 0; j < rank; ++j) R[(nu * k + i) * ldr + j] = work[(i * k + j) * mu + nu];
      }
    }
    return rank;
  }
  template <class K>
  static void ArnoldiRotations(const unsigned short m, K *const *const H, K *const s, underlying_type<K> *const sn, const int i, const int mu,
                               K *const *const save = nullptr, const unsigned short shift = 0, const short *const hasConverged = nullptr)
  {
    if (save) Wrapper<K>::template omatcopy<'T'>(i + 2 - shift, mu, H[i] + shift * mu, mu, save[i - shift], m + 1);
    for (unsigned short k = shift; k < i; ++k) {
      for (unsigned short nu = 0; nu < mu; ++nu) {
        if (hasConverged && hasConverged[nu] != -m) continue;
        K gamma                 = Wrapper<K>::conj(H[k][(m + 1) * nu + k + 1]) * H[i][k * mu + nu] + sn[k * mu + nu] * H[i][(k + 1) * mu + nu];
        H[i][(k + 1) * mu + nu] = -sn[k * mu + nu] * H[i][k * mu + nu] + H[k][(m + 1) * nu + k + 1] * H[i][(k + 1) * mu + nu];
        H[i][k * mu + nu]       = gamma;
      }
    }
    for (unsigned short nu = 0; nu < mu; ++nu) {
      if (hasConverged && hasConverged[nu] != -m) continue;
      const int          tmp      = 2;
      underlying_type<K> delta    = Blas<K>::nrm2(&tmp, H[i] + i * mu + nu, &mu);
      const bool         inactive = delta == underlying_type<K>() && s[i * mu + nu] == K();
      sn[i * mu + nu]             = inactive ? underlying_type<K>() : HPDDM::real(H[i][(i + 1) * mu + nu]) / delta;
      H[i][(i + 1) * mu + nu]     = inactive ? K(1.0) : H[i][i * mu + nu] / delta;
      H[i][i * mu + nu]           = delta;
      s[(i + 1) * mu + nu]        = -sn[i * mu + nu] * s[i * mu + nu];
      s[i * mu + nu] *= Wrapper<K>::conj(H[i][(i + 1) * mu + nu]);
    }
    if (mu > 1) Wrapper<K>::template imatcopy<'T'>(i + 2, mu, H[i], mu, m + 1);
  }
  template <bool excluded, class K, class Operations>
  static int Arnoldi(const char id, const unsigned short m, K *const *const H, K *const *const v, K *const s, underlying_type<K> *const sn, const int n,
                     const int i, const int mu, const underlying_type<K> *const d, K *const work, const MPI_Comm &comm, Operations &ops,
                     const short *const hasConverged = nullptr, K *const *const save = nullptr, const unsigned short shift = 0)
  {
    if (hasConverged) HPDDM_CALL(ops.clearLocked(n, mu, -m, hasConverged, v[i + 1]));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
    PetscCall(PetscLogEventBegin(KSP_Orthogonalization, nullptr, nullptr, nullptr, nullptr));
#endif
    HPDDM_CALL(ops.orthogonalization(id & 3, n, i + 1 - shift, mu, v[shift], v[i + 1], H[i] + shift * mu, d, work, comm));
    HPDDM_CALL(ops.normSquared(n, v[i + 1], sn + i * mu, mu, d));
    ignore(MPI_Allreduce(MPI_IN_PLACE, sn + i * mu, mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
    K *const norms = H[i] + (i + 1) * mu;
    for (unsigned short nu = 0; nu < mu; ++nu) norms[nu] = hasConverged && hasConverged[nu] != -m ? K() : K(HPDDM::sqrt(sn[i * mu + nu]));
    if (!excluded && i < m - 1) HPDDM_CALL(ops.normalize(n, mu, norms, -m, hasConverged, v[i + 1]));
    ArnoldiRotations<K>(m, H, s, sn, i, mu, save, shift, hasConverged);
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
    PetscCall(PetscLogEventEnd(KSP_Orthogonalization, nullptr, nullptr, nullptr, nullptr));
#endif
    return 0;
  }
  /* Function: BlockArnoldi
         *  Computes one iteration of the Block Arnoldi method for generating one basis vector of a block Krylov space. */
  template <class K, class Operations>
  static int BlockArnoldi(const char id, const unsigned short m, K *const *const H, K *const *const v, K *const tau, K *const s, const int lwork, const int n,
                          const int i, const int mu, const underlying_type<K> *const d, K *const vectors, K *const work, const MPI_Comm &comm, Operations &ops,
                          bool &breakdown, K *const *const save = nullptr, const unsigned short shift = 0)
  {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
    PetscCall(PetscLogEventBegin(KSP_Orthogonalization, nullptr, nullptr, nullptr, nullptr));
#endif
    int ldh = (m + 1) * mu;
    HPDDM_CALL(blockOrthogonalization(id & 3, n, i + 1 - shift, mu, v[shift], v[i + 1], H[i] + shift * mu, ldh, d, vectors, work, comm, ops));
    int rank, info;
    HPDDM_CALL(ops.factorQR((id >> 2) & 7, n, mu, v[i + 1], work, d, vectors, comm, rank, nullptr, 0, save || i + 1 < m));
    bool happy = false;
    if (!rank) HPDDM_CALL(ops.isZero(n * mu, v[i + 1], comm, happy));
    breakdown = rank != mu && !happy;
    if (!breakdown) {
      for (int nu = 0; nu < mu; ++nu) {
        K *const column = H[i] + (i + 1) * mu + nu * ldh;
        if (happy) std::fill_n(column, nu + 1, K());
        else std::copy_n(work + nu * mu, nu + 1, column);
      }
      for (unsigned short nu = 0; nu < mu; ++nu) std::fill(H[i] + (i + 1) * mu + nu * ldh + nu + 1, H[i] + (nu + 1) * ldh, K());
      if (save)
        for (unsigned short nu = 0; nu < mu; ++nu) std::copy_n(H[i] + shift * mu + nu * ldh, (i + 1 - shift) * mu + nu + 1, save[i - shift] + nu * ldh);
      const int N = 2 * mu;
      for (unsigned short k = shift; k < i; ++k)
        Lapack<K>::mqr("L", &(Wrapper<K>::transc), &N, &mu, &N, H[k] + k * mu, &ldh, tau + k * N, H[i] + k * mu, &ldh, work, &lwork, &info);
      Lapack<K>::geqrf(&N, &mu, H[i] + i * mu, &ldh, tau + i * N, work, &lwork, &info);
      if (happy)
        for (unsigned short nu = 0; nu < mu; ++nu)
          if (H[i][i * mu + nu * (ldh + 1)] == K()) breakdown = true;
      if (!breakdown) Lapack<K>::mqr("L", &(Wrapper<K>::transc), &N, &mu, &N, H[i] + i * mu, &ldh, tau + i * N, s + i * mu, &ldh, work, &lwork, &info);
    }
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
    PetscCall(PetscLogEventEnd(KSP_Orthogonalization, nullptr, nullptr, nullptr, nullptr));
#endif
    return 0;
  }
  template <class K, class Find, class Operations>
  static int equilibrate(int n, K *sb, K *sx, Find find, unsigned int *local, unsigned short k, int rank, int div, const MPI_Comm &comm, Operations &ops)
  {
    unsigned int *const global    = local + k;
    unsigned short      j         = 0;
    for (unsigned int *pt = std::find(global, global + k, 0U); pt != global + k; pt = std::find(global, global + k, 0U), ++j) {
      if ((rank < k * div && (rank % div) == j) || (rank >= k * div && (j + (k - 1) * div == rank))) {
        while (pt != global + k) {
          unsigned int *swap = local;
          for (unsigned short nu = 0; nu < k; ++nu, ++swap) {
            if (*swap > 1 || (*swap == 1 && global[nu] > 1)) break;
          }
          if (swap != local + k) {
            const std::ptrdiff_t from = std::distance(local, swap) * n, to = std::distance(global, pt) * n;
            int        row;
            HPDDM_CALL(find(n, sb + from, row));
            if (row < n) {
              HPDDM_CALL(ops.copy(1, sb + from + row, sb + to + row));
              HPDDM_CALL(ops.copy(1, sx + from + row, sx + to + row));
              HPDDM_CALL(ops.zero(1, sb + from + row));
              HPDDM_CALL(ops.zero(1, sx + from + row));
              --*swap;
              --global[std::distance(local, swap)];
              ++local[std::distance(global, pt)];
              ++global[std::distance(global, pt)];
            }
          }
          unsigned int *next = std::find(global, global + k, 0U);
          if (next != pt) pt = next;
          else pt = global + k;
        }
      }
      ignore(MPI_Allreduce(local, global, k, MPI_UNSIGNED, MPI_SUM, comm));
    }
    return 0;
  }
  template <bool, class Operator, class K, std::enable_if_t<hpddm_method_id<Operator>::value != 0> * = nullptr>
  static void preprocess(const Operator &, const K *const, K *&, K *const, K *&, const int &, unsigned short &, const MPI_Comm &);
  template <bool excluded, class Operator, class K, std::enable_if_t<hpddm_method_id<Operator>::value == 0> * = nullptr>
  static void preprocess(const Operator &A, const K *const b, K *&sb, K *const x, K *&sx, const int &mu, unsigned short &k, const MPI_Comm &comm)
  {
    static_assert(!excluded, "Not implemented");
    KrylovOperations<excluded, Operator, K> ops;
    ignore(splitRHS(A.getDof(), b, sb, x, sx, mu, k, comm, ops));
    checkEnlargedMethod(A, k);
  }
  template <class Operator>
  static void checkEnlargedMethod(const Operator &A, const unsigned short &k)
  {
#if !HPDDM_PETSC
    const std::string prefix = A.prefix();
    Option           &opt    = *Option::get();
    if (k <= 1) opt.remove(prefix + "enlarge_krylov_subspace");
    else {
      opt[prefix + "enlarge_krylov_subspace"] = k;
      if (!opt.any_of(prefix + "krylov_method",
                      {HPDDM_KRYLOV_METHOD_BGMRES, HPDDM_KRYLOV_METHOD_BCG, HPDDM_KRYLOV_METHOD_BGCRODR, HPDDM_KRYLOV_METHOD_BFBCG})) {
        opt[prefix + "krylov_method"] = HPDDM_KRYLOV_METHOD_BGMRES;
        if (opt.val<char>(prefix + "verbosity", 0))
          std::cout << "WARNING -- block iterative methods should be used when enlarging Krylov subspaces, now switching to BGMRES" << std::endl;
      }
    }
#else
    ignore(A, k);
#endif
  }
  template <bool excluded, class Operator, class K>
  static void postprocess(const Operator &A, const K *const b, K *&sb, K *const x, K *&sx, unsigned short &k)
  {
    if (sb != b) KrylovOperations<excluded, Operator, K>::sumColumns(A.getDof(), k, sx, x);
  }
#if !HPDDM_PETSC
  template <class Operator = void, class K = double>
  static void printResidual(const Operator &A, const K *const b, const K *const x, const unsigned short mu, const unsigned short norm, const MPI_Comm &comm)
  {
    if (!mu) return;
    HPDDM::underlying_type<K> *storage = new HPDDM::underlying_type<K>[2 * static_cast<std::size_t>(mu)];
    computeResidual(A, b, x, storage, mu, norm);
    if (!hpddm_method_id<Operator>::value) {
      if (norm == HPDDM_COMPUTE_RESIDUAL_L2 || norm == HPDDM_COMPUTE_RESIDUAL_L1) {
        MPI_Allreduce(MPI_IN_PLACE, storage, 2 * mu, Wrapper<K>::mpi_underlying_type(), MPI_SUM, comm);
        if (norm == HPDDM_COMPUTE_RESIDUAL_L2) std::for_each(storage, storage + 2 * mu, [](underlying_type<K> &b) { b = std::sqrt(b); });
      } else MPI_Allreduce(MPI_IN_PLACE, storage, 2 * mu, Wrapper<K>::mpi_underlying_type(), MPI_MAX, comm);
    }
    int rank;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) {
      std::string header = "Final residual";
      if (mu > 1) header = header + "s";
      const std::string prefix = A.prefix();
      if (prefix.size() > 0) header = header + " (" + prefix + ")";
      header = header + ": ";
      std::cout << header << storage[1] << " / " << storage[0];
      if (mu > 1) std::cout << " (rhs #1)\n";
      else std::cout << "\n";
      for (unsigned short nu = 1; nu < mu; ++nu)
        std::cout << std::string(header.size(), ' ') << storage[2 * static_cast<std::ptrdiff_t>(nu) + 1] << " / "
                  << storage[2 * static_cast<std::ptrdiff_t>(nu)] << " (rhs #" << (nu + 1) << ")\n";
    }
    delete[] storage;
  }
  template <class Operator, class K, std::enable_if_t<hpddm_method_id<Operator>::value != 0> * = nullptr>
  static void computeResidual(const Operator &A, const K *const b, const K *const x, underlying_type<K> *const storage, const unsigned short mu,
                              const unsigned short norm)
  {
    A.computeResidual(x, b, storage, mu, norm);
  }
  template <class Operator, class K, std::enable_if_t<hpddm_method_id<Operator>::value == 0> * = nullptr>
  static void computeResidual(const Operator &A, const K *const b, const K *const x, underlying_type<K> *const storage, const unsigned short mu,
                              const unsigned short norm)
  {
    const int n   = A.getDof();
    int       dim = mu * n;
    K        *tmp = new K[static_cast<std::size_t>(mu) * n];
    A.GMV(x, tmp, mu);
    Blas<K>::axpy(&dim, &(Wrapper<K>::d_2), b, &i_1, tmp, &i_1);
    std::fill_n(storage, 2 * mu, underlying_type<K>());
    if (norm == HPDDM_COMPUTE_RESIDUAL_L1) {
      for (int i = 0; i < n; ++i) {
        for (unsigned short nu = 0; nu < mu; ++nu) {
          storage[2 * static_cast<std::ptrdiff_t>(nu) + 1] += std::abs(tmp[nu * n + i]);
          if (std::abs(b[nu * n + i]) > HPDDM_EPS * HPDDM_PEN)
            storage[2 * static_cast<std::ptrdiff_t>(nu)] += std::abs(b[nu * n + i] / underlying_type<K>(HPDDM_PEN));
          else storage[2 * static_cast<std::ptrdiff_t>(nu)] += std::abs(b[nu * n + i]);
        }
      }
    } else if (norm == HPDDM_COMPUTE_RESIDUAL_LINFTY) {
      for (int i = 0; i < n; ++i) {
        for (unsigned short nu = 0; nu < mu; ++nu) {
          storage[2 * static_cast<std::ptrdiff_t>(nu) + 1] = std::max(std::abs(tmp[nu * n + i]), storage[2 * static_cast<std::ptrdiff_t>(nu) + 1]);
          if (std::abs(b[nu * n + i]) > HPDDM_EPS * HPDDM_PEN)
            storage[2 * static_cast<std::ptrdiff_t>(nu)] = std::max(std::abs(b[nu * n + i] / underlying_type<K>(HPDDM_PEN)),
                                                                    storage[2 * static_cast<std::ptrdiff_t>(nu)]);
          else storage[2 * static_cast<std::ptrdiff_t>(nu)] = std::max(std::abs(b[nu * n + i]), storage[2 * static_cast<std::ptrdiff_t>(nu)]);
        }
      }
    } else {
      for (int i = 0; i < n; ++i) {
        for (unsigned short nu = 0; nu < mu; ++nu) {
          storage[2 * static_cast<std::ptrdiff_t>(nu) + 1] += std::norm(tmp[nu * n + i]);
          if (std::abs(b[nu * n + i]) > HPDDM_EPS * HPDDM_PEN)
            storage[2 * static_cast<std::ptrdiff_t>(nu)] += std::norm(b[nu * n + i] / underlying_type<K>(HPDDM_PEN));
          else storage[2 * static_cast<std::ptrdiff_t>(nu)] += std::norm(b[nu * n + i]);
        }
      }
    }
    delete[] tmp;
  }
#endif
public:
  template <class K, class Operations>
  static int splitRHS(int n, const K *b, K *&sb, K *x, K *&sx, int mu, unsigned short &k, const MPI_Comm &comm, Operations &ops)
  {
    sb = const_cast<K *>(b);
    sx = x;
    int size;
    MPI_Comm_size(comm, &size);
    k = mu == 1 ? std::min<int>(k, size) : 1;
    if (k < 2) {
      k = 1;
      return 0;
    }
    int rank;
    MPI_Comm_rank(comm, &rank);
    std::vector<unsigned int> counts(2 * k);
    unsigned int              available;
    HPDDM_CALL(ops.nonzeros(n, b, k + 1U, available));
    const auto count = [&]() {
      const int j = std::min<int>(k - 1, rank / (size / k));
      std::fill_n(counts.data(), k, 0U);
      counts[j] = std::min(available, k + 1U);
      ignore(MPI_Allreduce(counts.data(), counts.data() + k, k, MPI_UNSIGNED, MPI_SUM, comm));
      return j;
    };
    int          j     = count();
    unsigned int total = 0;
    for (unsigned short i = 0; i < k && total < k; ++i) total += counts[k + i];
    if (total < k) {
      k = std::max(1U, total);
      if (k == 1) return 0;
      j = count();
    }
    HPDDM_CALL(ops.splitStorage(static_cast<std::size_t>(k) * n, sb, sx));
    HPDDM_CALL(ops.copy(n, b, sb + static_cast<std::size_t>(j) * n));
    HPDDM_CALL(ops.copy(n, x, sx + static_cast<std::size_t>(j) * n));
    const auto first = [&](int len, const K *col, int &i) { return ops.firstNonzero(len, col, i); };
    return equilibrate(n, sb, sx, first, counts.data(), k, rank, size / k, comm, ops);
  }
  template <class K>
  static void orthogonalization(const char id, const int n, const int k, const K *const B, K *const v)
  {
    K *H = new K[k];
    orthogonalization<false>(id, n, k, 1, B, v, H, static_cast<underlying_type<K> *>(nullptr), static_cast<K *>(nullptr), MPI_COMM_SELF);
    delete[] H;
  }
  /* Function: GMRES
         *
         *  Implements the GMRES.
         *
         * Template Parameters:
         *    excluded       - True if the main processes are excluded from the domain decomposition, false otherwise.
         *    K              - Scalar type.
         *
         * Parameters:
         *    A              - Global operator.
         *    b              - Right-hand side(s).
         *    x              - Solution vector(s).
         *    mu             - Number of right-hand sides.
         *    comm           - Global MPI communicator. */
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int GMRES(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops = {});
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int BGMRES(const Operator &, const K *const, K *const, const int &, const MPI_Comm &, Operations && = {});
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int GCRODR(const Operator &, const K *const, K *const, const int &, const MPI_Comm &, Operations && = {});
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int BGCRODR(const Operator &, const K *const, K *const, const int &, const MPI_Comm &, Operations && = {}, bool = true, unsigned short = 0);
  /* Function: CG
         *
         *  Implements the CG method.
         *
         * Template Parameters:
         *    excluded       - True if the main processes are excluded from the domain decomposition, false otherwise.
         *    K              - Scalar type.
         *
         * Parameters:
         *    A              - Global operator.
         *    b              - Right-hand side.
         *    x              - Solution vector.
         *    comm           - Global MPI communicator. */
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int CG(const Operator &A, const K *const b, K *const x, const int &, const MPI_Comm &comm, Operations &&ops = {});
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int BCG(const Operator &, const K *const, K *const, const int &, const MPI_Comm &, Operations &&ops = {});
  template <bool excluded, class Operator, class K, class Operations = KrylovOperations<excluded, Operator, K>>
  static int BFBCG(const Operator &, const K *const, K *const, const int &, const MPI_Comm &, Operations &&ops = {});
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  template <bool excluded, class Operator, class K>
  static int Richardson(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &)
  {
    K              factor;
    unsigned short it;
    {
      underlying_type<K> d;
      options<7>(A, &d, nullptr, &it, nullptr);
      factor = d;
    }
    const int      n        = excluded ? 0 : mu * A.getDof();
    K             *work     = new K[2 * static_cast<std::size_t>(n)];
    K             *r        = work + n;
    bool           allocate = A.template start<excluded>(b, x, mu);
    unsigned short j        = 1;
    while (j++ <= it) {
      if (!excluded) HPDDM_CALL(A.GMV(x, r, mu));
      Blas<K>::axpby(n, 1.0, b, 1, -1.0, r, 1);
      HPDDM_CALL(A.template apply<excluded>(r, work, mu));
      Blas<K>::axpy(&n, &factor, work, &i_1, x, &i_1);
    }
    delete[] work;
    A.end(allocate);
    return it;
  }
#endif
  /* Function: PCG
         *
         *  Implements the projected CG method.
         *
         * Template Parameters:
         *    excluded       - True if the main processes are excluded from the domain decomposition, false otherwise.
         *    K              - Scalar type.
         *
         * Parameters:
         *    A              - Global operator.
         *    b              - Right-hand side.
         *    x              - Solution vector.
         *    comm           - Global MPI communicator. */
  template <bool excluded = false, class Operator, class K>
  static int PCG(const Operator &A, const K *const b, K *const x, const MPI_Comm &comm);
#if !HPDDM_PETSC || defined(PETSC_PCHPDDM_MAXLEVELS)
  template <bool excluded = false, class Operator = void, class K = double, std::enable_if_t<!is_substructuring_method<Operator>::value> * = nullptr>
  static
  #if !defined(PETSC_PCHPDDM_MAXLEVELS)
    int
  #else
    PetscErrorCode
  #endif
    solve(const Operator &A, const K *const b, K *const x, const int &mu
  #if HPDDM_MPI
          ,
          const MPI_Comm &comm){
  #else
    )
  {
    int comm = 0;
  #endif
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
      PetscFunctionBeginUser;
  #endif
  std::ios_base::fmtflags ff(std::cout.flags());
  std::cout << std::scientific;
  #if !defined(PETSC_PCHPDDM_MAXLEVELS)
  const std::string prefix = A.prefix();
  Option           &opt    = *Option::get();
    #if HPDDM_MIXED_PRECISION
  opt[prefix + "variant"] = HPDDM_VARIANT_FLEXIBLE;
    #endif
  unsigned short k      = opt.val<unsigned short>(prefix + "enlarge_krylov_subspace", 0);
  const char     method = opt.val<char>(prefix + "krylov_method");
  #else
  KSP_HPDDM *const      data        = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data);
  const char            method      = data->cntl[0];
  unsigned short *const enlargement = method == HPDDM_KRYLOV_METHOD_BFBCG
                                      ? data->scntl
                                      : (method == HPDDM_KRYLOV_METHOD_BGMRES || method == HPDDM_KRYLOV_METHOD_BGCRODR ? data->scntl + 1 : nullptr);
  const unsigned short  requested   = enlargement ? *enlargement : 0;
  unsigned short        k           = requested;
  #endif
  K *sx = nullptr;
  K *sb = nullptr;
  if (k) preprocess<excluded>(A, b, sb, x, sx, mu, k, comm);
  else {
    sx = x;
    sb = const_cast<K *>(b);
    k  = 1;
  }
  std::unique_ptr<K[]> sbStorage(sb != b ? sb : nullptr);
  std::unique_ptr<K[]> sxStorage(sx != x ? sx : nullptr);
  int                  it;
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
  /* Preprocessing can reduce the requested enlargement, in particular when the input is already a block. */
  if (enlargement) *enlargement = k;
  #endif
  switch (method) {
  case HPDDM_KRYLOV_METHOD_NONE: {
    const bool allocate = A.template start<excluded>(sb, sx, k * mu);
    K         *work     = (hpddm_method_id<Operator>::value ? new K[k * mu * A.getDof()] : nullptr);
    it                  = A.template apply<excluded>(sb, sx, k * mu, work);
    delete[] work;
    A.end(allocate);
    HPDDM_IT(it, A) = 1;
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
    if (it) {
      A.ksp_->its    = 0;
      A.ksp_->reason = KSP_DIVERGED_PC_FAILED;
    } else A.ksp_->reason = KSP_CONVERGED_ITS;
  #endif
    break;
  }
  #if !defined(PETSC_PCHPDDM_MAXLEVELS)
  case HPDDM_KRYLOV_METHOD_RICHARDSON:
    it = Richardson<excluded>(A, sb, sx, k * mu, comm);
    break;
  #endif
  case HPDDM_KRYLOV_METHOD_BFBCG:
    it = BFBCG<excluded>(A, sb, sx, k * mu, comm);
    break;
  case HPDDM_KRYLOV_METHOD_BGCRODR:
    it = BGCRODR<excluded>(A, sb, sx, k * mu, comm);
    break;
  case HPDDM_KRYLOV_METHOD_GCRODR:
    it = GCRODR<excluded>(A, sb, sx, k * mu, comm);
    break;
  case HPDDM_KRYLOV_METHOD_BCG:
    it = BCG<excluded>(A, sb, sx, k * mu, comm);
    break;
  case HPDDM_KRYLOV_METHOD_CG:
    it = CG<excluded>(A, sb, sx, k * mu, comm);
    break;
  case HPDDM_KRYLOV_METHOD_BGMRES:
    it = BGMRES<excluded>(A, sb, sx, k * mu, comm);
    break;
  default:
    it = GMRES<excluded>(A, sb, sx, k * mu, comm);
  }
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
  if (enlargement) *enlargement = requested;
  #endif
  HPDDM_CALL(it);
  if (HPDDM_IT(it, A) >= 0) {
    postprocess<excluded>(A, b, sb, x, sx, k);
  #if !HPDDM_PETSC
    k = opt.val<unsigned short>(prefix + "compute_residual", 10);
    if (!excluded && k != 10) printResidual(A, b, x, mu, k, comm);
  #endif
  }
  std::cout.flags(ff);
  #if defined(PETSC_PCHPDDM_MAXLEVELS)
  PetscFunctionReturn(PETSC_SUCCESS);
  #else
    return it;
  #endif
}
#endif
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
template <bool excluded = false, class Operator = void, class K = double, std::enable_if_t<is_substructuring_method<Operator>::value> * = nullptr>
static int solve(const Operator &A, const K *const b, K *const x, const int &, const MPI_Comm &comm)
{
  std::ios_base::fmtflags ff(std::cout.flags());
  std::cout << std::scientific;
  int it = PCG<excluded>(A, b, x, comm);
  #if !HPDDM_PETSC
  unsigned short k = Option::get()->val<unsigned short>(A.prefix() + "compute_residual", 10);
  if (!excluded && k == HPDDM_COMPUTE_RESIDUAL_L2) printResidual(A, b, x, 1, HPDDM_COMPUTE_RESIDUAL_L2, comm);
  #endif
  std::cout.flags(ff);
  return it;
}
#endif
}; // namespace HPDDM
} // namespace HPDDM
