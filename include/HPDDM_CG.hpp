/*
   This file is part of HPDDM.

   Author(s): Pierre Jolivet <pierre@joliv.et>
        Date: 2015-12-21

   Copyright (C) 2015      Eidgenössische Technische Hochschule Zürich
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

#include "HPDDM_iterative.hpp"

namespace HPDDM
{
template <bool excluded, class Operator, class K>
inline int IterativeMethod::CG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm)
{
  if (mu <= 0) return 0;
  if (mu > std::numeric_limits<unsigned short>::max()) return -1;
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol;
  unsigned short     it;
  char               id[2];
  {
    const std::string prefix = A.prefix();
    const Option     &opt    = *Option::get();
    if ((hpddm_method_id<Operator>::value == 1 || hpddm_method_id<Operator>::value == 4) &&
        (!opt.any_of(prefix + "schwarz_method", {HPDDM_SCHWARZ_METHOD_SORAS, HPDDM_SCHWARZ_METHOD_ASM, HPDDM_SCHWARZ_METHOD_NONE}) ||
         opt.any_of(prefix + "schwarz_coarse_correction", {HPDDM_SCHWARZ_COARSE_CORRECTION_DEFLATED})))
      return GMRES<excluded>(A, b, x, mu, comm);
    options<2>(A, &tol, nullptr, &it, id);
  }
#else
  char *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int           n   = excluded ? 0 : A.getDof();
  const int           dim = n * mu;
  underlying_type<K> *res;
  K                  *trash;
  allocate(res, trash, n, id[1] == HPDDM_VARIANT_FLEXIBLE ? 1 : 0, HPDDM_MAX_IT(it, A), mu);
  std::unique_ptr<underlying_type<K>[]> resStorage(res);
  std::unique_ptr<K[]>                  trashStorage(Wrapper<K>::is_complex ? trash : nullptr);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  std::unique_ptr<PetscReal[]> residual(new PetscReal[mu]);
  const PetscBool             *locked           = nullptr;
  const bool                   unpreconditioned = A.ksp_->normtype == KSP_NORM_UNPRECONDITIONED;
#else
  std::unique_ptr<short[]> convergenceStorage(new short[mu]);
  short *const             hasConverged = convergenceStorage.get();
  std::fill(hasConverged, hasConverged + mu, -HPDDM_MAX_IT(it, A));
#endif
  underlying_type<K> *const       dir      = res + mu;
  K *const                        z        = trash + dim;
  K *const                        r        = z + dim;
  K *const                        p        = r + dim;
  const underlying_type<K> *const d        = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate = A.template start<excluded>(b, x, mu);
  std::copy_n(b, dim, r);
  if (!HPDDM_GUESS_ZERO(A)) {
    if (!excluded) HPDDM_CALL(A.GMV(x, z, mu));
    Blas<K>::axpy(&dim, &(Wrapper<K>::d_2), z, &i_1, r, &i_1);
  }
  HPDDM_CALL(A.template apply<excluded>(r, p, mu, z));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> *const norm = dir + mu;
  const K                  *rhs  = b;
  if (!unpreconditioned) {
    if (HPDDM_GUESS_ZERO(A)) rhs = p;
    else {
      PetscCall(A.template apply<excluded>(b, z, mu, trash));
      rhs = z;
    }
  }
  Wrapper<K>::diag(n, d, rhs, trash, mu);
  for (unsigned short nu = 0; nu < mu; ++nu) norm[nu] = HPDDM::real(Blas<K>::dot(&n, rhs + n * nu, &i_1, trash + n * nu, &i_1));
#endif
  Wrapper<K>::diag(n, d, p, trash, mu);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  if (unpreconditioned) {
    Wrapper<K>::diag(n, d, r, z, mu);
    for (unsigned short nu = 0; nu < mu; ++nu) dir[nu] = HPDDM::real(Blas<K>::dot(&n, r + n * nu, &i_1, z + n * nu, &i_1));
  } else
#endif
    for (unsigned short nu = 0; nu < mu; ++nu) dir[nu] = HPDDM::real(Blas<K>::dot(&n, trash + n * nu, &i_1, p + n * nu, &i_1));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  ignore(MPI_Allreduce(MPI_IN_PLACE, dir, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
  std::for_each(norm, norm + mu, [](underlying_type<K> &y) { y = HPDDM::sqrt(y); });
#else
  ignore(MPI_Allreduce(MPI_IN_PLACE, dir, mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
#endif
  std::transform(dir, dir + mu, res, [](const underlying_type<K> &d) { return HPDDM::sqrt(d); });
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(res[nu]);
  A.ksp_->its = 0;
  PetscCall(initializeConvergence(A.ksp_, mu, norm, residual.get()));
  PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, 0, residual.get(), &locked));
  for (unsigned short nu = 0; nu < mu; ++nu)
    if (locked[nu]) {
      std::fill_n(r + nu * n, n, K());
      std::fill_n(p + nu * n, n, K());
      std::fill_n(trash + nu * n, n, K());
    }
#endif
  int i = 0;
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  if (!A.ksp_->reason) {
#else
  if (std::find_if(dir, dir + mu, [](const underlying_type<K> &v) {
        return v < static_cast<underlying_type<K>>(std::pow(std::numeric_limits<underlying_type<K>>::epsilon(), 2));
      }) == dir + mu) {
#endif
    while (i < HPDDM_MAX_IT(it, A)) {
      for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        if (locked[nu]) dir[nu] = underlying_type<K>();
        else
#endif
          dir[nu] = HPDDM::real(Blas<K>::dot(&n, r + n * nu, &i_1, trash + n * nu, &i_1));
      }
      if (!excluded) HPDDM_CALL(A.GMV(p, z, mu));
      if (id[1] != HPDDM_VARIANT_FLEXIBLE) Wrapper<K>::diag(n, d, p, trash, mu);
      for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        if (locked[nu]) dir[mu + nu] = underlying_type<K>();
        else
#endif
          dir[mu + nu] = HPDDM::real(Blas<K>::dot(&n, z + n * nu, &i_1, trash + n * nu, &i_1));
      }
      ignore(MPI_Allreduce(MPI_IN_PLACE, dir, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      if (id[1] == HPDDM_VARIANT_FLEXIBLE) {
        std::copy_n(p, dim, p + (i + 1) * dim);
        std::copy_n(dir + mu, mu, dir + (HPDDM_MAX_IT(it, A) + i + 2) * mu);
        std::copy_n(z, dim, p + (HPDDM_MAX_IT(it, A) + i + 1) * dim);
      }
      ++i;
      for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        if (!locked[nu]) {
#else
        if (hasConverged[nu] == -HPDDM_MAX_IT(it, A)) {
#endif
          trash[nu] = dir[nu] / dir[mu + nu];
          Blas<K>::axpy(&n, trash + nu, p + n * nu, &i_1, x + n * nu, &i_1);
          trash[nu] = -trash[nu];
          Blas<K>::axpy(&n, trash + nu, z + n * nu, &i_1, r + n * nu, &i_1);
        }
      }
      HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
      Wrapper<K>::diag(n, d, z, trash, mu);
      for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        if (locked[nu]) {
          dir[nu] = dir[mu + nu] = underlying_type<K>();
          std::fill_n(z + nu * n, n, K());
          std::fill_n(trash + nu * n, n, K());
          continue;
        }
#endif
        if (id[1] != HPDDM_VARIANT_FLEXIBLE) dir[mu + nu] = HPDDM::real(Blas<K>::dot(&n, r + n * nu, &i_1, trash + n * nu, &i_1)) / dir[nu];
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        if (unpreconditioned) {
          if (d) {
            dir[nu] = underlying_type<K>();
            for (int j = 0; j < n; ++j) dir[nu] += d[j] * HPDDM::norm(r[n * nu + j]);
          } else dir[nu] = HPDDM::real(Blas<K>::dot(&n, r + n * nu, &i_1, r + n * nu, &i_1));
        } else
#endif
          dir[nu] = HPDDM::real(Blas<K>::dot(&n, z + n * nu, &i_1, trash + n * nu, &i_1));
      }
      if (id[1] != HPDDM_VARIANT_FLEXIBLE) {
        ignore(MPI_Allreduce(MPI_IN_PLACE, dir, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
        for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
          if (locked[nu]) continue;
#endif
          Blas<K>::axpby(n, 1.0, z + n * nu, 1, dir[mu + nu], p + n * nu, 1);
        }
      } else {
        for (unsigned short k = 0; k < i; ++k)
          for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
            if (locked[nu]) dir[2 * mu + k * mu + nu] = underlying_type<K>();
            else
#endif
              dir[2 * mu + k * mu + nu] = -HPDDM::real(Blas<K>::dot(&n, trash + n * nu, &i_1, p + (HPDDM_MAX_IT(it, A) + k + 1) * dim + n * nu, &i_1)) /
                                          dir[(HPDDM_MAX_IT(it, A) + k + 2) * mu + nu];
          }
        ignore(MPI_Allreduce(MPI_IN_PLACE, dir, (i + 2) * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
        if (!excluded && n) {
          std::copy_n(z, dim, p);
          for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
            if (locked[nu]) continue;
#endif
            for (unsigned short k = 0; k < i; ++k) trash[k] = dir[2 * mu + k * mu + nu];
            Blas<K>::gemv("N", &n, &i, &(Wrapper<K>::d_1), p + dim + n * nu, &dim, trash, &i_1, &(Wrapper<K>::d_1), p + nu * n, &i_1);
          }
        }
        Wrapper<K>::diag(n, d, p, trash, mu);
      }
      std::for_each(dir, dir + mu, [](underlying_type<K> &d) { d = HPDDM::sqrt(d); });
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(dir[nu]);
      A.ksp_->its = i;
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, i, residual.get(), &locked));
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (locked[nu]) {
          std::fill_n(r + nu * n, n, K());
          std::fill_n(p + nu * n, n, K());
          std::fill_n(trash + nu * n, n, K());
        }
      if (A.ksp_->reason) break;
#else
      checkConvergence<2>(id[0], i, i, HPDDM_TOL(tol, A), mu, res, dir, hasConverged, HPDDM_MAX_IT(it, A));
      if (std::find(hasConverged, hasConverged + mu, -HPDDM_MAX_IT(it, A)) == hasConverged + mu) {
        --i;
        break;
      }
#endif
    }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  }
  A.ksp_->its = i;
#else
  } else i = -1;
  ++i;
  convergence<2>(id[0], i, HPDDM_MAX_IT(it, A));
#endif
  A.end(allocate);
  return HPDDM_RET(std::min(static_cast<unsigned short>(i), HPDDM_MAX_IT(it, A)));
}
template <bool excluded, class Operator, class K>
inline int IterativeMethod::BCG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol;
  unsigned short     i, m[2];
  char               id[2];
  {
    const std::string prefix = A.prefix();
    const Option     &opt    = *Option::get();
    if ((hpddm_method_id<Operator>::value == 1 || hpddm_method_id<Operator>::value == 4) &&
        (!opt.any_of(prefix + "schwarz_method", {HPDDM_SCHWARZ_METHOD_SORAS, HPDDM_SCHWARZ_METHOD_ASM, HPDDM_SCHWARZ_METHOD_NONE}) ||
         opt.any_of(prefix + "schwarz_coarse_correction", {HPDDM_SCHWARZ_COARSE_CORRECTION_DEFLATED})))
      return GMRES<excluded>(A, b, x, mu, comm);
    options<3>(A, &tol, nullptr, m, id);
    if (opt.val<char>(prefix + "variant", HPDDM_VARIANT_LEFT) == HPDDM_VARIANT_FLEXIBLE) return CG<excluded>(A, b, x, mu, comm);
    m[0] = opt.val<unsigned short>(prefix + "enlarge_krylov_subspace", 1);
  }
#else
  unsigned short *m  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int                       n    = excluded ? 0 : A.getDof();
  const int                       dim  = n * mu;
  const unsigned int              size = 4 * (dim + mu * mu);
  std::unique_ptr<K[]>            trashStorage(new K[size + mu + (Wrapper<K>::is_complex ? (mu + 1) / 2 : mu)]);
  K *const                        trash    = trashStorage.get();
  K *const                        p        = trash + dim;
  K *const                        z        = p + dim;
  K *const                        r        = z + dim;
  K *const                        rho      = r + dim;
  K *const                        rhs      = rho + 2 * mu * mu;
  K *const                        gamma    = rhs + mu * mu;
  const underlying_type<K> *const d        = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate = A.template start<excluded>(b, x, mu);
  std::copy_n(b, dim, r);
  if (!HPDDM_GUESS_ZERO(A)) {
    if (!excluded) HPDDM_CALL(A.GMV(x, z, mu));
    Blas<K>::axpy(&dim, &(Wrapper<K>::d_2), z, &i_1, r, &i_1);
  }
  HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
  const auto gram = [&](int nx, int ny, const K *left, const K *right, K *product, K *work) {
    if (!excluded && n) {
      if (d) Wrapper<K>::diag(n, d, right, work, ny);
      Blas<K>::gemm(&(Wrapper<K>::transc), "N", &nx, &ny, &n, &(Wrapper<K>::d_1), left, &n, d ? work : right, &n, &(Wrapper<K>::d_0), product, &nx);
    } else std::fill_n(product, nx * ny, K());
  };
  gram(mu, mu, r, z, rho, trash);
  for (unsigned short nu = 1; nu < mu; ++nu) std::copy_n(rho + nu * mu, nu + 1, rho + (nu * (nu + 1)) / 2);
  ignore(MPI_Allreduce(MPI_IN_PLACE, rho, (mu * (mu + 1)) / 2, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
  for (unsigned short nu = mu; nu > 0; --nu) std::copy_backward(rho + (nu * (nu - 1)) / 2, rho + (nu * (nu + 1)) / 2, rho + nu * mu - (mu - nu));
  for (unsigned short i = 0; i < mu; ++i)
    for (unsigned short j = 0; j < i; ++j) rho[i + j * mu] = Wrapper<K>::conj(rho[j + i * mu]);
  std::copy_n(rho, mu * mu, rho + mu * mu);
  std::unique_ptr<int[]>   piv;
  std::unique_ptr<K[]>     pcWork;
  int                      rank    = 0, info;
  const underlying_type<K> rankTol = HPDDM::sqrt(mu * std::numeric_limits<underlying_type<K>>::epsilon());
  std::vector<K> qrWork;
  // Preserve the unnormalized candidate in z in case the requested QR loses rank.
  const auto factor = [&]() {
    for (;;) {
      std::copy_n(z, dim, p);
      const std::size_t needed = piv ? 2 * static_cast<std::size_t>(mu) : (id[1] == HPDDM_QR_CHOLQR ? 0 : static_cast<std::size_t>(mu) * mu + (d ? n : 0));
      if (needed > static_cast<std::size_t>(dim)) qrWork.resize(needed);
      K *const work = needed > static_cast<std::size_t>(dim) ? qrWork.data() : trash;
      if (piv) RRQR<excluded>(id[1], n, mu, p, gamma, rankTol, rank, piv.get(), d, work, comm);
      else rank = QR<excluded>(id[1], n, mu, p, gamma, mu, d, work, comm);
      if (piv || rank == mu) {
        const int k       = rank;
        bool      refined = false;
        for (int j = 0; j < rank; ++j) {
          const int  length   = j + 1;
          const underlying_type<K> column   = Blas<K>::nrm2(&length, gamma + j * mu, &i_1);
          underlying_type<K>       diagonal = HPDDM::abs(gamma[j * (mu + 1)]);
          if (!refined && (piv || id[1] == HPDDM_QR_CHOLQR) && diagonal <= HPDDM::sqrt(rankTol) * column) {
            // A rounded Gram matrix can admit a spurious Cholesky pivot. The QR factor of Q R has diagonal Sjj Rjj for S = chol(Q^H D Q).
            gram(k, k, p, p, rhs, trash);
            ignore(MPI_Allreduce(MPI_IN_PLACE, rhs, k * k, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            Lapack<K>::potrf("U", &k, rhs, &k, &info);
            if (info > 0) rank = info - 1;
            if (j >= rank) break;
            refined = true;
          }
          if (refined) diagonal *= HPDDM::abs(rhs[j * (k + 1)]);
          if (!(diagonal > rankTol * column)) {
            rank = j;
            break;
          }
        }
        if (piv || rank == mu) return;
      }
      piv.reset(new int[mu]);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
      // A standalone Schwarz correction can overwrite its input when it receives null workspace.
      pcWork.reset(new K[std::max(dim, 1)]);
#endif
    }
  };
  const int   nres    = m[0] <= 1 ? mu : 1;
  K *const    scratch = gamma + mu * mu;
  underlying_type<K> *const norm    = reinterpret_cast<underlying_type<K> *>(scratch + mu);
  for (int j = 0; j < mu; ++j)
    if (rho[j * (mu + 1)] != K()) {
      factor();
      break;
    }
  if (!rank) {
    A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->reason = isZero(r, dim, comm) ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
#endif
    return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
  }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  diagonal<3>(id[0], gamma, mu);
#endif
  const auto blockResidual = [&](K *out) {
    const K *v = z;
    if (m[0] > 1) {
      std::copy_n(z, n, trash);
      for (unsigned short nu = 1; nu < m[0]; ++nu) Blas<K>::axpy(&n, &(Wrapper<K>::d_1), z + nu * n, &i_1, trash, &i_1);
      v = trash;
    }
    for (int j = 0; j < nres; ++j) {
      if (excluded || !n) out[j] = K();
      else if (d) {
        underlying_type<K> sum = 0;
        for (int k = 0; k < n; ++k) sum += d[k] * HPDDM::norm(v[j * n + k]);
        out[j] = sum;
      } else out[j] = HPDDM::real(Blas<K>::dot(&n, v + j * n, &i_1, v + j * n, &i_1));
    }
  };
  if (piv) {
    // The triangular factor is pivoted and truncated, but all RHS norms remain in their original order.
    blockResidual(scratch);
    ignore(MPI_Allreduce(MPI_IN_PLACE, scratch, nres, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    for (int j = 0; j < nres; ++j) norm[j] = HPDDM::sqrt(HPDDM::real(scratch[j]));
  } else if (m[0] <= 1)
    for (unsigned short nu = 0; nu < mu; ++nu) norm[nu] = Blas<K>::nrm2(&(info = nu + 1), gamma + mu * nu, &i_1);
  else {
    std::fill_n(scratch, m[0], K());
    for (unsigned short nu = 0; nu < m[0]; ++nu) Blas<K>::axpy(&(info = nu + 1), &(Wrapper<K>::d_1), gamma + mu * nu, &i_1, scratch, &i_1);
    *norm = Blas<K>::nrm2(&(info = m[0]), scratch, &i_1);
  }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  A.ksp_->rnorm = static_cast<PetscReal>(*std::max_element(norm, norm + (m[0] <= 1 ? mu : 1)));
  PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
  PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
  PetscCall((*A.ksp_->converged)(A.ksp_, 0, A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
  if (A.ksp_->reason) {
    A.end(allocate);
    return 0;
  }
#endif
  HPDDM_IT(i, A) = 1;
  while (HPDDM_IT(i, A) <= HPDDM_MAX_IT(m[1], A)) {
    const int packed = rank * (rank + 1) / 2;
    K *const ap = piv ? trash : z, *const work = piv ? z : trash;
    K *const alpha = piv ? rhs + packed : rho + mu * mu;
    if (!excluded) HPDDM_CALL(A.GMV(p, ap, rank));
    if (!piv) Blas<K>::trsm("L", "U", &(Wrapper<K>::transc), "N", &mu, &mu, &(Wrapper<K>::d_1), gamma, &mu, alpha, &mu);
    gram(rank, rank, p, ap, rhs, work);
    for (int nu = 1; nu < rank; ++nu) std::copy_n(rhs + nu * rank, nu + 1, rhs + (nu * (nu + 1)) / 2);
    if (piv) gram(rank, mu, p, r, alpha, work);
    ignore(MPI_Allreduce(MPI_IN_PLACE, rhs, packed + (piv ? rank * mu : 0), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    Lapack<K>::ppsv("U", &rank, &mu, rhs, alpha, &rank, &info);
    if (info) {
      A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
      return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
    }
    if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &rank, &(Wrapper<K>::d_1), p, &n, alpha, &rank, &(Wrapper<K>::d_1), x, &n);
    if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &rank, &(Wrapper<K>::d_2), ap, &n, alpha, &rank, &(Wrapper<K>::d_1), r, &n);
    HPDDM_CALL(A.template apply<excluded>(r, z, mu, piv ? pcWork.get() : trash));
    K *const res = piv ? rho + mu - nres : rhs - nres;
    if (piv) {
      // AP is no longer needed after (AP)^H D Z. Weight AP in place and transpose the small Gram matrix.
      gram(mu, rank, z, ap, alpha, trash);
      for (int j = 0; j < mu; ++j)
        for (int k = 0; k < rank; ++k) rho[mu + k + j * rank] = Wrapper<K>::conj(alpha[j + k * mu]);
    } else {
      gram(mu, mu, r, z, rhs, trash);
      for (int nu = 1; nu < mu; ++nu) std::copy_n(rhs + nu * mu, nu + 1, rhs + (nu * (nu + 1)) / 2);
    }
    blockResidual(res);
    ignore(MPI_Allreduce(MPI_IN_PLACE, res, nres + (piv ? rank * mu : packed), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    bool converged = (mu == checkBlockConvergence<3>(id[0], HPDDM_IT(i, A), HPDDM_TOL(tol, A), mu, mu, norm, res, 0, scratch, (m[0] <= 1 ? 1 : mu)));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->rnorm = static_cast<PetscReal>(
      *std::max_element(reinterpret_cast<underlying_type<K> *>(scratch), reinterpret_cast<underlying_type<K> *>(scratch) + (m[0] <= 1 ? mu : 1)));
    PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
    PetscCall(KSPMonitor(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm));
    PetscCall((*A.ksp_->converged)(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
    if (A.ksp_->reason) converged = true;
    else if (A.ksp_->converged == KSPConvergedSkip) converged = false;
#endif
    if (converged) break;
    else if (++HPDDM_IT(i, A) <= HPDDM_MAX_IT(m[1], A)) {
      if (piv) {
        Lapack<K>::pptrs("U", &rank, &mu, rhs, rho + mu, &rank, &info);
        if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &rank, &(Wrapper<K>::d_2), p, &n, rho + mu, &rank, &(Wrapper<K>::d_1), z, &n);
      } else {
        for (unsigned short nu = mu; nu > 0; --nu) std::copy_backward(rhs + (nu * (nu - 1)) / 2, rhs + (nu * (nu + 1)) / 2, rhs + nu * mu - (mu - nu));
        for (unsigned short i = 0; i < mu; ++i)
          for (unsigned short j = 0; j < i; ++j) rhs[i + j * mu] = Wrapper<K>::conj(rhs[j + i * mu]);
        std::copy_n(rhs, mu * mu, rho + mu * mu);
        Lapack<K>::posv("U", &mu, &mu, rho, &mu, rhs, &mu, &info);
        if (info) {
          A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
          A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
          return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
        }
        Blas<K>::trmm("L", "U", "N", "N", &mu, &mu, &(Wrapper<K>::d_1), gamma, &mu, rhs, &mu);
        if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &mu, &(Wrapper<K>::d_1), p, &n, rhs, &mu, &(Wrapper<K>::d_1), z, &n);
        std::copy_n(rho + mu * mu, mu * mu, rho);
      }
      factor();
      if (!rank) {
        A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        --HPDDM_IT(i, A);
        A.ksp_->reason = isZero(r, dim, comm) ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
#endif
        return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
      }
    }
  }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  convergence<3>(id[0], HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A));
#endif
  A.end(allocate);
  return HPDDM_RET(std::min(HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A)));
}
template <bool excluded, class Operator, class K>
inline int IterativeMethod::BFBCG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol[2];
  unsigned short     i, m[2];
  char               id[2];
  {
    const std::string prefix = A.prefix();
    const Option     &opt    = *Option::get();
    if ((hpddm_method_id<Operator>::value == 1 || hpddm_method_id<Operator>::value == 4) &&
        (!opt.any_of(prefix + "schwarz_method", {HPDDM_SCHWARZ_METHOD_SORAS, HPDDM_SCHWARZ_METHOD_ASM, HPDDM_SCHWARZ_METHOD_NONE}) ||
         opt.any_of(prefix + "schwarz_coarse_correction", {HPDDM_SCHWARZ_COARSE_CORRECTION_DEFLATED})))
      return GMRES<excluded>(A, b, x, mu, comm);
    options<6>(A, tol, nullptr, m, id);
    if (opt.val<char>(prefix + "variant", HPDDM_VARIANT_LEFT) == HPDDM_VARIANT_FLEXIBLE) return CG<excluded>(A, b, x, mu, comm);
  }
#else
  PetscReal      *tol = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->rcntl;
  unsigned short *m   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int                       n    = excluded ? 0 : A.getDof();
  const int                       dim  = n * mu;
  const unsigned int              size = 5 * dim + (mu * (3 * mu + 1)) / 2 + mu / m[0];
  std::unique_ptr<K[]>            trashStorage(new K[size + (Wrapper<K>::is_complex ? (mu + 1) / 2 : mu)]);
  K *const                        trash    = trashStorage.get();
  K *const                        q        = trash + dim;
  K *const                        r        = q + dim;
  K *const                        p        = r + dim;
  K *const                        z        = p + dim;
  K *const                        gamma    = z + dim;
  const underlying_type<K> *const d        = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate = A.template start<excluded>(b, x, mu);
  std::unique_ptr<int[]>          pivotStorage(static_cast<underlying_type<K>>(tol[0]) < underlying_type<K>(-0.9) ? nullptr : new int[mu]);
  int *const                      piv      = pivotStorage.get();
  int                             deflated = -1;
  int                             info;
  std::copy_n(b, dim, r);
  if (!HPDDM_GUESS_ZERO(A)) {
    if (!excluded) HPDDM_CALL(A.GMV(x, trash, mu));
    Blas<K>::axpy(&dim, &(Wrapper<K>::d_2), trash, &i_1, r, &i_1);
  }
  HPDDM_CALL(A.template apply<excluded>(r, p, mu, trash));
  const bool pivoted = RRQR<excluded>(id[1], n, mu, p, gamma, static_cast<underlying_type<K>>(tol[0]), deflated, piv, d, trash, comm);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  diagonal<6>(id[0], gamma, mu, pivoted ? tol[0] : underlying_type<K>(-1.0), piv);
#else
  if (!deflated || (!pivoted && deflated != mu)) {
    const bool zero = !deflated && isZero(p, dim, comm);
    A.ksp_->reason  = zero ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
    if (zero) {
      A.ksp_->rnorm = PetscReal();
      PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
      PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
    }
    A.end(allocate);
    return 0;
  }
#endif
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(trash + size);
  if (m[0] <= 1)
    for (unsigned short nu = 0; nu < mu; ++nu) norm[nu] = Blas<K>::nrm2(&(info = nu + 1), gamma + mu * nu, &i_1);
  else {
    std::fill_n(trash, m[0], K());
    for (unsigned short nu = 0; nu < m[0]; ++nu) Blas<K>::axpy(&(info = nu + 1), &(Wrapper<K>::d_1), gamma + mu * nu, &i_1, trash, &i_1);
    *norm = Blas<K>::nrm2(&(info = m[0]), trash, &i_1);
  }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  A.ksp_->rnorm = static_cast<PetscReal>(*std::max_element(norm, norm + (m[0] <= 1 ? deflated : 1)));
  PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
  PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
  PetscCall((*A.ksp_->converged)(A.ksp_, 0, A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
  if (A.ksp_->reason) {
    A.end(allocate);
    return 0;
  }
#endif
  if (pivoted) {
    Lapack<K>::lapmt(&i_1, &n, &mu, x, &n, piv);
    Lapack<K>::lapmt(&i_1, &n, &mu, r, &n, piv);
  }
  HPDDM_IT(i, A) = (deflated != 0 ? 1 : 0);
  while (HPDDM_IT(i, A) <= HPDDM_MAX_IT(m[1], A) && deflated != 0) {
    if (!excluded) HPDDM_CALL(A.GMV(p, q, deflated));
    K *const alpha = gamma + (deflated * (deflated + 1)) / 2;
    if (!excluded && n) {
      Wrapper<K>::diag(n, d, p, trash, deflated);
      Blas<K>::gemmt("U", &(Wrapper<K>::transc), "N", &deflated, &n, &(Wrapper<K>::d_1), trash, &n, q, &n, &(Wrapper<K>::d_0), gamma, &deflated);
      for (unsigned short nu = 1; nu < deflated; ++nu) std::copy_n(gamma + nu * deflated, nu + 1, gamma + (nu * (nu + 1)) / 2);
      Blas<K>::gemm(&(Wrapper<K>::transc), "N", &deflated, &mu, &n, &(Wrapper<K>::d_1), trash, &n, r, &n, &(Wrapper<K>::d_0), alpha, &deflated);
    } else std::fill_n(gamma, (deflated * (deflated + 1)) / 2 + deflated * mu, K());
    ignore(MPI_Allreduce(MPI_IN_PLACE, gamma, (deflated * (deflated + 1)) / 2 + deflated * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    Lapack<K>::pptrf("U", &deflated, gamma, &info);
    Lapack<K>::pptrs("U", &deflated, &mu, gamma, alpha, &deflated, &info);
    if (!excluded && n) {
      Blas<K>::gemm("N", "N", &n, &mu, &deflated, &(Wrapper<K>::d_1), p, &n, alpha, &deflated, &(Wrapper<K>::d_1), x, &n);
      Blas<K>::gemm("N", "N", &n, &mu, &deflated, &(Wrapper<K>::d_2), q, &n, alpha, &deflated, &(Wrapper<K>::d_1), r, &n);
    }
    HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
    K *const res = alpha + deflated * mu;
    if (!excluded && n) {
      Wrapper<K>::diag(n, d, z, trash, mu);
      Blas<K>::gemm(&(Wrapper<K>::transc), "N", &deflated, &mu, &n, &(Wrapper<K>::d_1), q, &n, trash, &n, &(Wrapper<K>::d_0), alpha, &deflated);
      if (m[0] <= 1)
        for (unsigned short nu = 0; nu < mu; ++nu) res[nu] = HPDDM::real(Blas<K>::dot(&n, z + n * nu, &i_1, trash + n * nu, &i_1));
      else {
        for (unsigned short nu = 1; nu < m[0]; ++nu) Blas<K>::axpy(&n, &(Wrapper<K>::d_1), trash + nu * n, &i_1, trash, &i_1);
        std::copy_n(z, n, q);
        for (unsigned short nu = 1; nu < m[0]; ++nu) Blas<K>::axpy(&n, &(Wrapper<K>::d_1), z + nu * n, &i_1, q, &i_1);
        res[0] = HPDDM::real(Blas<K>::dot(&n, trash, &i_1, q, &i_1));
      }
    } else std::fill_n(alpha, deflated * mu + mu / m[0], K());
    ignore(MPI_Allreduce(MPI_IN_PLACE, alpha, deflated * mu + mu / m[0], Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    bool converged = (mu == checkBlockConvergence<6>(id[0], HPDDM_IT(i, A), HPDDM_TOL(tol[1], A), mu, deflated, norm, res, 0, trash, m[0]));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->rnorm = static_cast<PetscReal>(
      *std::max_element(reinterpret_cast<underlying_type<K> *>(trash), reinterpret_cast<underlying_type<K> *>(trash) + deflated));
    PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
    PetscCall(KSPMonitor(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm));
    PetscCall((*A.ksp_->converged)(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
    if (A.ksp_->reason) converged = true;
    else if (A.ksp_->converged == KSPConvergedSkip) converged = false;
#endif
    if (converged) break;
    else if (++HPDDM_IT(i, A) <= HPDDM_MAX_IT(m[1], A)) {
      if (!excluded && n) {
        Lapack<K>::pptrs("U", &deflated, &mu, gamma, alpha, &deflated, &info);
        std::swap_ranges(p, p + dim, z);
        Blas<K>::gemm("N", "N", &n, &mu, &deflated, &(Wrapper<K>::d_2), z, &n, alpha, &deflated, &(Wrapper<K>::d_1), p, &n);
      }
      if (pivoted) {
        Lapack<K>::lapmt(&i_0, &n, &mu, x, &n, piv);
        Lapack<K>::lapmt(&i_0, &n, &mu, p, &n, piv);
        Lapack<K>::lapmt(&i_0, &n, &mu, r, &n, piv);
        if (m[0] <= 1) Lapack<underlying_type<K>>::lapmt(&i_0, &i_1, &mu, norm, &i_1, piv);
      }
      RRQR<excluded>(id[1], n, mu, p, gamma, static_cast<underlying_type<K>>(tol[0]), deflated, piv, d, trash, comm);
      if (pivoted) {
        Lapack<K>::lapmt(&i_1, &n, &mu, x, &n, piv);
        Lapack<K>::lapmt(&i_1, &n, &mu, r, &n, piv);
        if (m[0] <= 1) Lapack<underlying_type<K>>::lapmt(&i_1, &i_1, &mu, norm, &i_1, piv);
      }
    }
  }
  if (pivoted) Lapack<K>::lapmt(&i_0, &n, &mu, x, &n, piv);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  convergence<6>(id[0], HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A));
#endif
  A.end(allocate);
  return HPDDM_RET(std::min(HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A)));
}
template <bool excluded, class Operator, class K>
inline int IterativeMethod::PCG(const Operator &A, const K *const f, K *const x, const MPI_Comm &comm)
{
  underlying_type<K> tol;
  unsigned short     it;
  char               verbosity;
  options<8>(A, &tol, nullptr, &it, &verbosity);
  using ptr_type   = std::conditional_t<std::is_pointer<std::remove_reference_t<decltype(*A.getScaling())>>::value, K **, K *>;
  const int n      = std::is_same<ptr_type, K *>::value ? A.getDof() : A.getMult();
  const int offset = std::is_same<ptr_type, K *>::value ? A.getEliminated() : 0;
  ptr_type  storage[std::is_same<ptr_type, K *>::value ? 1 : 2];
  // storage[0] = r
  // storage[1] = lambda
  A.allocateArray(storage);
  auto                  m        = A.getScaling();
  bool                  allocate = std::is_same<ptr_type, K *>::value ? A.template start<excluded>(f, x + offset, nullptr, storage[0])
                                                                      : A.template start<excluded>(f, x, storage[1], storage[0]);
  std::vector<ptr_type> z;
  z.reserve(it);
  ptr_type zCurr;
  A.allocateSingle(zCurr);
  z.emplace_back(zCurr);
  if (!excluded) A.precond(storage[0], zCurr); //     z_0 = M r_0

  underlying_type<K> resInit;
  A.template computeDot<excluded>(&resInit, zCurr, zCurr, comm);
  resInit = HPDDM::sqrt(resInit);

  std::vector<ptr_type> p;
  p.reserve(it);
  ptr_type pCurr;
  A.allocateSingle(pCurr);
  p.emplace_back(pCurr);

  K                 *alpha  = new K[excluded ? std::max(static_cast<unsigned short>(2), it) : 2 * it];
  underlying_type<K> resRel = std::numeric_limits<underlying_type<K>>::max();
  unsigned short     i      = 1;
  while (i <= it) {
    if (!excluded) {
      A.template project<excluded, 'N'>(zCurr, pCurr); //     p_i = P z_i
      for (unsigned short k = 0; k < i - 1; ++k) alpha[it + k] = dot(&n, z[k], &i_1, pCurr, &i_1);
      MPI_Allreduce(MPI_IN_PLACE, alpha + it, i - 1, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm); // alpha_k = < z_k, p_i >
      for (unsigned short k = 0; k < i - 1; ++k) {
        alpha[it + k] /= -alpha[k];
        axpy(&n, alpha + it + k, p[k], &i_1, pCurr, &i_1); //     p_i = p_i - sum < z_k, p_i > / < z_k, p_k > p_k
      }
      A.apply(pCurr, zCurr); //     z_i = F p_i

      A.allocateSingle(zCurr);
      if (std::is_same<ptr_type, K *>::value) {
        diag(n, m, pCurr, zCurr);
        alpha[i - 1] = dot(&n, z.back(), &i_1, zCurr, &i_1);
        alpha[i]     = dot(&n, storage[0], &i_1, zCurr, &i_1);
      } else {
        alpha[i - 1] = dot(&n, z.back(), &i_1, pCurr, &i_1);
        alpha[i]     = dot(&n, storage[0], &i_1, pCurr, &i_1);
      }
      MPI_Allreduce(MPI_IN_PLACE, alpha + i - 1, 2, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm);
      alpha[it] = alpha[i] / alpha[i - 1];
      if (std::is_same<ptr_type, K *>::value) axpy(&n, alpha + it, pCurr, &i_1, x + offset, &i_1);
      else axpy(&n, alpha + it, pCurr, &i_1, storage[1], &i_1); // l_i + 1 = l_i + < r_i, p_i > / < z_i, p_i > p_i
      alpha[it] = -alpha[it];
      axpy(&n, alpha + it, z.back(), &i_1, storage[0], &i_1); // r_i + 1 = r_i - < r_i, p_i > / < z_i, p_i > z_i
      A.template project<excluded, 'T'>(storage[0]);          // r_i + 1 = P^T r_i + 1

      z.emplace_back(zCurr);
      A.precond(storage[0], zCurr); // z_i + 1 = M r_i
    } else {
      A.template project<excluded, 'N'>(zCurr, pCurr);
      std::fill_n(alpha, i - 1, K());
      MPI_Allreduce(MPI_IN_PLACE, alpha, i - 1, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm);
      std::fill_n(alpha, 2, K());
      MPI_Allreduce(MPI_IN_PLACE, alpha, 2, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm);
      A.template project<excluded, 'T'>(storage[0]);
    }
    A.template computeDot<excluded>(&resRel, zCurr, zCurr, comm);
    resRel = HPDDM::sqrt(resRel);
    if (verbosity > 2) std::cout << "PCG: " << std::setw(3) << i << " " << resRel << " " << resInit << " " << resRel / resInit << " < " << tol << std::endl;
    if (resRel / resInit <= tol) break;
    else ++i;
    if (!excluded) {
      A.allocateSingle(pCurr);
      p.emplace_back(pCurr);
      diag(n, m, z[i - 2]);
    }
  }
  convergence<7>(verbosity, i, it);
  if (std::is_same<ptr_type, K *>::value) A.template computeSolution<excluded>(f, x);
  else A.template computeSolution<excluded>(storage[1], x);
  delete[] alpha;
  for (auto zCurr : z) clean(zCurr);
  for (auto pCurr : p) clean(pCurr);
  clean(storage[0]);
  A.end(allocate);
  return std::min(i, it);
}
} // namespace HPDDM
