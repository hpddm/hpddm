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
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::CG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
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
      return GMRES<excluded>(A, b, x, mu, comm, ops);
    options<2>(A, &tol, nullptr, &it, id);
  }
#else
  char *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int                             n     = excluded ? 0 : A.getDof();
  const int                             dim   = n * mu;
  const std::size_t                     extra = id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 * static_cast<std::size_t>(HPDDM_MAX_IT(it, A)) : 0;
  std::unique_ptr<underlying_type<K>[]> resStorage(new underlying_type<K>[(3 + extra) * mu]);
  underlying_type<K> *const             res   = resStorage.get();
  K                                    *trash = nullptr;
  HPDDM_CALL(ops.allocate(trash, std::max<std::size_t>(1, (4 + extra) * dim)));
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
  const bool                      zero     = HPDDM_GUESS_ZERO(A);
  HPDDM_CALL(computeResidual<excluded>(A, HPDDM_VARIANT_RIGHT, b, x, r, n, mu, z, ops, zero));
  HPDDM_CALL(A.template apply<excluded>(r, p, mu, z));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> *const norm = dir + mu;
  if (!zero) {
    if (!unpreconditioned) PetscCall(A.template apply<excluded>(b, z, mu, trash));
    HPDDM_CALL(ops.normSquared(n, unpreconditioned ? b : z, norm, mu, d));
  }
  HPDDM_CALL(ops.normSquared(n, unpreconditioned ? r : p, dir, mu, d));
  ignore(MPI_Allreduce(MPI_IN_PLACE, dir, zero ? mu : 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
  if (!zero) std::for_each(norm, norm + mu, [](underlying_type<K> &y) { y = HPDDM::sqrt(y); });
#else
  HPDDM_CALL(ops.normSquared(n, p, dir, mu, d));
  ignore(MPI_Allreduce(MPI_IN_PLACE, dir, mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
#endif
  std::transform(dir, dir + mu, res, [](const underlying_type<K> &d) { return HPDDM::sqrt(d); });
#if defined(PETSC_PCHPDDM_MAXLEVELS)
  for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(res[nu]);
  A.ksp_->its = 0;
  PetscCall(initializeConvergence(A.ksp_, mu, zero ? res : norm, residual.get()));
  PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, 0, residual.get(), &locked));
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
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      HPDDM_CALL(ops.zeroLocked(n, mu, r, p, locked));
      if (i && id[1] != HPDDM_VARIANT_FLEXIBLE) {
        for (int nu = 0; nu < mu; ++nu) dir[nu] = locked[nu] ? underlying_type<K>() : res[nu];
      } else HPDDM_CALL(ops.realDot(n, r, p, dir, mu, d));
#else
      HPDDM_CALL(ops.realDot(n, r, i && id[1] != HPDDM_VARIANT_FLEXIBLE ? z : p, dir, mu, d));
#endif
      if (!excluded) HPDDM_CALL(A.GMV(p, z, mu));
      HPDDM_CALL(ops.realDot(n, z, p, dir + mu, mu, d));
      ignore(MPI_Allreduce(MPI_IN_PLACE, dir, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      if (id[1] == HPDDM_VARIANT_FLEXIBLE) {
        HPDDM_CALL(ops.copy(dim, p, p + (i + 1) * static_cast<std::size_t>(dim)));
        std::copy_n(dir + mu, mu, dir + (HPDDM_MAX_IT(it, A) + i + 2) * mu);
        HPDDM_CALL(ops.copy(dim, z, p + (HPDDM_MAX_IT(it, A) + i + 1) * static_cast<std::size_t>(dim)));
      }
      ++i;
      for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        const bool active = !locked[nu];
#else
        const bool active = hasConverged[nu] == -HPDDM_MAX_IT(it, A);
#endif
        dir[mu + nu] = active ? dir[nu] / dir[mu + nu] : underlying_type<K>();
      }
      HPDDM_CALL(ops.updateCGSolution(n, mu, dir + mu, p, z, x, r));
      HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
      if (id[1] != HPDDM_VARIANT_FLEXIBLE) {
        HPDDM_CALL(ops.realDot(n, r, z, dir + mu, mu, d));
        for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
          res[nu] = dir[mu + nu]; // Keep the local rho for the next iteration before scaling.
          if (locked[nu]) dir[mu + nu] = underlying_type<K>();
          else
#endif
            dir[mu + nu] /= dir[nu];
        }
      }
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      HPDDM_CALL(ops.normSquared(n, unpreconditioned ? r : z, dir, mu, d));
#else
      HPDDM_CALL(ops.normSquared(n, z, dir, mu, d));
#endif
      if (id[1] != HPDDM_VARIANT_FLEXIBLE) {
        ignore(MPI_Allreduce(MPI_IN_PLACE, dir, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
        HPDDM_CALL(ops.updateCGDirection(n, mu, z, p, 1, dir + mu, p));
      } else {
        HPDDM_CALL(ops.realDots(n, z, p + (HPDDM_MAX_IT(it, A) + 1) * static_cast<std::size_t>(dim), dir + 2 * mu, mu, i, d));
        for (unsigned short k = 0; k < i; ++k) {
          underlying_type<K> *const coeff = dir + (2 + k) * mu;
          for (unsigned short nu = 0; nu < mu; ++nu) {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
            if (locked[nu]) coeff[nu] = underlying_type<K>();
            else
#endif
              coeff[nu] /= -dir[(HPDDM_MAX_IT(it, A) + k + 2) * mu + nu];
          }
        }
        ignore(MPI_Allreduce(MPI_IN_PLACE, dir, (i + 2) * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
        HPDDM_CALL(ops.updateCGDirection(n, mu, z, p + dim, i, dir + 2 * mu, p));
      }
      std::for_each(dir, dir + mu, [](underlying_type<K> &d) { d = HPDDM::sqrt(d); });
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(dir[nu]);
      A.ksp_->its = i;
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, i, residual.get(), &locked));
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
  HPDDM_CALL(ops.release(trash));
  return HPDDM_RET(std::min(static_cast<unsigned short>(i), HPDDM_MAX_IT(it, A)));
}
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::BCG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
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
      return GMRES<excluded>(A, b, x, mu, comm, ops);
    options<3>(A, &tol, nullptr, m, id);
    if (opt.val<char>(prefix + "variant", HPDDM_VARIANT_LEFT) == HPDDM_VARIANT_FLEXIBLE) return CG<excluded>(A, b, x, mu, comm, ops);
    m[0] = opt.val<unsigned short>(prefix + "enlarge_krylov_subspace", 1);
  }
#else
  unsigned short *m  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int            n     = excluded ? 0 : A.getDof();
  const int            dim   = n * mu;
  const std::size_t    width = mu;
  std::unique_ptr<K[]> small(new K[4 * width * width + 2 * width]);
  K                   *trash = nullptr;
  HPDDM_CALL(ops.allocate(trash, std::max<std::size_t>(1, 4 * static_cast<std::size_t>(dim))));
  K *const                        p        = trash + dim;
  K *const                        z        = p + dim;
  K *const                        r        = z + dim;
  K *const                        rho      = small.get();
  K *const                        rhs      = rho + 2 * mu * mu;
  K *const                        gamma    = rhs + mu * mu;
  const underlying_type<K> *const d        = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate = A.template start<excluded>(b, x, mu);
  HPDDM_CALL(computeResidual<excluded>(A, HPDDM_VARIANT_RIGHT, b, x, r, n, mu, z, ops, HPDDM_GUESS_ZERO(A)));
  HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
  HPDDM_CALL(ops.gram(n, mu, mu, r, z, rho, d, trash));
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
  // Preserve the unnormalized candidate in z in case the requested QR loses rank.
  const auto factor = [&]() -> int {
    for (;;) {
      HPDDM_CALL(ops.copy(dim, z, p));
      HPDDM_CALL(factorQR(id[1], n, mu, p, gamma, d, trash, comm, ops, rank, piv.get(), rankTol));
      if (piv || rank == mu) {
        const int k       = rank;
        bool      refined = false;
        for (int j = 0; j < rank; ++j) {
          const int                length   = j + 1;
          const underlying_type<K> column   = Blas<K>::nrm2(&length, gamma + j * mu, &i_1);
          underlying_type<K>       diagonal = HPDDM::abs(gamma[j * (width + 1)]);
          if (!refined && (piv || id[1] == HPDDM_QR_CHOLQR) && diagonal <= HPDDM::sqrt(rankTol) * column) {
            // A rounded Gram matrix can admit a spurious Cholesky pivot. The QR factor of Q R has diagonal Sjj Rjj for S = chol(Q^H D Q).
            HPDDM_CALL(ops.gram(n, k, k, p, p, rhs, d, trash));
            ignore(MPI_Allreduce(MPI_IN_PLACE, rhs, k * k, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            Lapack<K>::potrf("U", &k, rhs, &k, &info);
            if (info > 0) rank = info - 1;
            if (j >= rank) break;
            refined = true;
          }
          if (refined) diagonal *= HPDDM::abs(rhs[static_cast<std::size_t>(j) * (k + 1)]);
          if (!(diagonal > rankTol * column)) {
            rank = j;
            break;
          }
        }
        if (piv || rank == mu) return 0;
      }
      piv.reset(new int[mu]);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
      // A standalone Schwarz correction can overwrite its input when it receives null workspace.
      pcWork.reset(new K[std::max(dim, 1)]);
#endif
    }
  };
  const int                 nres    = m[0] <= 1 ? mu : 1;
  K *const                  scratch = gamma + mu * mu;
  underlying_type<K> *const norm    = reinterpret_cast<underlying_type<K> *>(scratch + mu);
  for (int j = 0; j < mu; ++j)
    if (rho[j * (width + 1)] != K()) {
      HPDDM_CALL(factor());
      break;
    }
  if (!rank) {
    A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    bool zero;
    HPDDM_CALL(ops.isZero(dim, r, comm, zero));
    A.ksp_->reason = zero ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
#endif
    return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
  }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  diagonal<3>(id[0], gamma, mu);
#endif
  if (piv) {
    // The triangular factor is pivoted and truncated, but all RHS norms remain in their original order.
    HPDDM_CALL(blockResidual(n, mu, m[0], z, d, trash, norm, scratch, ops));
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
    HPDDM_CALL(ops.gram(n, rank, rank, p, ap, rhs, d, work));
    for (int nu = 1; nu < rank; ++nu) std::copy_n(rhs + nu * rank, nu + 1, rhs + (nu * (nu + 1)) / 2);
    if (piv) HPDDM_CALL(ops.gram(n, rank, mu, p, r, alpha, d, work));
    ignore(MPI_Allreduce(MPI_IN_PLACE, rhs, packed + (piv ? rank * mu : 0), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    Lapack<K>::ppsv("U", &rank, &mu, rhs, alpha, &rank, &info);
    if (info) {
      A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
      A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
      return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
    }
    HPDDM_CALL(ops.blockAdd(n, rank, mu, K(1), p, alpha, x));
    HPDDM_CALL(ops.blockAdd(n, rank, mu, K(-1), ap, alpha, r));
    HPDDM_CALL(A.template apply<excluded>(r, z, mu, piv ? pcWork.get() : trash));
    K *const res = piv ? rho + mu - nres : rhs - nres;
    if (piv) {
      // AP is no longer needed after (AP)^H D Z. Weight AP in place and transpose the small Gram matrix.
      HPDDM_CALL(ops.gram(n, mu, rank, z, ap, alpha, d, trash));
      for (int j = 0; j < mu; ++j)
        for (int k = 0; k < rank; ++k) rho[mu + k + j * rank] = Wrapper<K>::conj(alpha[j + k * mu]);
    } else {
      HPDDM_CALL(ops.gram(n, mu, mu, r, z, rhs, d, trash));
      for (int nu = 1; nu < mu; ++nu) std::copy_n(rhs + nu * mu, nu + 1, rhs + (nu * (nu + 1)) / 2);
    }
    HPDDM_CALL(blockResidual(n, mu, m[0], z, d, trash, reinterpret_cast<underlying_type<K> *>(scratch), res, ops));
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
        HPDDM_CALL(ops.blockAdd(n, rank, mu, K(-1), p, rho + mu, z));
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
        HPDDM_CALL(ops.blockAdd(n, mu, mu, K(1), p, rhs, z));
        std::copy_n(rho + mu * mu, mu * mu, rho);
      }
      HPDDM_CALL(factor());
      if (!rank) {
        A.end(allocate);
#if defined(PETSC_PCHPDDM_MAXLEVELS)
        bool zero;
        HPDDM_CALL(ops.isZero(dim, r, comm, zero));
        --HPDDM_IT(i, A);
        A.ksp_->reason = zero ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
#endif
        return HPDDM_RET(CG<excluded>(A, b, x, mu, comm));
      }
    }
  }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  convergence<3>(id[0], HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A));
#endif
  A.end(allocate);
  HPDDM_CALL(ops.release(trash));
  return HPDDM_RET(std::min(HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A)));
}
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::BFBCG(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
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
      return GMRES<excluded>(A, b, x, mu, comm, ops);
    options<6>(A, tol, nullptr, m, id);
    if (opt.val<char>(prefix + "variant", HPDDM_VARIANT_LEFT) == HPDDM_VARIANT_FLEXIBLE) return CG<excluded>(A, b, x, mu, comm, ops);
  }
#else
  PetscReal      *tol = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->rcntl;
  unsigned short *m   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int            n         = excluded ? 0 : A.getDof();
  const int            dim       = n * mu;
  const std::size_t    width     = mu;
  const std::size_t    smallSize = (width * (3 * width + 1)) / 2 + width / m[0];
  std::unique_ptr<K[]> small(new K[smallSize + 2 * width]);
  K                   *trash = nullptr;
  HPDDM_CALL(ops.allocate(trash, std::max(2 * width, 5 * static_cast<std::size_t>(dim))));
  K *const                        q        = trash + dim;
  K *const                        r        = q + dim;
  K                              *p        = r + dim;
  K                              *z        = p + dim;
  K *const                        gamma    = small.get();
  K *const                        scratch  = gamma + smallSize;
  const underlying_type<K> *const d        = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate = A.template start<excluded>(b, x, mu);
  std::unique_ptr<int[]>          pivotStorage(static_cast<underlying_type<K>>(tol[0]) < underlying_type<K>(-0.9) ? nullptr : new int[mu]);
  int *const                      piv      = pivotStorage.get();
  int                             deflated = -1;
  int                             info;
  HPDDM_CALL(computeResidual<excluded>(A, HPDDM_VARIANT_RIGHT, b, x, r, n, mu, trash, ops, HPDDM_GUESS_ZERO(A)));
  HPDDM_CALL(A.template apply<excluded>(r, p, mu, trash));
  HPDDM_CALL(factorQR(id[1], n, mu, p, gamma, d, trash, comm, ops, deflated, piv, static_cast<underlying_type<K>>(tol[0])));
  const bool pivoted = piv != nullptr;
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  diagonal<6>(id[0], gamma, mu, pivoted ? tol[0] : underlying_type<K>(-1.0), piv);
#else
  if (!deflated || (!pivoted && deflated != mu)) {
    bool zero = false;
    if (!deflated) HPDDM_CALL(ops.isZero(dim, p, comm, zero));
    A.ksp_->reason = zero ? KSP_CONVERGED_HAPPY_BREAKDOWN : KSP_DIVERGED_BREAKDOWN;
    if (zero) {
      A.ksp_->rnorm = PetscReal();
      PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
      PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
    }
    A.end(allocate);
    return 0;
  }
#endif
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(scratch + mu);
  if (m[0] <= 1)
    for (unsigned short nu = 0; nu < mu; ++nu) norm[nu] = Blas<K>::nrm2(&(info = nu + 1), gamma + mu * nu, &i_1);
  else {
    std::fill_n(scratch, m[0], K());
    for (unsigned short nu = 0; nu < m[0]; ++nu) Blas<K>::axpy(&(info = nu + 1), &(Wrapper<K>::d_1), gamma + mu * nu, &i_1, scratch, &i_1);
    *norm = Blas<K>::nrm2(&(info = m[0]), scratch, &i_1);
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
    HPDDM_CALL(ops.permute(true, n, mu, x, piv, trash));
    HPDDM_CALL(ops.permute(true, n, mu, r, piv, trash));
  }
  HPDDM_IT(i, A) = (deflated != 0 ? 1 : 0);
  while (HPDDM_IT(i, A) <= HPDDM_MAX_IT(m[1], A) && deflated != 0) {
    if (!excluded) HPDDM_CALL(A.GMV(p, q, deflated));
    K *const alpha = gamma + (deflated * (deflated + 1)) / 2;
    HPDDM_CALL(ops.gram(n, deflated, deflated, p, q, gamma, d, trash));
    for (unsigned short nu = 1; nu < deflated; ++nu) std::copy_n(gamma + nu * deflated, nu + 1, gamma + (nu * (nu + 1)) / 2);
    HPDDM_CALL(ops.gram(n, deflated, mu, p, r, alpha, d, trash));
    ignore(MPI_Allreduce(MPI_IN_PLACE, gamma, (deflated * (deflated + 1)) / 2 + deflated * mu, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    Lapack<K>::pptrf("U", &deflated, gamma, &info);
    Lapack<K>::pptrs("U", &deflated, &mu, gamma, alpha, &deflated, &info);
    HPDDM_CALL(ops.blockAdd(n, deflated, mu, K(1), p, alpha, x));
    HPDDM_CALL(ops.blockAdd(n, deflated, mu, K(-1), q, alpha, r));
    HPDDM_CALL(A.template apply<excluded>(r, z, mu, trash));
    K *const res = alpha + deflated * mu;
    HPDDM_CALL(ops.gram(n, deflated, mu, q, z, alpha, d, trash));
    HPDDM_CALL(blockResidual(n, mu, m[0], z, d, trash, reinterpret_cast<underlying_type<K> *>(scratch), res, ops));
    ignore(MPI_Allreduce(MPI_IN_PLACE, alpha, deflated * mu + mu / m[0], Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
    bool converged = (mu == checkBlockConvergence<6>(id[0], HPDDM_IT(i, A), HPDDM_TOL(tol[1], A), mu, deflated, norm, res, 0, scratch, m[0]));
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->rnorm = static_cast<PetscReal>(
      *std::max_element(reinterpret_cast<underlying_type<K> *>(scratch), reinterpret_cast<underlying_type<K> *>(scratch) + deflated));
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
        std::swap(p, z);
        HPDDM_CALL(ops.blockAdd(n, deflated, mu, K(-1), z, alpha, p));
      }
      if (pivoted) {
        HPDDM_CALL(ops.permute(false, n, mu, x, piv, trash));
        HPDDM_CALL(ops.permute(false, n, mu, p, piv, trash));
        HPDDM_CALL(ops.permute(false, n, mu, r, piv, trash));
        if (m[0] <= 1) Lapack<underlying_type<K>>::lapmt(&i_0, &i_1, &mu, norm, &i_1, piv);
      }
      HPDDM_CALL(factorQR(id[1], n, mu, p, gamma, d, trash, comm, ops, deflated, piv, static_cast<underlying_type<K>>(tol[0])));
      if (pivoted) {
        HPDDM_CALL(ops.permute(true, n, mu, x, piv, trash));
        HPDDM_CALL(ops.permute(true, n, mu, r, piv, trash));
        if (m[0] <= 1) Lapack<underlying_type<K>>::lapmt(&i_1, &i_1, &mu, norm, &i_1, piv);
      }
    }
  }
  if (pivoted) HPDDM_CALL(ops.permute(false, n, mu, x, piv, trash));
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  convergence<6>(id[0], HPDDM_IT(i, A), HPDDM_MAX_IT(m[1], A));
#endif
  A.end(allocate);
  HPDDM_CALL(ops.release(trash));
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
