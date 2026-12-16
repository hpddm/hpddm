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
inline int IterativeMethod::GMRES(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol;
  unsigned short     j, m[2];
  char               id[3];
  options<0>(A, &tol, nullptr, m, id);
#else
  unsigned short *m  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  if (!m[0] || (!HPDDM_PETSC && !HPDDM_MAX_IT(m[1], A))) {
    HPDDM_IT(j, A) = 0;
    return HPDDM_RET(0);
  }
  const int              n   = excluded ? 0 : A.getDof();
  const int              ldh = mu * (m[0] + 1);
  std::unique_ptr<K *[]> columns(new K *[m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 3 : 2) + 1]);
  std::unique_ptr<K[]>   storage(new K[mu * ((m[0] + 1) * (m[0] + 1) + (!Wrapper<K>::is_complex ? m[0] + 1 : (m[0] + 2) / 2))]);
  K **const              H  = columns.get();
  K **const              v  = H + m[0];
  K *const               s  = storage.get();
  K                     *Ax = nullptr;
  HPDDM_CALL(ops.allocate(Ax, static_cast<std::size_t>(mu) * n * (2 + m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1))));
  *H = s + ldh;
  for (unsigned short i = 1; i < m[0]; ++i) H[i] = *H + i * ldh;
  *v = Ax + mu * n;
  for (unsigned short i = 1; i < m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1; ++i) v[i] = *v + i * mu * n;
  underlying_type<K> *const       norm = reinterpret_cast<underlying_type<K> *>(*H + m[0] * ldh);
  underlying_type<K> *const       sn   = norm + mu;
  const underlying_type<K> *const d    = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  bool                            allocate;
  HPDDM_CALL(initializeNorm<excluded>(A, id[1], b, x, *v, n, Ax, norm, mu, allocate, ops));
  HPDDM_IT(j, A)  = 1;
  const auto step = [&](unsigned short i, const short *locked) {
    return Arnoldi<excluded>(A, id[2], m[0], H, v, s, sn, n, i, mu, d, Ax, comm, ops, HPDDM_PETSC ? locked : nullptr);
  };
  const auto update = [&](unsigned short, short *hasConverged, bool restart) -> int {
    if (restart || std::any_of(hasConverged, hasConverged + mu, [](short dim) { return dim != 0; })) {
      if (!excluded) computeMin(H, s, hasConverged, mu, -1, 0, ldh);
      HPDDM_CALL(addSol<excluded>(A, id[1], n, x, ldh, s, v + (id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0), hasConverged, mu, Ax, ops));
    }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (restart && id[0] > 1) std::cout << "GMRES restart(" << m[0] << ")" << std::endl;
#endif
    return 0;
  };
  HPDDM_CALL(
    (restartedGMRES<HPDDM_KRYLOV_METHOD_GMRES, excluded>(A, b, x, n, mu, comm, m, id, HPDDM_IT(j, A), HPDDM_TOL(tol, A), v, Ax, s, norm, ops, step, update)));
  convergence<0>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A));
  A.end(allocate);
  HPDDM_CALL(ops.release(Ax));
  return HPDDM_RET(std::min(HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A)));
}
template <char method, bool excluded, class Operator, class K, class Operations, class Iteration, class Step, class Update>
inline int IterativeMethod::restartedGMRES(const Operator &A, const K *b, K *x, int n, int mu, const MPI_Comm &comm, const unsigned short *m, const char *id,
                                           Iteration &it, underlying_type<K> tol, K *const *v, K *Ax, K *s, underlying_type<K> *norm, Operations &ops,
                                           const Step &step, const Update &update, K *const &U, const int &k, K *last)
{
  const underlying_type<K> *const d  = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  underlying_type<K> *const       sn = norm + mu;
  std::vector<short>              dimensions(mu, -m[0]);
  short *const                    hasConverged = dimensions.data();
#if HPDDM_PETSC
  std::unique_ptr<PetscReal[]> residual(new PetscReal[mu]);
  const PetscBool             *locked = nullptr;
  ignore(tol);
#else
  ignore(last);
#endif
  // The solution update can replace U and change k for the next restart.
  while (it <= HPDDM_MAX_IT(m[1], A) || (HPDDM_PETSC && it == 1)) {
    unsigned short i     = U ? k : 0;
    const bool     reuse = it == 1 && !U && HPDDM_GUESS_ZERO(A);
    // GCRODR projects the initial residual when it starts with a recycle space.
    if (it != 1 || !U) {
      if (reuse) {
        if (id[1] != HPDDM_VARIANT_LEFT) HPDDM_CALL(ops.copy(n * mu, b, v[i]));
      } else HPDDM_CALL(computeResidual<excluded>(A, id[1], b, x, v[i], n, mu, Ax, ops));
    }
    if (!reuse) HPDDM_CALL(ops.normSquared(n, v[i], sn, mu, d));
    if (it == 1) {
      ignore(MPI_Allreduce(MPI_IN_PLACE, norm, reuse ? mu : 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      if (reuse) std::copy_n(norm, mu, sn);
      for (unsigned short nu = 0; nu < mu; ++nu) {
        norm[nu] = HPDDM::sqrt(norm[nu]);
#if !HPDDM_PETSC
        if (norm[nu] < underlying_type<K>(HPDDM_EPS)) norm[nu] = 1.0;
        if (sn[nu] < underlying_type<K>(std::pow(std::numeric_limits<underlying_type<K>>::epsilon(), 2))) hasConverged[nu] = 0;
#endif
      }
    } else ignore(MPI_Allreduce(MPI_IN_PLACE, sn, mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
    for (unsigned short nu = 0; nu < mu; ++nu) {
      if (hasConverged[nu] > 0) hasConverged[nu] = 0;
      s[mu * i + nu] = HPDDM::sqrt(sn[nu]);
      if (U) {
        sn[mu * i + nu] = sn[nu];
        sn[nu]          = HPDDM::real(s[mu * i + nu]);
      }
#if HPDDM_PETSC
      if (HPDDM::abs(s[mu * i + nu]) == underlying_type<K>()) hasConverged[nu] = 0;
#endif
    }
#if HPDDM_PETSC
    if (it == 1) {
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(HPDDM::abs(s[i * mu + nu]));
      PetscCall(initializeConvergence(A.ksp_, mu, norm, residual.get()));
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, 0, residual.get(), &locked));
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (locked[nu]) hasConverged[nu] = 0;
      if (A.ksp_->reason || HPDDM_MAX_IT(m[1], A) == 0) {
        it = 0;
        break;
      }
    }
#else
    if (it == 1) {
      if (method == HPDDM_KRYLOV_METHOD_GCRODR) checkConvergence<method>(0, 0, 0, tol, mu, norm, s + i * mu, hasConverged, m[0]);
      if (std::find(hasConverged, hasConverged + mu, -m[0]) == hasConverged + mu) {
        it = 0;
        break;
      }
    }
#endif
    HPDDM_CALL(ops.normalize(n, mu, s + i * mu, -m[0], hasConverged, v[i]));
    bool converged = false;
    while (i < m[0] && it <= HPDDM_MAX_IT(m[1], A)) {
      HPDDM_CALL(applyArnoldiOperator<excluded>(A, id[1], v, i, m[0], mu, Ax));
      HPDDM_CALL(step(i, hasConverged));
      ++i;
#if HPDDM_PETSC
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = hasConverged[nu] != -m[0] ? PetscReal() : static_cast<PetscReal>(HPDDM::abs(s[i * mu + nu]));
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, it, residual.get(), &locked));
      bool newlyLocked = false;
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (hasConverged[nu] == -m[0] && (locked[nu] || A.ksp_->reason)) {
          hasConverged[nu] = i;
          if (last) HPDDM_CALL(ops.copy(n, v[i] + nu * n, last + nu * n));
          newlyLocked = true;
        }
      converged = A.ksp_->reason != 0;
      if (newlyLocked && !converged && i < m[0]) HPDDM_CALL(ops.clearLocked(n, mu, -m[0], hasConverged, v[i]));
#else
      checkConvergence<method>(id[0], it, i, tol, mu, norm, s + i * mu, hasConverged, m[0]);
      converged = std::find(hasConverged, hasConverged + mu, -m[0]) == hasConverged + mu;
#endif
      if (converged) break;
      ++it;
    }
    const bool restart = !converged && i == m[0] && it <= HPDDM_MAX_IT(m[1], A);
    if (!excluded && it == HPDDM_MAX_IT(m[1], A) + 1 && (method == HPDDM_KRYLOV_METHOD_GMRES || i < m[0]))
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (hasConverged[nu] < 0) hasConverged[nu] = i;
#if HPDDM_PETSC
    if (last)
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (hasConverged[nu] > 0 && (locked[nu] || A.ksp_->reason)) HPDDM_CALL(ops.copy(n, last + nu * n, v[hasConverged[nu]] + nu * n));
#endif
    HPDDM_CALL(update(i, hasConverged, restart));
    if (!restart) break;
  }
  return 0;
}
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::BGMRES(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
{
  return BGCRODR<excluded>(A, b, x, mu, comm, ops, false);
}
} // namespace HPDDM
