/*
   This file is part of HPDDM.

   Author(s): Pierre Jolivet <pierre@joliv.et>
        Date: 2016-01-06

   Copyright (C) 2016-     Centre National de la Recherche Scientifique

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

#if defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES)
static PetscErrorCode (*loadedKSPSym)(const char *, const MPI_Comm &, PetscMPIInt, PetscInt, PetscScalar *, int, PetscScalar *, int, PetscInt, PetscScalar *,
                                      const PetscBool) = nullptr;
#endif

#include "HPDDM_GMRES.hpp"
#include "HPDDM_specifications.hpp"

namespace HPDDM
{
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::GCRODR(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol;
  int                k;
  unsigned short     j, m[2];
  char               id[5];
  options<4>(A, &tol, &k, m, id);
#else
  int             k  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->icntl[0];
  unsigned short *m  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int requested = k;
  if (k <= 0) {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (id[0]) std::cout << "WARNING -- please choose a positive number of Ritz vectors to compute, now switching to GMRES" << std::endl;
#endif
    return GMRES<excluded>(A, b, x, mu, comm, ops);
  }
  const int n                                         = excluded ? 0 : A.getDof();
  const int ldh                                       = mu * (m[0] + 1);
  K **const H                                         = new K *[m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 4 : 3) + 1];
  K **const save                                      = H + m[0];
  *save                                               = new K[static_cast<std::size_t>(ldh) * m[0]];
  K **const                                       v   = save + m[0];
  const underlying_type<K> *const                 d   = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  const int                                       ldv = mu * n;
  K                                              *U = reinterpret_cast<K *>(A.storage()), *C = nullptr;
  const std::pair<unsigned short, unsigned short> storage = A.k();
  if (U) k = std::min<int>(storage.second, m[0] - 1);
  const bool        reshape    = U && (storage.first != mu || storage.second != k);
  const int         keep       = id[4] / 4 ? 2 * k : k;
  const int         basisCount = m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1;
  const int         scratch    = (U && id[4] / 4 == 0 ? k * n : 0);
  const int         workSize   = std::max((id[1] == HPDDM_VARIANT_RIGHT ? 2 : 1) * ldv, scratch);
  const std::size_t count      = static_cast<std::size_t>(basisCount + HPDDM_PETSC) * ldv + workSize + (mu > 1 ? scratch : 0);
  K                *vectors    = nullptr;
  HPDDM_CALL(ops.allocate(vectors, std::max(count, reshape ? static_cast<std::size_t>(keep) * ldv : std::size_t())));
  if (U) {
    if (reshape) {
      const int ld = storage.first * n;
      for (int nu = 0; nu < mu; ++nu) {
        const int offset = nu % storage.first * n;
        HPDDM_CALL(ops.copyColumns(n, k, U + offset, ld, vectors + nu * n, ldv));
        if (keep > k) HPDDM_CALL(ops.copyColumns(n, k, U + storage.second * ld + offset, ld, vectors + k * ldv + nu * n, ldv));
      }
      U = IterativeMethod::allocate<K>(A, n, mu, k);
      HPDDM_CALL(ops.copy(keep * ldv, vectors, U));
    }
    C = U + k * ldv;
  }
  K *const s = new K[mu * ((m[0] + 1) * (m[0] + 1) + (!Wrapper<K>::is_complex ? m[0] + 1 : (m[0] + 2) / 2))];
  *H         = s + ldh;
  for (unsigned short i = 1; i < m[0]; ++i) {
    H[i]    = *H + i * ldh;
    save[i] = *save + i * ldh;
  }
  *v = vectors;
  for (int i = 1; i < basisCount; ++i) v[i] = *v + i * ldv;
  K *const       Ax   = *v + basisCount * ldv;
  K *const       last = HPDDM_PETSC ? Ax + workSize + (mu > 1 ? scratch : 0) : nullptr;
  std::vector<K> recycleWork;
  int            info;
  HPDDM_IT(j, A)                 = 1;
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(*H + m[0] * ldh);
  underlying_type<K> *const sn   = norm + mu;
  bool                      allocate;
  HPDDM_CALL(initializeNorm<excluded>(A, id[1], b, x, *v, n, Ax, norm, mu, allocate, ops));
  if (U) {
    const unsigned short i = k;
    K                   *pt;
    if (HPDDM_GUESS_ZERO(A)) {
      if (id[1] != HPDDM_VARIANT_LEFT || i) HPDDM_CALL(ops.copy(ldv, id[1] == HPDDM_VARIANT_LEFT ? *v : b, v[i]));
    } else HPDDM_CALL(computeResidual<excluded>(A, id[1], b, x, v[i], n, mu, Ax, ops));
    if (id[1] == HPDDM_VARIANT_RIGHT) {
      pt = *v;
      if (id[4] / 4 == 0) HPDDM_CALL(A.template apply<excluded>(U, pt, mu * k, C));
    } else pt = U;
    if (id[4] / 4 == 0) {
      if (id[1] == HPDDM_VARIANT_LEFT) {
        if (!excluded) HPDDM_CALL(A.GMV(pt, *v, mu * k));
        HPDDM_CALL(A.template apply<excluded>(*v, C, mu * k));
      } else if (!excluded) HPDDM_CALL(A.GMV(pt, C, mu * k));
      for (int nu = 0; nu < mu; ++nu) {
        K *const q = mu > 1 ? Ax + workSize : C;
        K *const r = *save + nu * k * k;
        int      rank;
        if (mu > 1) HPDDM_CALL(ops.copyColumns(n, k, C + nu * n, ldv, q, n));
        HPDDM_CALL(factorQR((id[2] >> 2) & 7, n, k, q, r, d, Ax, comm, ops, rank));
        if (!recycleFullRank(rank, k, r)) {
          const_cast<Operator &>(A).destroy();
          U = C = nullptr;
          k     = requested;
          break;
        }
        if (mu > 1) HPDDM_CALL(ops.copyColumns(n, k, q, n, C + nu * n, ldv));
        HPDDM_CALL(ops.rightSolve(n, k, r, k, U + nu * n, ldv));
      }
      if (!U) HPDDM_CALL(ops.copy(ldv, v[i], *v));
    }
    if (U) {
#if !HPDDM_PETSC
      HPDDM_CALL(ops.normSquared(n, v[i], sn, mu, d));
      underlying_type<K> *const initial = reinterpret_cast<underlying_type<K> *>(s);
      ignore(MPI_Allreduce(norm, initial, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      for (int nu = 0; nu < mu; ++nu) {
        const underlying_type<K> rhs = HPDDM::sqrt(initial[nu]);
        const underlying_type<K> res = HPDDM::sqrt(initial[mu + nu]);
        if (res < std::numeric_limits<underlying_type<K>>::epsilon() ||
            (tol > underlying_type<K>() && res / (rhs < underlying_type<K>(HPDDM_EPS) ? underlying_type<K>(1.0) : rhs) <= tol) ||
            (tol < underlying_type<K>() && res <= -tol))
          HPDDM_CALL(ops.zero(n, v[i] + nu * n));
      }
#endif
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      HPDDM_CALL(ops.orthogonalization(id[2] & 3, n, k, mu, C, v[i], H[i], d, Ax, comm));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      const bool apply = id[1] == HPDDM_VARIANT_RIGHT && id[4] / 4;
      for (int nu = 0; nu < mu; ++nu) {
        if (id[1] == HPDDM_VARIANT_RIGHT && !apply) Blas<K>::trsv("U", "N", "N", &k, *save + nu * k * k, &k, H[i] + nu, &mu);
        HPDDM_CALL(ops.blockProduct(n, k, 1, K(1), (apply ? U : pt) + nu * n, H[i] + nu, k, K(!apply), (apply ? *v : x) + nu * n, ldv, n, mu));
      }
      if (apply) {
        HPDDM_CALL(A.template apply<excluded>(*v, Ax, mu));
        HPDDM_CALL(ops.axpby(ldv, K(1), Ax, K(1), x));
      }
      HPDDM_CALL(ops.copy(k * ldv, C, *v));
    }
  }
  const auto step = [&](unsigned short i, short *locked) -> int {
    if (U) {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      HPDDM_CALL(ops.orthogonalization(id[2] & 3, n, k, mu, C, v[i + 1], H[i], d, Ax, comm));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
    }
    return Arnoldi<excluded>(A, id[2], m[0], H, v, s, sn, n, i, mu, d, Ax, comm, ops, locked, save, U ? k : 0);
  };
  const auto update = [&](unsigned short i, short *hasConverged, bool restart) -> int {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (restart && id[0] > 1) std::cout << "GCRODR restart(" << m[0] << ", " << k << ")" << std::endl;
#else
    ignore(restart);
#endif
    HPDDM_CALL(updateSolRecycling<excluded>(A, id[1], n, x, H, s, v, sn, C, U, hasConverged, k, mu, Ax, comm, ldh, ops, recycleWork));
    if (i == m[0]) {
      if (U) i -= k;
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (std::abs(hasConverged[nu]) == m[0] && HPDDM::abs(save[i - 1][i + nu * (m[0] + 1)]) != underlying_type<K>())
          HPDDM_CALL(ops.scale(n, K(1) / save[i - 1][i + nu * (m[0] + 1)], v[m[0]] + nu * n));
    }
#if HPDDM_PETSC
    if (A.ksp_->reason >= 0 && std::any_of(hasConverged, hasConverged + mu, [](short dim) { return dim != 0; }))
#else
    if (id[4] / 4 <= 1)
#endif
    {
      if (!U) {
        const int reference = std::distance(hasConverged, std::max_element(hasConverged, hasConverged + mu,
                                                                           [](short lhs, short rhs) { return std::abs(lhs) < std::abs(rhs); }));
        int       dim       = std::abs(hasConverged[reference]);
        if (HPDDM_IT(j, A) < k || dim < k) k = dim;
        U = IterativeMethod::allocate<K>(A, n, mu, k);
        C = U + k * ldv;
        if (!excluded && n) {
          std::fill_n(s, dim * mu, K());
          for (unsigned short nu = 0; nu < mu; ++nu) {
            dim = std::abs(hasConverged[nu]);
            if (dim < k) continue;
            K h = H[dim - 1][(m[0] + 1) * nu + dim] / H[dim - 1][(m[0] + 1) * nu + dim - 1];
            for (i = dim; i-- > 1;) {
              s[i + dim * nu] = H[i - 1][(m[0] + 1) * nu + i] * h;
              h *= -sn[(i - 1) * mu + nu];
            }
            s[static_cast<std::ptrdiff_t>(dim) * nu] = h;
            for (i = 0; i < dim; ++i) {
              std::fill_n(save[i] + i + 2 + nu * (m[0] + 1), m[0] - i - 1, K());
              std::copy_n(save[i] + nu * (m[0] + 1), m[0] + 1, H[i] + nu * (m[0] + 1));
            }
            h = save[dim - 1][dim + nu * (m[0] + 1)] * save[dim - 1][dim + nu * (m[0] + 1)];
            Blas<K>::axpy(&dim, &h, s + dim * nu, &i_1, H[dim - 1] + nu * (m[0] + 1), &i_1);
            int *select = new int[dim]();
            int  row    = dim + 1;
            int  lwork  = -1;
            Lapack<K>::hseqr("E", "N", &dim, &i_1, &dim, nullptr, &ldh, nullptr, nullptr, nullptr, &i_1, &h, &lwork, &info);
            lwork   = std::max(static_cast<int>(HPDDM::real(h)), Wrapper<K>::is_complex ? dim * dim : (dim * (dim + 2)));
            *select = -1;
            Lapack<K>::geqrf(&row, &k, nullptr, &ldh, nullptr, &h, select, &info);
            lwork = std::max(static_cast<int>(HPDDM::real(h)), lwork);
            Lapack<K>::mqr("L", "N", &row, &k, &k, nullptr, &ldh, nullptr, nullptr, &row, &h, select, &info);
            *select   = 0;
            lwork     = std::max(static_cast<int>(HPDDM::real(h)), lwork);
            K *work   = new K[lwork];
            K *w      = new K[Wrapper<K>::is_complex ? dim : (2 * dim)];
            K *backup = new K[static_cast<std::size_t>(dim) * dim]();
            Wrapper<K>::template omatcopy<'N'>(dim, dim, *H + nu * (m[0] + 1), ldh, backup, dim);
            Lapack<K>::hseqr("E", "N", &dim, &i_1, &dim, backup, &dim, w, w + dim, nullptr, &i_1, work, &lwork, &info);
            delete[] backup;
            std::vector<std::pair<unsigned short, HPDDM::complex<underlying_type<K>>>> q;
            q.reserve(dim);
            selectNu(id[3], q, dim, w, w + dim);
            q.resize(k);
            int mm = Wrapper<K>::is_complex ? k : 0;
            for (typename decltype(q)::const_iterator it = q.cbegin(); it < q.cend(); ++it) {
              if (Wrapper<K>::is_complex) select[it->first] = 1;
              else {
                if (HPDDM::abs(w[dim + it->first]) < underlying_type<K>(HPDDM_EPS)) {
                  select[it->first] = 1;
                  ++mm;
                } else if (mm < k + 1) {
                  select[it->first] = 1;
                  mm += 2;
                  ++it;
                } else break;
              }
            }
            decltype(q)().swap(q);
            underlying_type<K> *rwork  = Wrapper<K>::is_complex ? new underlying_type<K>[dim] : nullptr;
            K                  *vr     = new K[static_cast<std::size_t>(mm) * dim];
            int                *ifailr = new int[mm];
            int                 col;
            Lapack<K>::hsein("R", "Q", "N", select, &dim, *H + nu * (m[0] + 1), &ldh, w, w + dim, nullptr, &i_1, vr, &dim, &mm, &col, work, rwork, nullptr,
                             ifailr, &info);
            delete[] ifailr;
            delete[] select;
            delete[] rwork;
            delete[] w;
            Blas<K>::gemm("N", "N", &row, &k, &dim, &(Wrapper<K>::d_1), *save + nu * (m[0] + 1), &ldh, vr, &dim, &(Wrapper<K>::d_0), *H + nu * (m[0] + 1),
                          &ldh);
            Lapack<K>::geqrf(&row, &k, *H + nu * (m[0] + 1), &ldh, s, work, &lwork, &info);
            // Form U = V (vr R^{-1}) with the small triangular solve on the host.
            Blas<K>::trsm("R", "U", "N", "N", &dim, &k, &(Wrapper<K>::d_1), *H + nu * (m[0] + 1), &ldh, vr, &dim);
            HPDDM_CALL(ops.blockProduct(n, dim, k, K(1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0] + nu * n, vr, dim, K(), U + nu * n, ldv, ldv));
            HPDDM_CALL(formRecycleImage(n, row, k, *H + nu * (m[0] + 1), ldh, s, work, lwork, *v + nu * n, ldv, C + nu * n, ldv, ops, recycleWork));
            delete[] vr;
            delete[] work;
          }
          for (unsigned short nu = 0; nu < mu; ++nu)
            if (std::abs(hasConverged[nu]) < k) {
              HPDDM_CALL(ops.copyColumns(n, k, U + reference * n, ldv, U + nu * n, ldv));
              HPDDM_CALL(ops.copyColumns(n, k, C + reference * n, ldv, C + nu * n, ldv));
            }
        }
      } else if (HPDDM_IT(j, A) > m[0] - k) {
        const unsigned short  active    = std::count_if(hasConverged, hasConverged + mu, [](short nu) { return nu != 0; });
        unsigned short *const activeSet = new unsigned short[active];
        for (unsigned short nu = 0, curr = 0; nu < active; ++curr)
          if (hasConverged[curr]) activeSet[nu++] = curr;
        K *prod = (id[4] % 4 == HPDDM_RECYCLE_STRATEGY_B ? nullptr : new K[static_cast<std::size_t>(k) * active * (m[0] + 2)]);
        if (excluded || !n) {
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B) {
            std::fill_n(prod, k * active * (m[0] + 2), K());
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, k * active * (m[0] + 2), Wrapper<K>::mpi_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
          }
        } else {
          HPDDM_CALL(ops.copy(k * ldv, C, *v));
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B) {
            info                              = m[0] + 1;
            underlying_type<K> *const squared = reinterpret_cast<underlying_type<K> *>(s);
            HPDDM_CALL(ops.normSquared(n, U, squared, mu * k, d));
            for (unsigned short nu = 0; nu < active; ++nu) {
              const K *const u = U + activeSet[nu] * n;
              HPDDM_CALL(ops.gram(n, info, k, *v + activeSet[nu] * n, u, prod + k * nu * info, d, C, ldv, ldv));
              for (i = 0; i < k; ++i) prod[k * active * info + k * nu + i] = squared[i * mu + activeSet[nu]];
            }
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, k * active * (m[0] + 2), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            std::for_each(prod + k * active * (m[0] + 1), prod + k * active * (m[0] + 2),
                          [](K &u) { u = underlying_type<K>(1.0) / HPDDM::sqrt(HPDDM::real(u)); });
            if (d) HPDDM_CALL(ops.copy(k * ldv, *v, C));
          }
          for (unsigned short nu = 0; nu < active; ++nu) {
            int dim = std::abs(hasConverged[activeSet[nu]]);
            for (i = 0; i < dim; ++i) std::fill_n(save[i] + i + 2 + activeSet[nu] * (m[0] + 1), m[0] - i - 1, K());
            K *A = new K[dim * (dim + 2 + !Wrapper<K>::is_complex)];
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B)
              for (i = 0; i < k; ++i)
                for (unsigned short j = 0; j < k; ++j)
                  A[j + i * dim] = (i == j ? prod[k * active * (m[0] + 1) + k * nu + i] * prod[k * active * (m[0] + 1) + k * nu + i] : Wrapper<K>::d_0);
            else {
              std::fill_n(A, dim * k, K());
              for (i = 0; i < k; ++i) A[static_cast<std::ptrdiff_t>(i) * (dim + 1)] = 1.0;
            }
            int diff = dim - k;
            Wrapper<K>::template omatcopy<'N'>(diff, k, H[k] + activeSet[nu] * (m[0] + 1), ldh, A + k * dim, dim);
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B)
              for (i = 0; i < k; ++i) Blas<K>::scal(&diff, prod + k * active * (m[0] + 1) + k * nu + i, A + k * dim + i, &dim);
            Wrapper<K>::template omatcopy<'C'>(diff, k, A + k * dim, dim, A + k, dim);
            int row = diff + 1;
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &diff, &k, &(Wrapper<K>::d_1), H[k] + activeSet[nu] * (m[0] + 1), &ldh,
                          H[k] + activeSet[nu] * (m[0] + 1), &ldh, &(Wrapper<K>::d_0), A + k * dim + k, &dim);
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &diff, &row, &(Wrapper<K>::d_1), *save + activeSet[nu] * (m[0] + 1), &ldh,
                          *save + activeSet[nu] * (m[0] + 1), &ldh, &(Wrapper<K>::d_1), A + k * dim + k, &dim);
            K *B = new K[static_cast<std::size_t>(dim) * (dim + 1)]();
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B) {
              row = dim + 1;
              for (i = 0; i < k; ++i)
                std::transform(prod + k * nu * (m[0] + 1) + i * (m[0] + 1), prod + k * nu * (m[0] + 1) + i * (m[0] + 1) + dim + 1, B + i * (dim + 1),
                               [factor = prod[k * active * (m[0] + 1) + k * nu + i]](const K &u) { return factor * u; });
              Wrapper<K>::template omatcopy<'C'>(diff, diff, *save + activeSet[nu] * (m[0] + 1), ldh, B + k + k * (dim + 1), dim + 1);
              Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &k, &row, &(Wrapper<K>::d_1), *save + activeSet[nu] * (m[0] + 1), &ldh, B + k, &row,
                            &(Wrapper<K>::d_0), *H + k + 1 + activeSet[nu] * (m[0] + 1), &ldh);
              Wrapper<K>::template omatcopy<'N'>(k, diff, *H + k + 1 + activeSet[nu] * (m[0] + 1), ldh, B + k, dim + 1);
              Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &k, &k, &(Wrapper<K>::d_1), H[k] + activeSet[nu] * (m[0] + 1), &ldh, B, &row, &(Wrapper<K>::d_1),
                            B + k, &row);
              for (i = 0; i < k; ++i) Blas<K>::scal(&k, prod + k * active * (m[0] + 1) + k * nu + i, B + i, &row);
            } else {
              row = dim;
              for (i = 0; i < k; ++i) B[static_cast<std::ptrdiff_t>(i) * (dim + 1)] = 1.0;
              int diff = dim - k;
              Wrapper<K>::template omatcopy<'C'>(diff, k, H[k] + activeSet[nu] * (m[0] + 1), ldh, B + k, dim);
              Wrapper<K>::template omatcopy<'C'>(diff, diff, *save + activeSet[nu] * (m[0] + 1), ldh, B + k + k * dim, dim);
            }
            K  *alpha = A + dim * dim;
            int lwork = -1;
            K  *vr    = new K[static_cast<std::size_t>(dim) * dim];
            Lapack<K>::ggev("N", "V", &dim, A, &dim, B, &row, alpha, alpha + 2 * dim, alpha + dim, nullptr, &i_1, nullptr, &dim, alpha, &lwork, nullptr, &info);
            lwork                     = HPDDM::real(*alpha);
            K                  *work  = new K[Wrapper<K>::is_complex ? (lwork + 4 * dim) : lwork];
            underlying_type<K> *rwork = reinterpret_cast<underlying_type<K> *>(work + lwork);
            Lapack<K>::ggev("N", "V", &dim, A, &dim, B, &row, alpha, alpha + 2 * dim, alpha + dim, nullptr, &i_1, vr, &dim, work, &lwork, rwork, &info);
            std::vector<std::pair<unsigned short, HPDDM::complex<underlying_type<K>>>> q;
            q.reserve(dim);
            selectNu(id[3], q, dim, alpha, alpha + 2 * dim, alpha + dim);
            delete[] B;
            delete[] A;
            info = std::accumulate(q.cbegin(), q.cbegin() + k, 0, [](int a, typename decltype(q)::const_reference b) { return a + b.first; });
            for (i = k; info != (k * (k - 1)) / 2 && i < dim; ++i) info += q[i].first;
            int *perm = new int[i];
            std::transform(q.cbegin(), q.cbegin() + i, perm, [](typename decltype(q)::const_reference p) { return p.first + 1; });
            decltype(q)().swap(q);
            Lapack<K>::lapmt(&i_1, &dim, &(info = i), vr, &dim, perm);
            row = diff + 1;
            Blas<K>::gemm("N", "N", &row, &k, &diff, &(Wrapper<K>::d_1), *save + activeSet[nu] * (m[0] + 1), &ldh, vr + k, &dim, &(Wrapper<K>::d_0),
                          *H + k + activeSet[nu] * (m[0] + 1), &ldh);
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B)
              for (i = 0; i < k; ++i) Blas<K>::scal(&k, prod + k * active * (m[0] + 1) + k * nu + i, vr + i, &dim);
            Wrapper<K>::template omatcopy<'N'>(k, k, vr, dim, *H + activeSet[nu] * (m[0] + 1), ldh);
            Blas<K>::gemm("N", "N", &k, &k, &diff, &(Wrapper<K>::d_1), H[k] + activeSet[nu] * (m[0] + 1), &ldh, vr + k, &dim, &(Wrapper<K>::d_1),
                          *H + activeSet[nu] * (m[0] + 1), &ldh);
            row   = dim + 1;
            *perm = -1;
            Lapack<K>::geqrf(&row, &k, nullptr, &ldh, nullptr, work, perm, &info);
            Lapack<K>::mqr("L", "N", &row, &k, &k, nullptr, &ldh, nullptr, nullptr, &row, work + 1, perm, &info);
            delete[] perm;
            lwork = std::max(HPDDM::real(work[0]), HPDDM::real(work[1]));
            delete[] work;
            work         = new K[lwork];
            K *const tau = s;
            Lapack<K>::geqrf(&row, &k, *H + activeSet[nu] * (m[0] + 1), &ldh, tau, work, &lwork, &info);
            const int off = activeSet[nu] * n;
            K *const  z   = v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0] + off;
            if (id[1] != HPDDM_VARIANT_FLEXIBLE) HPDDM_CALL(ops.copyColumns(n, k, U + off, ldv, z, ldv));
            Blas<K>::trsm("R", "U", "N", "N", &dim, &k, &(Wrapper<K>::d_1), *H + activeSet[nu] * (m[0] + 1), &ldh, vr, &dim);
            HPDDM_CALL(ops.blockProduct(n, dim, k, K(1), z, vr, dim, K(), U + off, ldv, ldv));
            if (id[1] != HPDDM_VARIANT_FLEXIBLE) HPDDM_CALL(ops.copyColumns(n, k, C + off, ldv, *v + off, ldv));
            HPDDM_CALL(formRecycleImage(n, row, k, *H + activeSet[nu] * (m[0] + 1), ldh, tau, work, lwork, *v + off, ldv, C + off, ldv, ops, recycleWork));
            delete[] work;
            delete[] vr;
          }
        }
        delete[] prod;
        delete[] activeSet;
      }
    }
    return 0;
  };
  HPDDM_CALL((restartedGMRES<HPDDM_KRYLOV_METHOD_GCRODR, excluded>(A, b, x, n, mu, comm, m, id, HPDDM_IT(j, A), HPDDM_TOL(tol, A), v, Ax, s, norm, ops, step,
                                                                   update, U, k, last)));
#if !HPDDM_PETSC
  if (HPDDM_IT(j, A) != 0 && HPDDM_IT(j, A) != HPDDM_MAX_IT(m[1], A) + 1 && id[4] / 4) (*Option::get())[A.prefix("recycle_same_system")] += 1;
  convergence<4>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A));
#endif
  A.end(allocate);
  HPDDM_CALL(ops.release(vectors));
  delete[] s;
  delete[] *save;
  delete[] H;
  return HPDDM_RET(std::min(HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A)));
}
template <bool excluded, class Operator, class K, class Operations>
inline int IterativeMethod::BGCRODR(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm, Operations &&ops, bool recycle)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol[2];
  int                k = 0;
  unsigned short     j, m[3];
  char               id[5];
  if (recycle) options<5>(A, tol, &k, m, id);
  else options<1>(A, tol, nullptr, m, id);
#else
  PetscReal      *tol = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->rcntl;
  int             k   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->icntl[0];
  unsigned short *m   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int            requested   = k;
  const unsigned short enlargement = m[1];
  if (recycle && (k <= 0 || m[0] <= 1)) {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (id[0]) std::cout << "WARNING -- please choose a positive number of Ritz vectors to compute, now switching to BGMRES" << std::endl;
#endif
    recycle = false;
  }
  const int n                       = excluded ? 0 : A.getDof();
  int       ldh                     = mu * (m[0] + 1);
  K **const H                       = new K *[m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 4 : 3) + 1];
  K **const save                    = H + m[0];
  *save                             = recycle ? new K[static_cast<std::size_t>(ldh) * mu * m[0]]() : nullptr;
  K **const                       v = save + m[0];
  int                             info;
  int                             N   = 2 * mu;
  const underlying_type<K> *const d   = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  int                             ldv = mu * n;
  K                              *U = recycle ? reinterpret_cast<K *>(A.storage()) : nullptr, *C = nullptr;
  if (U) {
    std::pair<unsigned short, unsigned short> storage = A.k();
    if (storage.second * storage.first < mu) {
      const_cast<Operator &>(A).destroy();
      U = nullptr;
    } else {
      k = std::min<int>(m[0] - 1, storage.first >= mu ? storage.second : (storage.second * storage.first) / mu);
      C = U + storage.first * storage.second * n;
    }
  }
  const int lwork      = mu * ldh;
  const int vBlocks    = m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1;
  *H                   = new K[mu * ((m[0] + 1) * ldh + 2 * m[0]) + lwork + (Wrapper<K>::is_complex ? (mu + 1) / 2 : mu)];
  const int workBlocks = id[1] == HPDDM_VARIANT_RIGHT ? 2 : 1;
  const int qrBlocks   = U && d && id[4] / 4 == 0 ? 1 + workBlocks * k : 0;
  HPDDM_CALL(ops.allocate(*v, std::max<std::size_t>(1, static_cast<std::size_t>(ldv) * std::max(vBlocks + workBlocks, qrBlocks))));
  K *const                  Ax   = *v + static_cast<std::size_t>(ldv) * vBlocks;
  K *const                  s    = *H + m[0] * mu * ldh;
  K *const                  tau  = s + mu * ldh;
  K *const                  work = tau + m[0] * N;
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(work + lwork);
  std::vector<K>            recycleWork;
  bool                      allocate;
  underlying_type<K>       *rhs = reinterpret_cast<underlying_type<K> *>(s);
  HPDDM_CALL(initializeNorm<excluded>(A, id[1], b, x, *v, n, Ax, rhs, mu, allocate, ops, enlargement));
  HPDDM_IT(j, A)      = 1;
  short      dim      = mu * m[0];
  int *const piv      = static_cast<underlying_type<K>>(tol[0]) < underlying_type<K>(-0.9) ? nullptr : new int[mu];
  int        deflated = -1;
#if HPDDM_PETSC
  PetscReal previousNorm = -1.0;
#endif
  while (HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[2], A)) {
    if (HPDDM_IT(j, A) == 1 && HPDDM_GUESS_ZERO(A)) {
      if (id[1] != HPDDM_VARIANT_LEFT) HPDDM_CALL(ops.copy(n * mu, b, *v));
    } else {
      HPDDM_CALL(computeResidual<excluded>(A, id[1], b, x, *v, n, mu, Ax, ops));
    }
    if (rhs) {
      // Reduce the RHS and initial residual norms together before projecting onto the recycle space.
      const int                 nrhs    = mu / enlargement;
      underlying_type<K> *const initial = !HPDDM_PETSC && U ? rhs + nrhs : nullptr;
      if (initial) {
        if (enlargement > 1) HPDDM_CALL(ops.sumColumns(n, enlargement, *v, Ax));
        HPDDM_CALL(ops.normSquared(n, enlargement > 1 ? Ax : *v, initial, nrhs, d));
      }
      ignore(
        MPI_Allreduce(MPI_IN_PLACE, rhs, initial ? 2 * nrhs : nrhs, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      for (int nu = 0; nu < nrhs; ++nu) {
        norm[nu] = HPDDM::sqrt(rhs[nu]);
        if (norm[nu] < underlying_type<K>(HPDDM_EPS)) norm[nu] = 1.0;
      }
      if (initial && mu == checkBlockConvergence<5>(0, 0, HPDDM_TOL(tol[1], A), mu, mu, norm, initial, 0, initial, enlargement)) {
        HPDDM_IT(j, A) = 0;
        break;
      }
      rhs = nullptr; // Rejecting a rank-deficient recycle space can restart the loop at iteration one.
    }
    if (HPDDM_IT(j, A) == 1 && U) {
      K        *pt;
      const int bK = mu * k;
      if (id[1] == HPDDM_VARIANT_RIGHT) {
        pt = *v + ldv;
        if (id[4] / 4 == 0) HPDDM_CALL(A.template apply<excluded>(U, pt, bK, C));
      } else pt = U;
      if (id[4] / 4 == 0) {
        if (id[1] == HPDDM_VARIANT_LEFT) {
          if (!excluded) HPDDM_CALL(A.GMV(pt, *v + ldv, bK));
          HPDDM_CALL(A.template apply<excluded>(*v + ldv, C, bK));
        } else if (!excluded) HPDDM_CALL(A.GMV(pt, C, bK));
        int rank;
        HPDDM_CALL(factorQR((id[2] >> 2) & 7, n, bK, C, *save, d, *v + ldv * (id[1] == HPDDM_VARIANT_RIGHT ? (k + 1) : 1), comm, ops, rank));
        if (!recycleFullRank(rank, bK, *save)) {
          const_cast<Operator &>(A).destroy();
          C = U = nullptr;
          k     = requested;
          std::fill_n(*save, bK * bK, K());
          continue;
        }
        HPDDM_CALL(ops.rightSolve(n, bK, *save, bK, U));
      }
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      HPDDM_CALL(blockOrthogonalization(id[2] & 3, n, k, mu, C, *v, *H, ldh, d, Ax, work, comm, ops));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      if (id[4] / 4 == 0) {
        if (id[1] == HPDDM_VARIANT_RIGHT) Blas<K>::trsm("L", "U", "N", "N", &bK, &mu, &(Wrapper<K>::d_1), *save, &bK, *H, &ldh);
        std::fill_n(*save, bK * bK, K());
      }
      if (id[1] != HPDDM_VARIANT_RIGHT || id[4] / 4 == 0) {
        HPDDM_CALL(ops.blockProduct(n, bK, mu, K(1), pt, *H, ldh, K(1), x));
      } else {
        HPDDM_CALL(ops.blockProduct(n, bK, mu, K(1), U, *H, ldh, K(0), Ax));
        HPDDM_CALL(A.template apply<excluded>(Ax, pt, mu));
        HPDDM_CALL(ops.axpby(ldv, K(1), pt, K(1), x));
      }
    }
    const bool pivoted = piv != nullptr;
    HPDDM_CALL(factorQR((id[2] >> 2) & 7, n, mu, *v, s, d, Ax, comm, ops, N, piv, static_cast<underlying_type<K>>(tol[0])));
    if (N == 0) {
#if HPDDM_PETSC
      bool zero;
      HPDDM_CALL(ops.isZero(n * mu, *v, comm, zero));
      if (zero) {
        A.ksp_->rnorm = PetscReal();
        PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
        PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
        A.ksp_->reason = KSP_CONVERGED_HAPPY_BREAKDOWN;
      } else A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
      HPDDM_IT(j, A) = 0;
      break;
    }
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (recycle) diagonal<5>(id[0], s, mu, tol[0], piv);
    else diagonal<1>(id[0], s, mu, tol[0], piv);
#endif
#if HPDDM_PETSC
    if (HPDDM_IT(j, A) == 1) {
      if (enlargement > 1) {
        std::fill_n(work, N, K());
        for (int j = 0; j < mu; ++j) {
          const int length = std::min(N, j + 1);
          Blas<K>::axpy(&length, &(Wrapper<K>::d_1), s + j * mu, &i_1, work, &i_1);
        }
        A.ksp_->rnorm = static_cast<PetscReal>(Blas<K>::nrm2(&N, work, &i_1));
      } else {
        A.ksp_->rnorm = static_cast<PetscReal>(HPDDM::abs(s[0]));
        for (unsigned short nu = 1; nu < mu; ++nu)
          A.ksp_->rnorm = std::max(A.ksp_->rnorm, PetscReal(HPDDM::abs(s[static_cast<std::ptrdiff_t>(nu) * (mu + 1)])));
      }
      PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
      PetscCall(KSPMonitor(A.ksp_, 0, A.ksp_->rnorm));
      if (!pivoted && N != mu) A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
      else PetscCall((*A.ksp_->converged)(A.ksp_, 0, A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
      if (A.ksp_->reason) {
        HPDDM_IT(j, A) = 0;
        break;
      }
    }
#endif
    if (pivoted && enlargement <= 1) Lapack<underlying_type<K>>::lapmt(&i_1, &i_1, &mu, norm, &i_1, piv);
    if (N != mu) {
      int nrhs = mu - N;
      Lapack<K>::trtrs("U", "N", "N", &N, &nrhs, s, &mu, s + N * mu, &mu, &info);
#if HPDDM_PETSC
      PetscCall(PetscInfo(A.ksp_, "HPDDM: Deflating %d out of %d RHS\n", mu - N, mu));
#endif
    }
    if (N != deflated) {
      if (U && N != (deflated == -1 ? mu : deflated)) {
        const_cast<Operator &>(A).destroy();
        U = C = nullptr;
        k     = requested;
      }
      deflated = N;
      dim      = deflated * (HPDDM_IT(j, A) - 1 + m[0] > HPDDM_MAX_IT(m[2], A) ? HPDDM_MAX_IT(m[2], A) - HPDDM_IT(j, A) + 1 : m[0]);
      ldh      = deflated * (m[0] + 1);
      ldv      = deflated * n;
      for (unsigned short i = 1; i < m[0]; ++i) {
        H[i] = *H + i * deflated * ldh;
        if (recycle) save[i] = *save + i * deflated * ldh;
      }
      for (unsigned short i = 1; i < m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1; ++i) v[i] = *v + i * ldv;
    }
    N *= 2;
    std::fill_n(tau, m[0] * N, K());
    Wrapper<K>::template imatcopy<'N'>(mu, mu, s, mu, ldh);
    std::fill(*H, s, K());
    if (U) {
      for (unsigned short i = 0; i < mu; ++i) std::copy_n(s + i * ldh, deflated, s + i * ldh + deflated * k);
      HPDDM_CALL(ops.copy(ldv, *v, v[k]));
    }
    unsigned short i = (U ? k : 0);
    for (unsigned short nu = 0; nu < deflated; ++nu) std::fill(s + i * deflated + nu * (ldh + 1) + 1, s + (nu + 1) * ldh, K());
    if (HPDDM_IT(j, A) == 1 && U) HPDDM_CALL(ops.copy(k * ldv, C, *v));
    while (i < m[0] && HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[2], A)) {
      HPDDM_CALL(applyArnoldiOperator<excluded>(A, id[1], v, i, m[0], deflated, Ax));
      if (U) {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
        HPDDM_CALL(blockOrthogonalization(id[2] & 3, n, k, deflated, C, v[i + 1], H[i], ldh, d, Ax, work, comm, ops));
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      }
      bool breakdown;
      HPDDM_CALL(BlockArnoldi(id[2], m[0], H, v, tau, s, lwork, n, i++, deflated, d, Ax, work, comm, ops, breakdown, recycle ? save : nullptr, U ? k : 0));
      if (breakdown) {
        dim = deflated * (i - 1);
        i = HPDDM_IT(j, A) = 0;
        break;
      }
      bool converged = (mu == checkBlockConvergence<5>(id[0], HPDDM_IT(j, A), HPDDM_TOL(tol[1], A), mu, deflated, norm, s + deflated * i, ldh, work,
                                                       enlargement, recycle, s));
#if HPDDM_PETSC
      A.ksp_->rnorm = static_cast<PetscReal>(
        *std::max_element(reinterpret_cast<underlying_type<K> *>(work), reinterpret_cast<underlying_type<K> *>(work) + (enlargement > 1 ? 1 : deflated)));
      PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
      PetscCall(KSPMonitor(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm));
      PetscCall((*A.ksp_->converged)(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
      if (A.ksp_->reason) converged = true;
      else if (A.ksp_->converged == KSPConvergedSkip || (enlargement > 1 && A.ksp_->converged == KSPConvergedDefault)) converged = false;
#endif
      if (converged) {
        dim = deflated * i;
        i   = 0;
        break;
      }
      ++HPDDM_IT(j, A);
    }
    bool converged;
    if (HPDDM_IT(j, A) != HPDDM_MAX_IT(m[2], A) + 1 && i == m[0]) {
      converged = false;
      if (pivoted && enlargement <= 1) Lapack<underlying_type<K>>::lapmt(&i_0, &i_1, &mu, norm, &i_1, piv);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
      if (id[0] > 1) {
        if (recycle) std::cout << "BGCRODR restart(" << m[0] << ", " << k << ")" << std::endl;
        else std::cout << "BGMRES restart(" << m[0] << ")" << std::endl;
      }
#endif
    } else {
      if (i == 0 && HPDDM_IT(j, A) == 0) break;
      converged = true;
      if (HPDDM_IT(j, A) == HPDDM_MAX_IT(m[2], A) + 1) dim = deflated * i;
    }
    if (pivoted && deflated != mu) HPDDM_CALL(ops.permute(true, n, mu, x, piv, Ax));
    HPDDM_CALL(updateSolRecycling<excluded>(A, id[1], n, x, H, s, v, s, C, U, &dim, k, mu, Ax, comm, ldh, ops, recycleWork, deflated, piv));
    if (pivoted && deflated != mu) HPDDM_CALL(ops.permute(false, n, mu, x, piv, Ax));
    if (recycle
#if !HPDDM_PETSC
        && id[4] / 4 <= 1
#endif
    ) {
#if defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES)
      PetscBool   symmetric = PETSC_FALSE;
      std::string prefix    = "-";
      prefix += A.prefix() + "ksp_hpddm_recycle_symmetric";
      PetscCall(PetscOptionsGetBool(nullptr, nullptr, prefix.c_str(), &symmetric, nullptr));
#else
      constexpr bool symmetric = false;
#endif
      const int blocks = dim / deflated - (U ? k : 0);
      for (i = 0; i < blocks; ++i)
        for (unsigned short nu = 0; nu < deflated; ++nu) std::fill(save[i] + nu * ldh + (i + 1) * deflated + nu + 1, save[i] + (nu + 1) * ldh, K());
      if (!U) {
        k = std::min(k, blocks);
        U = IterativeMethod::allocate<K>(A, n, deflated, k);
        C = U + k * ldv;
        {
          const int dim = blocks * deflated;
          std::fill_n(s, deflated * ldh, K());
          if (!symmetric) {
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &deflated, &deflated, &deflated, &(Wrapper<K>::d_1), save[blocks - 1] + dim, &ldh, save[blocks - 1] + dim,
                          &ldh, &(Wrapper<K>::d_0), s + dim - deflated, &ldh);
            Lapack<K>::trtrs("U", &(Wrapper<K>::transc), "N", &dim, &deflated, *H, &ldh, s, &ldh, &info);
            for (i = blocks; i-- > 0;)
              Lapack<K>::mqr("L", "N", &N, &deflated, &N, H[i] + i * deflated, &ldh, tau + i * N, s + i * deflated, &ldh, work, &lwork, &info);
          }
          std::copy_n(*save, dim * ldh, *H);
          if (!symmetric)
            for (i = 0; i < deflated; ++i) Blas<K>::axpy(&dim, &(Wrapper<K>::d_1), s + i * ldh, &i_1, H[blocks - 1] + i * ldh, &i_1);
          int lwork = -1;
          int row   = dim + deflated;
          int bK    = deflated * k;
#if !(defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES))
          K                  *w     = new K[Wrapper<K>::is_complex ? dim : (2 * dim)];
          K                  *vr    = new K[std::max(2, dim * dim)];
          underlying_type<K> *rwork = Wrapper<K>::is_complex ? new underlying_type<K>[2 * static_cast<std::size_t>(dim)] : nullptr;
          Lapack<K>::geev("N", "V", &dim, nullptr, &ldh, nullptr, nullptr, nullptr, &i_1, nullptr, &dim, vr, &lwork, rwork, &info);
          lwork   = HPDDM::real(*vr);
          K *work = new K[std::max(2, lwork)];
          Lapack<K>::geev("N", "V", &dim, *H, &ldh, w, w + dim, nullptr, &i_1, vr, &dim, work, &lwork, rwork, &info);
          delete[] rwork;
          delete[] work;
          lwork = -1;
#else
          K *work;
#endif
          K query[2];
          Lapack<K>::geqrf(&row, &bK, nullptr, &ldh, nullptr, query, &lwork, &info);
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, nullptr, &ldh, nullptr, nullptr, &row, query + 1, &lwork, &info);
          lwork = std::max(HPDDM::real(query[0]), HPDDM::real(query[1]));
#if !(defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES))
          std::vector<std::pair<unsigned short, HPDDM::complex<underlying_type<K>>>> q;
          q.reserve(dim);
          selectNu(id[3], q, dim, w, w + dim);
          delete[] w;
          info = std::accumulate(q.cbegin(), q.cbegin() + bK, 0, [](int a, typename decltype(q)::const_reference b) { return a + b.first; });
          for (i = bK; info != (bK * (bK - 1)) / 2 && i < dim; ++i) info += q[i].first;
          int *perm = new int[i];
          std::transform(q.cbegin(), q.cbegin() + i, perm, [](typename decltype(q)::const_reference p) { return p.first + 1; });
          decltype(q)().swap(q);
          Lapack<K>::lapmt(&i_1, &dim, &(info = i), vr, &dim, perm);
          delete[] perm;
#else
          K *vr = new K[static_cast<std::size_t>(bK) * dim]();
          if (!loadedKSPSym) {
            PetscCall(PetscDLLibrarySym(PETSC_COMM_SELF, &PetscDLLibrariesLoaded, nullptr, "KSPHPDDM_Internal", (void **)&loadedKSPSym));
            if (!loadedKSPSym)
              PetscCall(
                PetscDLLibrarySym(PETSC_COMM_SELF, &PetscDLLibrariesLoaded, "${PETSC_LIB_DIR}/libhpddm_petsc", "KSPHPDDM_Internal", (void **)&loadedKSPSym));
            PetscCheck(loadedKSPSym, PETSC_COMM_SELF, PETSC_ERR_PLIB, "KSPHPDDM_Internal symbol not found in loaded libhpddm_petsc");
          }
  #if !defined(PETSC_PCHPDDM_MAXLEVELS)
          HPDDM_CALL((*loadedKSPSym)(std::string(A.prefix() + "ksp_hpddm_recycle_").c_str(), comm, 1, static_cast<PetscInt>(dim),
                                     reinterpret_cast<PetscScalar *>(*H), ldh, nullptr, 0, static_cast<PetscInt>(bK), reinterpret_cast<PetscScalar *>(vr),
                                     symmetric));
  #else
          HPDDM_CALL((*loadedKSPSym)(std::string(A.prefix() + "ksp_hpddm_recycle_").c_str(), comm,
                                     static_cast<PetscMPIInt>(reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl[3]), static_cast<PetscInt>(dim),
                                     reinterpret_cast<PetscScalar *>(*H), ldh, nullptr, 0, static_cast<PetscInt>(bK), reinterpret_cast<PetscScalar *>(vr),
                                     symmetric));
  #endif
#endif
          Blas<K>::gemm("N", "N", &row, &bK, &dim, &(Wrapper<K>::d_1), *save, &ldh, vr, &dim, &(Wrapper<K>::d_0), *H, &ldh);
          work = new K[lwork];
          Lapack<K>::geqrf(&row, &bK, *H, &ldh, tau, work, &lwork, &info);
          Blas<K>::trsm("R", "U", "N", "N", &dim, &bK, &(Wrapper<K>::d_1), *H, &ldh, vr, &dim);
          HPDDM_CALL(ops.blockProduct(n, dim, bK, K(1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0], vr, dim, K(0), U));
          delete[] vr;
          HPDDM_CALL(formRecycleImage(n, row, bK, *H, ldh, tau, work, lwork, *v, n, C, n, ops, recycleWork));
          delete[] work;
        }
      } else if (HPDDM_IT(j, A) > m[0] - k) {
        int bK   = deflated * k;
        int diff = dim - bK;
        K  *prod = (id[4] % 4 == HPDDM_RECYCLE_STRATEGY_B || symmetric ? nullptr : new K[static_cast<std::size_t>(bK) * (dim + deflated + 1)]);
        {
          HPDDM_CALL(ops.copy(k * ldv, C, *v));
          K *a = new K[dim * (dim + 2 + !Wrapper<K>::is_complex)];
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric) {
            info = dim + deflated;
            HPDDM_CALL(ops.gram(n, info, bK, *v, U, prod, d, C));
            K *const                  lengths = prod + bK * info;
            underlying_type<K> *const norms   = reinterpret_cast<underlying_type<K> *>(lengths);
            HPDDM_CALL(ops.normSquared(n, U, norms, bK, d));
            for (int j = bK; j-- > 0;) lengths[j] = norms[j];
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, bK * (dim + deflated + 1), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            for (unsigned short nu = 0; nu < bK; ++nu)
              prod[bK * (dim + deflated) + nu] = underlying_type<K>(1.0) / HPDDM::sqrt(HPDDM::real(prod[bK * (dim + deflated) + nu]));
            for (i = 0; i < bK; ++i)
              for (unsigned short j = 0; j < bK; ++j)
                a[j + i * dim] = (i == j ? prod[bK * (dim + deflated) + i] * prod[bK * (dim + deflated) + i] : Wrapper<K>::d_0);
          } else {
            std::fill_n(a, dim * bK, K());
            for (i = 0; i < bK; ++i) a[static_cast<std::ptrdiff_t>(i) * (dim + 1)] = Wrapper<K>::d_1;
          }
          Wrapper<K>::template omatcopy<'N'>(diff, bK, H[k], ldh, a + bK * dim, dim);
          info = dim;
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric)
            for (unsigned short nu = 0; nu < bK; ++nu) Blas<K>::scal(&diff, prod + bK * (dim + deflated) + nu, a + bK * dim + nu, &info);
          Wrapper<K>::template omatcopy<'C'>(diff, bK, a + bK * dim, info, a + bK, info);
          int row = diff + deflated;
          Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &diff, &bK, &(Wrapper<K>::d_1), H[k], &ldh, H[k], &ldh, &(Wrapper<K>::d_0), a + bK * dim + bK,
                        &info);
          Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &diff, &row, &(Wrapper<K>::d_1), *save, &ldh, *save, &ldh, &(Wrapper<K>::d_1), a + bK * dim + bK,
                        &info);
          K *B = new K[static_cast<std::size_t>(deflated) * m[0] * (dim + deflated)]();
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric) {
            row = dim + deflated;
            for (i = 0; i < bK; ++i)
              std::transform(prod + i * (dim + deflated), prod + (i + 1) * (dim + deflated), B + i * (dim + deflated),
                             [factor = prod[bK * (dim + deflated) + i]](const K &u) { return factor * u; });
            Wrapper<K>::template omatcopy<'C'>(diff, diff, *save, ldh, B + bK + bK * row, row);
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &bK, &row, &(Wrapper<K>::d_1), *save, &ldh, B + bK, &row, &(Wrapper<K>::d_0),
                          *H + deflated * (k + 1), &ldh);
            Wrapper<K>::template omatcopy<'N'>(bK, diff, *H + deflated * (k + 1), ldh, B + bK, row);
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &diff, &bK, &bK, &(Wrapper<K>::d_1), H[k], &ldh, B, &row, &(Wrapper<K>::d_1), B + bK, &row);
            for (i = 0; i < bK; ++i) Blas<K>::scal(&bK, prod + bK * (dim + deflated) + i, B + i, &row);
          } else {
            if (symmetric) {
              for (i = bK; i < dim; ++i) B[static_cast<std::ptrdiff_t>(i) * (dim + 1)] = 1.0;
              HPDDM_CALL(ops.gram(n, bK, bK, U, U, B, d, C));
              ignore(MPI_Allreduce(MPI_IN_PLACE, B, bK * bK, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
              Wrapper<K>::template imatcopy<'N'>(bK, bK, B, bK, dim);
              for (i = 0; i < bK; ++i) std::fill(B + bK + i * dim, B + (i + 1) * dim, K());
            } else {
              for (i = 0; i < bK; ++i) B[static_cast<std::ptrdiff_t>(i) * (dim + 1)] = 1.0;
              Wrapper<K>::template omatcopy<'C'>(diff, bK, H[k], ldh, B + bK, dim);
              Wrapper<K>::template omatcopy<'C'>(diff, diff, *save, ldh, B + bK + bK * dim, dim);
            }
            row = dim;
          }
          int lwork = -1;
          int bDim  = dim;
#if !(defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES))
          K *alpha = a + dim * dim;
          K *vr    = new K[static_cast<std::size_t>(dim) * dim];
          Lapack<K>::ggev("N", "V", &bDim, a, &bDim, B, &row, alpha, alpha + 2 * bDim, alpha + bDim, nullptr, &i_1, nullptr, &bDim, alpha, &lwork, nullptr,
                          &info);
          lwork                     = HPDDM::real(*alpha);
          K                  *work  = new K[Wrapper<K>::is_complex ? (lwork + 4 * bDim) : lwork];
          underlying_type<K> *rwork = reinterpret_cast<underlying_type<K> *>(work + lwork);
          Lapack<K>::ggev("N", "V", &bDim, a, &bDim, B, &row, alpha, alpha + 2 * bDim, alpha + bDim, nullptr, &i_1, vr, &bDim, work, &lwork, rwork, &info);
          std::vector<std::pair<unsigned short, HPDDM::complex<underlying_type<K>>>> q;
          q.reserve(bDim);
          selectNu(id[3], q, bDim, alpha, alpha + 2 * bDim, alpha + bDim);
          info = std::accumulate(q.cbegin(), q.cbegin() + bK, 0, [](int a, typename decltype(q)::const_reference b) { return a + b.first; });
          for (i = bK; info != (bK * (bK - 1)) / 2 && i < bDim; ++i) info += q[i].first;
          int *perm = new int[i];
          std::transform(q.cbegin(), q.cbegin() + i, perm, [](typename decltype(q)::const_reference p) { return p.first + 1; });
          decltype(q)().swap(q);
          Lapack<K>::lapmt(&i_1, &bDim, &(info = i), vr, &bDim, perm);
          delete[] perm;
          delete[] work;
#else
          K *vr = new K[static_cast<std::size_t>(bK) * dim]();
          if (!loadedKSPSym) { // LCOV_EXCL_START
            PetscCall(PetscDLLibrarySym(PETSC_COMM_SELF, &PetscDLLibrariesLoaded, nullptr, "KSPHPDDM_Internal", (void **)&loadedKSPSym));
            if (!loadedKSPSym)
              PetscCall(
                PetscDLLibrarySym(PETSC_COMM_SELF, &PetscDLLibrariesLoaded, "${PETSC_LIB_DIR}/libhpddm_petsc", "KSPHPDDM_Internal", (void **)&loadedKSPSym));
            PetscCheck(loadedKSPSym, PETSC_COMM_SELF, PETSC_ERR_PLIB, "KSPHPDDM_Internal symbol not found in loaded libhpddm_petsc");
          } // LCOV_EXCL_STOP
  #if !defined(PETSC_PCHPDDM_MAXLEVELS)
          HPDDM_CALL((*loadedKSPSym)(std::string(A.prefix() + "ksp_hpddm_recycle_").c_str(), comm, 1, static_cast<PetscInt>(bDim),
                                     reinterpret_cast<PetscScalar *>(a), bDim, reinterpret_cast<PetscScalar *>(B), row, static_cast<PetscInt>(bK),
                                     reinterpret_cast<PetscScalar *>(vr), symmetric));
  #else
          HPDDM_CALL((*loadedKSPSym)(std::string(A.prefix() + "ksp_hpddm_recycle_").c_str(), comm,
                                     static_cast<PetscMPIInt>(reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl[3]), static_cast<PetscInt>(bDim),
                                     reinterpret_cast<PetscScalar *>(a), bDim, reinterpret_cast<PetscScalar *>(B), row, static_cast<PetscInt>(bK),
                                     reinterpret_cast<PetscScalar *>(vr), symmetric));
  #endif
          K *work;
#endif
          delete[] B;
          delete[] a;
          row = diff + deflated;
          Blas<K>::gemm("N", "N", &row, &bK, &diff, &(Wrapper<K>::d_1), *save, &ldh, vr + bK, &bDim, &(Wrapper<K>::d_0), *H + bK, &ldh);
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric)
            for (i = 0; i < bK; ++i) Blas<K>::scal(&bK, prod + bK * (dim + deflated) + i, vr + i, &bDim);
          Wrapper<K>::template omatcopy<'N'>(bK, bK, vr, bDim, *H, ldh);
          Blas<K>::gemm("N", "N", &bK, &bK, &diff, &(Wrapper<K>::d_1), H[k], &ldh, vr + bK, &bDim, &(Wrapper<K>::d_1), *H, &ldh);
          row   = dim + deflated;
          lwork = -1;
          K query[2];
          Lapack<K>::geqrf(&row, &bK, nullptr, &ldh, nullptr, query, &lwork, &info);
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, nullptr, &ldh, nullptr, nullptr, &row, query + 1, &lwork, &info);
          lwork = std::max(HPDDM::real(query[0]), HPDDM::real(query[1]));
          work  = new K[lwork];
          Lapack<K>::geqrf(&row, &bK, *H, &ldh, tau, work, &lwork, &info);
          if (d) HPDDM_CALL(ops.copy(k * ldv, *v, C));
          K *const basis = v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0];
          if (id[1] != HPDDM_VARIANT_FLEXIBLE) HPDDM_CALL(ops.copy(k * ldv, U, basis));
          Blas<K>::trsm("R", "U", "N", "N", &bDim, &bK, &(Wrapper<K>::d_1), *H, &ldh, vr, &bDim);
          HPDDM_CALL(ops.blockProduct(n, bDim, bK, K(1), basis, vr, bDim, K(0), U));
          if (id[1] != HPDDM_VARIANT_FLEXIBLE) HPDDM_CALL(ops.copy(k * ldv, C, *v));
          HPDDM_CALL(formRecycleImage(n, row, bK, *H, ldh, tau, work, lwork, *v, n, C, n, ops, recycleWork));
          delete[] work;
          delete[] vr;
        }
        delete[] prod;
      }
    }
    if (U && enlargement > 1) {
      // Splitting a localized RHS can leave the recycled images poorly orthogonal after projection.
      const int columns = deflated * k;
      int       rank;
      HPDDM_CALL(factorQR(HPDDM_QR_CHOLQR, n, columns, C, *H, d, *v, comm, ops, rank));
      if (recycleFullRank(rank, columns, *H)) HPDDM_CALL(ops.rightSolve(n, columns, *H, columns, U));
      else {
        const_cast<Operator &>(A).destroy();
        U = C = nullptr;
      }
    }
#if HPDDM_PETSC
    if (enlargement > 1 && A.ksp_->converged == KSPConvergedDefault && (A.ksp_->reason == KSP_CONVERGED_RTOL || A.ksp_->reason == KSP_CONVERGED_ATOL)) {
      // An enlarged basis can lose orthogonality. Verify the summed solution and restart while its residual decreases.
      underlying_type<K> trueNorm;
      HPDDM_CALL(ops.sumColumns(n, mu, x, *v));
      HPDDM_CALL(ops.sumColumns(n, mu, b, *v + n));
      HPDDM_CALL(computeResidual<excluded>(A, id[1], *v + n, *v, Ax, n, 1, Ax + n, ops));
      HPDDM_CALL(ops.normSquared(n, Ax, &trueNorm, 1, d));
      ignore(MPI_Allreduce(MPI_IN_PLACE, &trueNorm, 1, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      A.ksp_->rnorm = static_cast<PetscReal>(HPDDM::sqrt(trueNorm));
      PetscCall(KSPConvergedDefault(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
      if (A.ksp_->reason <= 0 && U) {
        const_cast<Operator &>(A).destroy();
        U = C = nullptr;
      }
      if (A.ksp_->reason == KSP_CONVERGED_ITERATING) {
        if (HPDDM_IT(j, A) < HPDDM_MAX_IT(m[2], A) && (previousNorm < PetscReal() || A.ksp_->rnorm < previousNorm)) {
          previousNorm = A.ksp_->rnorm;
          deflated     = -1;
          ++HPDDM_IT(j, A);
          continue;
        }
        A.ksp_->reason = HPDDM_IT(j, A) < HPDDM_MAX_IT(m[2], A) ? KSP_DIVERGED_BREAKDOWN : KSP_DIVERGED_ITS;
      }
    }
#endif
    if (converged) break;
  }
#if !HPDDM_PETSC
  if (recycle && HPDDM_IT(j, A) != 0 && HPDDM_IT(j, A) != HPDDM_MAX_IT(m[2], A) + 1 && id[4] / 4) (*Option::get())[A.prefix("recycle_same_system")] += 1;
#endif
  delete[] piv;
  A.end(allocate);
  HPDDM_CALL(ops.release(*v));
  delete[] *H;
  delete[] *save;
  delete[] H;
  if (HPDDM_IT(j, A) != 0 || deflated == -1) {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (recycle) convergence<5>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[2], A));
    else convergence<1>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[2], A));
#endif
    return HPDDM_RET(std::min(HPDDM_IT(j, A), HPDDM_MAX_IT(m[2], A)));
  } else {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
    return HPDDM_RET(recycle ? GCRODR<excluded>(A, b, x, mu, comm, ops) : GMRES<excluded>(A, b, x, mu, comm, ops));
  }
}
} // namespace HPDDM
