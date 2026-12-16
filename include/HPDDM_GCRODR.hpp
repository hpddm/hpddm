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
template <bool excluded, class Operator, class K>
inline int IterativeMethod::GCRODR(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm)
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
    return GMRES<excluded>(A, b, x, mu, comm);
  }
  const int n                         = excluded ? 0 : A.getDof();
  const int ldh                       = mu * (m[0] + 1);
  K **const H                         = new K *[m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 4 : 3) + 1];
  K **const save                      = H + m[0];
  *save                               = new K[static_cast<std::size_t>(ldh) * m[0]];
  K **const                       v   = save + m[0];
  const underlying_type<K> *const d   = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  const int                       ldv = mu * n;
  K                              *U = reinterpret_cast<K *>(A.storage()), *C = nullptr;
  if (U) {
    const std::pair<unsigned short, unsigned short> storage = A.k();
    k                                                       = std::min<int>(storage.second, m[0] - 1);
    if (storage.first != mu || storage.second != k) {
      const std::size_t    ld = static_cast<std::size_t>(storage.first) * n, rows = id[4] / 4 ? 2 * k : k, size = rows * ldv;
      std::unique_ptr<K[]> work(new K[size]);
      for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t src = i < static_cast<std::size_t>(k) ? i : i - k + storage.second;
        for (unsigned short nu = 0; nu < mu; ++nu)
          std::copy_n(U + static_cast<std::ptrdiff_t>(nu % storage.first) * n + src * ld, n, work.get() + static_cast<std::ptrdiff_t>(nu) * n + i * ldv);
      }
      U = IterativeMethod::allocate<K>(A, n, mu, k);
      std::copy_n(work.get(), size, U);
    }
    C = U + k * ldv;
  }
  K *const s = new K[mu * ((m[0] + 1) * (m[0] + 1) + n * ((id[1] == HPDDM_VARIANT_RIGHT ? 3 : 2) + m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1)) +
                           (!Wrapper<K>::is_complex ? m[0] + 1 : (m[0] + 2) / 2)) +
                     (d && U && id[1] == HPDDM_VARIANT_RIGHT && id[4] / 4 == 0 ? n * std::max(k - mu * (m[0] - k + 2), 0) : 0)];
  *H         = s + ldh;
  for (unsigned short i = 1; i < m[0]; ++i) {
    H[i]    = *H + i * ldh;
    save[i] = *save + i * ldh;
  }
  *v = *H + m[0] * ldh;
  for (unsigned short i = 1; i < m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1; ++i) v[i] = *v + i * ldv;
  K *const     Ax           = *v + (m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1) * ldv;
  short *const hasConverged = new short[mu];
#if HPDDM_PETSC
  std::unique_ptr<PetscReal[]> residual(new PetscReal[mu]);
  std::unique_ptr<K[]>         last(new K[ldv]());
  const PetscBool             *locked = nullptr;
#endif
  std::fill_n(hasConverged, mu, -m[0]);
  int info;
  HPDDM_IT(j, A)                 = 1;
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(
    Ax + (id[1] == HPDDM_VARIANT_RIGHT ? 2 : 1) * ldv +
    (d && U && id[1] == HPDDM_VARIANT_RIGHT && id[4] / 4 == 0 ? n * std::max(k - mu * (m[0] - k + 2), 0) : 0));
  underlying_type<K> *const sn = norm + mu;
  bool                      allocate;
  HPDDM_CALL(initializeNorm<excluded>(A, id[1], b, x, *v, n, Ax, norm, mu, 1, allocate));
  while (HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[1], A) || (HPDDM_PETSC && HPDDM_IT(j, A) == 1)) {
    unsigned short i = (U ? k : 0);
    if (HPDDM_IT(j, A) == 1 && HPDDM_GUESS_ZERO(A)) {
      if (id[1] != HPDDM_VARIANT_LEFT) std::copy_n(b, ldv, v[i]);
      else if (i) std::copy_n(*v, ldv, v[i]);
    } else {
      if (!excluded) {
        HPDDM_CALL(A.GMV(x, id[1] == HPDDM_VARIANT_LEFT ? Ax : v[i], mu));
        Blas<K>::axpby(ldv, 1.0, b, 1, -1.0, id[1] == HPDDM_VARIANT_LEFT ? Ax : v[i], 1);
      }
      if (id[1] == HPDDM_VARIANT_LEFT) HPDDM_CALL(A.template apply<excluded>(Ax, v[i], mu));
    }
    if (HPDDM_IT(j, A) == 1 && U) {
      K *pt;
      if (id[1] == HPDDM_VARIANT_RIGHT) {
        pt = *v;
        if (id[4] / 4 == 0) HPDDM_CALL(A.template apply<excluded>(U, pt, mu * k, C));
      } else pt = U;
      if (id[4] / 4 == 0) {
        if (id[1] == HPDDM_VARIANT_LEFT) {
          if (!excluded) HPDDM_CALL(A.GMV(pt, *v, mu * k));
          HPDDM_CALL(A.template apply<excluded>(*v, C, mu * k));
        } else if (!excluded) HPDDM_CALL(A.GMV(pt, C, mu * k));
        if (QR<excluded>((id[2] >> 2) & 7, n, k, C, *save, k, d, *v + (id[1] == HPDDM_VARIANT_RIGHT ? ldv * (i + 1) : 0), comm, true, mu, *H) != k) {
          const_cast<Operator &>(A).destroy();
          U = C = nullptr;
          k     = requested;
          if (id[1] == HPDDM_VARIANT_LEFT && HPDDM_GUESS_ZERO(A)) std::copy_n(v[i], ldv, *v);
          continue;
        }
        if (!excluded && n) {
          if (id[1] == HPDDM_VARIANT_RIGHT)
            for (unsigned short nu = 0; nu < mu; ++nu) Blas<K>::trsm("R", "U", "N", "N", &n, &k, &(Wrapper<K>::d_1), *save + nu * k * k, &k, pt + nu * n, &ldv);
          for (unsigned short nu = 0; nu < mu; ++nu) Blas<K>::trsm("R", "U", "N", "N", &n, &k, &(Wrapper<K>::d_1), *save + nu * k * k, &k, U + nu * n, &ldv);
        }
      }
#if !HPDDM_PETSC
      if (d)
        for (unsigned short nu = 0; nu < mu; ++nu) {
          sn[nu] = 0.0;
          for (int j = 0; j < n; ++j) sn[nu] += d[j] * HPDDM::norm(v[i][nu * n + j]);
        }
      else
        for (unsigned short nu = 0; nu < mu; ++nu) sn[nu] = HPDDM::real(Blas<K>::dot(&n, v[i] + nu * n, &i_1, v[i] + nu * n, &i_1));
      underlying_type<K> *const initial = reinterpret_cast<underlying_type<K> *>(s);
      ignore(MPI_Allreduce(norm, initial, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      for (int nu = 0; nu < mu; ++nu) {
        const underlying_type<K> rhs = HPDDM::sqrt(initial[nu]);
        const underlying_type<K> res = HPDDM::sqrt(initial[mu + nu]);
        if (res < std::numeric_limits<underlying_type<K>>::epsilon() ||
            (tol > underlying_type<K>() && res / (rhs < underlying_type<K>(HPDDM_EPS) ? underlying_type<K>(1.0) : rhs) <= tol) ||
            (tol < underlying_type<K>() && res <= -tol))
          std::fill_n(v[i] + nu * n, n, K());
      }
#endif
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      orthogonalization<excluded>(id[2] & 3, n, k, mu, C, v[i], H[i], d, Ax, comm);
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      if (id[1] != HPDDM_VARIANT_RIGHT || id[4] / 4 == 0) {
        if (!excluded && n)
          for (unsigned short nu = 0; nu < mu; ++nu)
            Blas<K>::gemv("N", &n, &k, &(Wrapper<K>::d_1), pt + nu * n, &ldv, H[i] + nu, &mu, &(Wrapper<K>::d_1), x + nu * n, &i_1);
      } else {
        if (!excluded && n)
          for (unsigned short nu = 0; nu < mu; ++nu)
            Blas<K>::gemv("N", &n, &k, &(Wrapper<K>::d_1), U + nu * n, &ldv, H[i] + nu, &mu, &(Wrapper<K>::d_0), *v + nu * n, &i_1);
        HPDDM_CALL(A.template apply<excluded>(*v, Ax, mu));
        int tmp = mu * n;
        Blas<K>::axpy(&tmp, &(Wrapper<K>::d_1), Ax, &i_1, x, &i_1);
      }
      std::copy_n(C, k * ldv, *v);
    }
    if (d)
      for (unsigned short nu = 0; nu < mu; ++nu) {
        sn[nu] = 0.0;
        for (int j = 0; j < n; ++j) sn[nu] += d[j] * HPDDM::norm(v[i][nu * n + j]);
      }
    else
      for (unsigned short nu = 0; nu < mu; ++nu) sn[nu] = HPDDM::real(Blas<K>::dot(&n, v[i] + nu * n, &i_1, v[i] + nu * n, &i_1));
    if (HPDDM_IT(j, A) == 1) {
      ignore(MPI_Allreduce(MPI_IN_PLACE, norm, 2 * mu, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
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
    }
#if !HPDDM_PETSC
    if (HPDDM_IT(j, A) == 1) {
      checkConvergence<4>(0, 0, 0, HPDDM_TOL(tol, A), mu, norm, s + i * mu, hasConverged, m[0]);
      if (std::find(hasConverged, hasConverged + mu, -m[0]) == hasConverged + mu) {
        HPDDM_IT(j, A) = 0;
        break;
      }
    }
#endif
    for (unsigned short nu = 0; nu < mu; ++nu) {
      if (hasConverged[nu] == -m[0] && HPDDM::abs(s[mu * i + nu]) != underlying_type<K>())
        std::for_each(v[i] + nu * n, v[i] + (nu + 1) * n, [divisor = s[mu * i + nu]](K &y) { y /= divisor; });
      else {
        std::fill_n(v[i] + nu * n, n, K());
        hasConverged[nu] = 0;
      }
    }
#if HPDDM_PETSC
    if (HPDDM_IT(j, A) == 1) {
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = static_cast<PetscReal>(HPDDM::abs(s[i * mu + nu]));
      PetscCall(initializeConvergence(A.ksp_, mu, norm, residual.get()));
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, 0, residual.get(), &locked));
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (locked[nu]) {
          hasConverged[nu] = 0;
          std::fill_n(v[i] + nu * n, n, K());
        }
      if (A.ksp_->reason || HPDDM_MAX_IT(m[1], A) == 0) {
        HPDDM_IT(j, A) = 0;
        break;
      }
    }
#endif
    while (i < m[0] && HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[1], A)) {
      if (id[1] == HPDDM_VARIANT_LEFT) {
        if (!excluded) HPDDM_CALL(A.GMV(v[i], Ax, mu));
        HPDDM_CALL(A.template apply<excluded>(Ax, v[i + 1], mu));
      } else {
        HPDDM_CALL(A.template apply<excluded>(v[i], id[1] == HPDDM_VARIANT_FLEXIBLE ? v[i + m[0] + 1] : Ax, mu, v[i + 1]));
        if (!excluded) HPDDM_CALL(A.GMV(id[1] == HPDDM_VARIANT_FLEXIBLE ? v[i + m[0] + 1] : Ax, v[i + 1], mu));
      }
      if (U) {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
        orthogonalization<excluded>(id[2] & 3, n, k, mu, C, v[i + 1], H[i], d, Ax, comm);
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      }
      Arnoldi<excluded>(A, id[2], m[0], H, v, s, sn, n, i++, mu, d, Ax, comm, save, U ? k : 0, hasConverged);
#if HPDDM_PETSC
      for (unsigned short nu = 0; nu < mu; ++nu) residual[nu] = hasConverged[nu] != -m[0] ? PetscReal() : static_cast<PetscReal>(HPDDM::abs(s[i * mu + nu]));
      PetscCall(KSPHPDDMConvergenceUpdate_Private(A.ksp_, HPDDM_IT(j, A), residual.get(), &locked));
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (hasConverged[nu] == -m[0] && (locked[nu] || A.ksp_->reason)) {
          hasConverged[nu] = i;
          std::copy_n(v[i] + nu * n, n, last.get() + nu * n);
          std::fill_n(v[i] + nu * n, n, K());
        }
      if (A.ksp_->reason) {
#else
      checkConvergence<4>(id[0], HPDDM_IT(j, A), i, HPDDM_TOL(tol, A), mu, norm, s + i * mu, hasConverged, m[0]);
      if (std::find(hasConverged, hasConverged + mu, -m[0]) == hasConverged + mu) {
#endif
        i += (U ? m[0] - k : m[0]);
        break;
      }
      ++HPDDM_IT(j, A);
    }
    bool converged;
    if (HPDDM_IT(j, A) != HPDDM_MAX_IT(m[1], A) + 1 && i == m[0]) {
      converged = false;
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
      if (id[0] > 1) std::cout << "GCRODR restart(" << m[0] << ", " << k << ")" << std::endl;
#endif
    } else {
      converged = true;
      if (!excluded && HPDDM_IT(j, A) == HPDDM_MAX_IT(m[1], A) + 1) {
        if (i < m[0])
          std::for_each(hasConverged, hasConverged + mu, [i](short &dim) {
            if (dim < 0) dim = i;
          });
      }
    }
#if HPDDM_PETSC
    for (unsigned short nu = 0; nu < mu; ++nu)
      if (hasConverged[nu] > 0 && (locked[nu] || A.ksp_->reason)) std::copy_n(last.get() + nu * n, n, v[hasConverged[nu]] + nu * n);
#endif
    HPDDM_CALL(updateSolRecycling<excluded>(A, id[1], n, x, H, s, v, sn, C, U, hasConverged, k, mu, Ax, comm));
    if (n) {
      for (unsigned short nu = 0; nu < mu; ++nu)
        if (std::abs(hasConverged[nu]) == m[0] && HPDDM::abs(save[m[0] - (U ? k : 0) - 1][m[0] - (U ? k : 0) + nu * (m[0] + 1)]) != underlying_type<K>())
          std::for_each(v[m[0]] + nu * n, v[m[0]] + (nu + 1) * n,
                        [divisor = save[m[0] - (U ? k : 0) - 1][m[0] - (U ? k : 0) + nu * (m[0] + 1)]](K &y) { y /= divisor; });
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
            Lapack<K>::mqr("L", "N", &row, &k, &k, nullptr, &ldh, nullptr, nullptr, &ldh, &h, select, &info);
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
            Blas<K>::gemm("N", "N", &n, &k, &dim, &(Wrapper<K>::d_1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0] + nu * n, &ldv, vr, &dim,
                          &(Wrapper<K>::d_0), U + nu * n, &ldv);
            Blas<K>::gemm("N", "N", &row, &k, &dim, &(Wrapper<K>::d_1), *save + nu * (m[0] + 1), &ldh, vr, &dim, &(Wrapper<K>::d_0), *H + nu * (m[0] + 1),
                          &ldh);
            Lapack<K>::geqrf(&row, &k, *H + nu * (m[0] + 1), &ldh, vr, work, &lwork, &info);
            K *const Q = *save + nu * (m[0] + 1);
            for (std::size_t p = 0; p < k; ++p) {
              K *const column = Q + p * ldh;
              std::fill_n(column, row, K());
              column[p] = K(1.0);
            }
            Lapack<K>::mqr("L", "N", &row, &k, &k, *H + nu * (m[0] + 1), &ldh, vr, Q, &ldh, work, &lwork, &info);
            Blas<K>::gemm("N", "N", &n, &k, &row, &(Wrapper<K>::d_1), *v + nu * n, &ldv, Q, &ldh, &(Wrapper<K>::d_0), C + nu * n, &ldv);
            Blas<K>::trsm("R", "U", "N", "N", &n, &k, &(Wrapper<K>::d_1), *H + nu * (m[0] + 1), &ldh, U + nu * n, &ldv);
            delete[] vr;
            delete[] work;
          }
          for (unsigned short nu = 0; nu < mu; ++nu)
            if (std::abs(hasConverged[nu]) < k) {
              Wrapper<K>::template omatcopy<'N'>(k, n, U + reference * n, ldv, U + nu * n, ldv);
              Wrapper<K>::template omatcopy<'N'>(k, n, C + reference * n, ldv, C + nu * n, ldv);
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
          std::copy_n(C, k * ldv, *v);
          if (id[1] == HPDDM_VARIANT_FLEXIBLE) std::copy_n(v[m[0] + 1], k * ldv, U);
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B) {
            info = m[0] + 1;
            for (unsigned short nu = 0; nu < active; ++nu) {
              if (d) {
                for (i = 0; i < k; ++i) Wrapper<K>::diag(n, d, U + activeSet[nu] * n + i * ldv, C + i * n);
                Blas<K>::gemm(&(Wrapper<K>::transc), "N", &info, &k, &n, &(Wrapper<K>::d_1), *v + activeSet[nu] * n, &ldv, C, &n, &(Wrapper<K>::d_0),
                              prod + k * nu * info, &info);
                for (i = 0; i < k; ++i) prod[k * active * info + k * nu + i] = Blas<K>::dot(&n, U + activeSet[nu] * n + i * ldv, &i_1, C + i * n, &i_1);
              } else {
                Blas<K>::gemm(&(Wrapper<K>::transc), "N", &info, &k, &n, &(Wrapper<K>::d_1), *v + activeSet[nu] * n, &ldv, U + activeSet[nu] * n, &ldv,
                              &(Wrapper<K>::d_0), prod + k * nu * info, &info);
                for (i = 0; i < k; ++i)
                  prod[k * active * info + k * nu + i] = Blas<K>::dot(&n, U + activeSet[nu] * n + i * ldv, &i_1, U + activeSet[nu] * n + i * ldv, &i_1);
              }
            }
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, k * active * (m[0] + 2), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            std::for_each(prod + k * active * (m[0] + 1), prod + k * active * (m[0] + 2),
                          [](K &u) { u = underlying_type<K>(1.0) / HPDDM::sqrt(HPDDM::real(u)); });
            if (d) std::copy_n(*v, k * ldv, C);
          }
          for (unsigned short nu = 0; nu < active; ++nu) {
            int dim = std::abs(hasConverged[activeSet[nu]]);
            for (i = 0; i < dim; ++i) std::fill_n(save[i] + i + 2 + activeSet[nu] * (m[0] + 1), m[0] - i - 1, K());
            K *A = new K[dim * (dim + 2 + !Wrapper<K>::is_complex)];
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B)
              for (i = 0; i < k; ++i) {
                Blas<K>::scal(&n, prod + k * active * (m[0] + 1) + k * nu + i, U + activeSet[nu] * n + i * ldv, &i_1);
                for (unsigned short j = 0; j < k; ++j)
                  A[j + i * dim] = (i == j ? prod[k * active * (m[0] + 1) + k * nu + i] * prod[k * active * (m[0] + 1) + k * nu + i] : Wrapper<K>::d_0);
              }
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
            Wrapper<K>::template omatcopy<'N'>(k, k, vr, dim, *H + activeSet[nu] * (m[0] + 1), ldh);
            if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B)
              for (i = 0; i < k; ++i) Blas<K>::scal(&k, prod + k * active * (m[0] + 1) + k * nu + i, *H + activeSet[nu] * (m[0] + 1) + i, &ldh);
            Blas<K>::gemm("N", "N", &k, &k, &diff, &(Wrapper<K>::d_1), H[k] + activeSet[nu] * (m[0] + 1), &ldh, vr + k, &dim, &(Wrapper<K>::d_1),
                          *H + activeSet[nu] * (m[0] + 1), &ldh);
            row   = dim + 1;
            *perm = -1;
            Lapack<K>::geqrf(&row, &k, nullptr, &ldh, nullptr, work, perm, &info);
            Lapack<K>::mqr("L", "N", &row, &k, &k, nullptr, &ldh, nullptr, nullptr, &ldh, work + 1, perm, &info);
            delete[] perm;
            lwork = std::max(HPDDM::real(work[0]), HPDDM::real(work[1]));
            delete[] work;
            work = new K[lwork];
            Lapack<K>::geqrf(&row, &k, *H + activeSet[nu] * (m[0] + 1), &ldh, s, work, &lwork, &info);
            if (d) Wrapper<K>::template omatcopy<'N'>(k, n, *v + activeSet[nu] * n, ldv, C + activeSet[nu] * n, ldv);
            Wrapper<K>::template omatcopy<'N'>(k, n, U + activeSet[nu] * n, ldv, v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0] + activeSet[nu] * n, ldv);
            Blas<K>::gemm("N", "N", &n, &k, &dim, &(Wrapper<K>::d_1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0] + activeSet[nu] * n, &ldv, vr, &dim,
                          &(Wrapper<K>::d_0), U + activeSet[nu] * n, &ldv);
            Blas<K>::trsm("R", "U", "N", "N", &n, &k, &(Wrapper<K>::d_1), *H + activeSet[nu] * (m[0] + 1), &ldh, U + activeSet[nu] * n, &ldv);
            Wrapper<K>::template omatcopy<'N'>(k, n, C + activeSet[nu] * n, ldv, *v + activeSet[nu] * n, ldv);
            K *const Q = *save + activeSet[nu] * (m[0] + 1);
            for (std::size_t p = 0; p < k; ++p) {
              K *const column = Q + p * ldh;
              std::fill_n(column, row, K());
              column[p] = K(1.0);
            }
            Lapack<K>::mqr("L", "N", &row, &k, &k, *H + activeSet[nu] * (m[0] + 1), &ldh, s, Q, &ldh, work, &lwork, &info);
            Blas<K>::gemm("N", "N", &n, &k, &row, &(Wrapper<K>::d_1), *v + activeSet[nu] * n, &ldv, Q, &ldh, &(Wrapper<K>::d_0), C + activeSet[nu] * n, &ldv);
            delete[] work;
            delete[] vr;
          }
        }
        delete[] prod;
        delete[] activeSet;
      }
    }
    if (converged) break;
  }
#if !HPDDM_PETSC
  if (HPDDM_IT(j, A) != 0 && HPDDM_IT(j, A) != HPDDM_MAX_IT(m[1], A) + 1 && id[4] / 4) (*Option::get())[A.prefix("recycle_same_system")] += 1;
  convergence<4>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A));
#endif
  delete[] hasConverged;
  A.end(allocate);
  delete[] s;
  delete[] *save;
  delete[] H;
  return HPDDM_RET(std::min(HPDDM_IT(j, A), HPDDM_MAX_IT(m[1], A)));
}
template <bool excluded, class Operator, class K>
inline int IterativeMethod::BGCRODR(const Operator &A, const K *const b, K *const x, const int &mu, const MPI_Comm &comm)
{
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
  underlying_type<K> tol[2];
  int                k;
  unsigned short     j, m[3];
  char               id[5];
  options<5>(A, tol, &k, m, id);
#else
  PetscReal      *tol = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->rcntl;
  int             k   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->icntl[0];
  unsigned short *m   = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->scntl;
  char           *id  = reinterpret_cast<KSP_HPDDM *>(A.ksp_->data)->cntl;
#endif
  const int requested = k;
  if (k <= 0) {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    if (id[0]) std::cout << "WARNING -- please choose a positive number of Ritz vectors to compute, now switching to BGMRES" << std::endl;
#endif
    return BGMRES<excluded>(A, b, x, mu, comm);
  }
  const int n                       = excluded ? 0 : A.getDof();
  int       ldh                     = mu * (m[0] + 1);
  K **const H                       = new K *[m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 4 : 3) + 1];
  K **const save                    = H + m[0];
  *save                             = new K[static_cast<std::size_t>(ldh) * mu * m[0]]();
  K **const                       v = save + m[0];
  int                             info;
  int                             N   = 2 * mu;
  const underlying_type<K> *const d   = reinterpret_cast<const underlying_type<K> *>(A.getScaling());
  int                             ldv = mu * n;
  K                              *U = reinterpret_cast<K *>(A.storage()), *C = nullptr;
  if (U) {
    std::pair<unsigned short, unsigned short> storage = A.k();
    if (storage.second * storage.first < mu) {
      const_cast<Operator &>(A).destroy();
      U = nullptr;
    } else {
      k = (storage.first >= mu ? storage.second : (storage.second * storage.first) / mu);
      C = U + storage.first * storage.second * n;
      if (k >= m[0]) {
        k                          = m[0] - 1;
        const std::size_t    count = static_cast<std::size_t>(k) * ldv;
        std::unique_ptr<K[]> work(new K[id[4] / 4 ? 2 * count : count]);
        std::copy_n(U, count, work.get());
        if (id[4] / 4) std::copy_n(C, count, work.get() + count);
        U = IterativeMethod::allocate<K>(A, n, mu, k);
        C = U + count;
        std::copy_n(work.get(), id[4] / 4 ? 2 * count : count, U);
      }
    }
  }
  int lwork = mu * (d ? (n + (id[1] == HPDDM_VARIANT_RIGHT ? std::max(n, ldh) : ldh)) : std::max((id[1] == HPDDM_VARIANT_RIGHT ? 2 : 1) * n, ldh));
  *H = new K[lwork + (d && U && id[1] == HPDDM_VARIANT_RIGHT && id[4] / 4 == 0 ? mu * n * std::max(2 * k - m[0] - 2, 0) : 0) +
             mu * ((m[0] + 1) * ldh + n * (m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1) + 2 * m[0]) + (Wrapper<K>::is_complex ? (mu + 1) / 2 : mu)];
  *v = *H + m[0] * mu * ldh;
  K *const                  Ax   = *v + ldv * (m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1);
  K *const                  s    = Ax + lwork + (d && U && id[1] == HPDDM_VARIANT_RIGHT && id[4] / 4 == 0 ? mu * n * std::max(2 * k - m[0] - 2, 0) : 0);
  K *const                  tau  = s + mu * ldh;
  underlying_type<K> *const norm = reinterpret_cast<underlying_type<K> *>(tau + m[0] * N);
  bool                      allocate;
  underlying_type<K>       *rhs = reinterpret_cast<underlying_type<K> *>(s);
  HPDDM_CALL(initializeNorm<excluded>(A, id[1], b, x, *v, n, Ax, rhs, mu, m[1], allocate));
  HPDDM_IT(j, A)      = 1;
  short      dim      = mu * m[0];
  int *const piv      = static_cast<underlying_type<K>>(tol[0]) < underlying_type<K>(-0.9) ? nullptr : new int[mu];
  int        deflated = -1;
  while (HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[2], A)) {
    if (HPDDM_IT(j, A) == 1 && HPDDM_GUESS_ZERO(A)) {
      if (id[1] != HPDDM_VARIANT_LEFT) std::copy_n(b, ldv, *v);
    } else {
      if (!excluded) {
        HPDDM_CALL(A.GMV(x, id[1] == HPDDM_VARIANT_LEFT ? Ax : *v, mu));
        Blas<K>::axpby(mu * n, 1.0, b, 1, -1.0, id[1] == HPDDM_VARIANT_LEFT ? Ax : *v, 1);
      }
      if (id[1] == HPDDM_VARIANT_LEFT) HPDDM_CALL(A.template apply<excluded>(Ax, *v, mu));
    }
    if (rhs) {
      const int                 nrhs    = mu / m[1];
      underlying_type<K> *const initial = !HPDDM_PETSC && U ? rhs + nrhs : nullptr;
      if (initial) {
        for (int nu = 0; nu < nrhs; ++nu) {
          initial[nu] = 0;
          for (int i = 0; i < n; ++i) {
            K r = (*v)[nu * n + i];
            for (int l = 1; l < m[1]; ++l) r += (*v)[l * n + i];
            initial[nu] += (d ? d[i] : underlying_type<K>(1.0)) * HPDDM::norm(r);
          }
        }
      }
      ignore(
        MPI_Allreduce(MPI_IN_PLACE, rhs, initial ? 2 * nrhs : nrhs, Wrapper<K>::mpi_underlying_type(), Wrapper<underlying_type<K>>::mpi_op(MPI_SUM), comm));
      for (int nu = 0; nu < nrhs; ++nu) {
        norm[nu] = HPDDM::sqrt(rhs[nu]);
        if (norm[nu] < underlying_type<K>(HPDDM_EPS)) norm[nu] = 1.0;
      }
      if (initial && mu == checkBlockConvergence<5>(0, 0, HPDDM_TOL(tol[1], A), mu, mu, norm, initial, 0, initial, m[1])) {
        HPDDM_IT(j, A) = 0;
        break;
      }
      rhs = nullptr;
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
        if (QR<excluded>((id[2] >> 2) & 7, n, bK, C, *save, bK, d, *v + ldv * (id[1] == HPDDM_VARIANT_RIGHT ? (k + 1) : 1), comm, true, 1, *H) != bK) {
          const_cast<Operator &>(A).destroy();
          U = C = nullptr;
          k     = requested;
          std::fill_n(*save, bK * bK, K());
          continue;
        }
        if (!excluded && n) {
          if (id[1] == HPDDM_VARIANT_RIGHT) Blas<K>::trsm("R", "U", "N", "N", &n, &bK, &(Wrapper<K>::d_1), *save, &bK, pt, &n);
          Blas<K>::trsm("R", "U", "N", "N", &n, &bK, &(Wrapper<K>::d_1), *save, &bK, U, &n);
        }
        std::fill_n(*save, bK * bK, K());
      }
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      blockOrthogonalization<excluded>(id[2] & 3, n, k, mu, C, *v, *H, ldh, d, Ax, comm);
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
      PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      if (id[1] != HPDDM_VARIANT_RIGHT || id[4] / 4 == 0) {
        if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &bK, &(Wrapper<K>::d_1), pt, &n, *H, &ldh, &(Wrapper<K>::d_1), x, &n);
      } else {
        if (!excluded && n) Blas<K>::gemm("N", "N", &n, &mu, &bK, &(Wrapper<K>::d_1), U, &n, *H, &ldh, &(Wrapper<K>::d_0), Ax, &n);
        HPDDM_CALL(A.template apply<excluded>(Ax, pt, mu));
        Blas<K>::axpy(&ldv, &(Wrapper<K>::d_1), pt, &i_1, x, &i_1);
      }
    }
    const bool pivoted = RRQR<excluded>((id[2] >> 2) & 7, n, mu, *v, s, static_cast<underlying_type<K>>(tol[0]), N, piv, d, Ax, comm);
    if (N == 0) {
#if HPDDM_PETSC
      if (isZero(*v, n * mu, comm)) {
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
    diagonal<5>(id[0], s, mu, tol[0], piv);
#endif
#if HPDDM_PETSC
    if (HPDDM_IT(j, A) == 1) {
      if (m[1] > 1) {
        std::fill_n(Ax, N, K());
        for (int nu = 0; nu < (pivoted ? mu : N); ++nu) Blas<K>::axpy(&(info = std::min(nu + 1, N)), &(Wrapper<K>::d_1), s + nu * mu, &i_1, Ax, &i_1);
        A.ksp_->rnorm = static_cast<PetscReal>(Blas<K>::nrm2(&N, Ax, &i_1));
      } else {
        A.ksp_->rnorm = static_cast<PetscReal>(HPDDM::abs(s[0]));
        for (int nu = 1; nu < N; ++nu) A.ksp_->rnorm = std::max(A.ksp_->rnorm, PetscReal(HPDDM::abs(s[static_cast<std::ptrdiff_t>(nu) * (mu + 1)])));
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
    if (pivoted && m[1] <= 1) Lapack<underlying_type<K>>::lapmt(&i_1, &i_1, &mu, norm, &i_1, piv);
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
        H[i]    = *H + i * deflated * ldh;
        save[i] = *save + i * deflated * ldh;
      }
      for (unsigned short i = 1; i < m[0] * (id[1] == HPDDM_VARIANT_FLEXIBLE ? 2 : 1) + 1; ++i) v[i] = *v + i * ldv;
    }
    N *= 2;
    std::fill_n(tau, m[0] * N, K());
    Wrapper<K>::template imatcopy<'N'>(mu, mu, s, mu, ldh);
    std::fill(*H, *v, K());
    if (U) {
      for (unsigned short i = 0; i < mu; ++i) std::copy_n(s + i * ldh, deflated, s + i * ldh + deflated * k);
      std::copy_n(*v, ldv, v[k]);
    }
    unsigned short i = (U ? k : 0);
    for (unsigned short nu = 0; nu < deflated; ++nu) std::fill(s + i * deflated + nu * (ldh + 1) + 1, s + (nu + 1) * ldh, K());
    if (HPDDM_IT(j, A) == 1 && U) std::copy_n(C, k * ldv, *v);
    while (i < m[0] && HPDDM_IT(j, A) <= HPDDM_MAX_IT(m[2], A)) {
      if (id[1] == HPDDM_VARIANT_LEFT) {
        if (!excluded) HPDDM_CALL(A.GMV(v[i], Ax, deflated));
        HPDDM_CALL(A.template apply<excluded>(Ax, v[i + 1], deflated));
      } else {
        HPDDM_CALL(A.template apply<excluded>(v[i], id[1] == HPDDM_VARIANT_FLEXIBLE ? v[i + m[0] + 1] : Ax, deflated, v[i + 1]));
        if (!excluded) HPDDM_CALL(A.GMV(id[1] == HPDDM_VARIANT_FLEXIBLE ? v[i + m[0] + 1] : Ax, v[i + 1], deflated));
      }
      if (U) {
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventBegin(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
        blockOrthogonalization<excluded>(id[2] & 3, n, k, deflated, C, v[i + 1], H[i], ldh, d, Ax, comm);
#if defined(PETSC_PCHPDDM_MAXLEVELS) && defined(PETSC_USE_LOG)
        PetscCall(PetscLogEventEnd(KSP_Orthogonalization, A.ksp_, nullptr, nullptr, nullptr));
#endif
      }
      if (BlockArnoldi<excluded>(id[2], m[0], H, v, tau, s, lwork, n, i++, deflated, d, Ax, comm, save, U ? k : 0)) {
        dim = deflated * (i - 1);
        i = HPDDM_IT(j, A) = 0;
        break;
      }
      bool converged = (mu == checkBlockConvergence<5>(id[0], HPDDM_IT(j, A), HPDDM_TOL(tol[1], A), mu, deflated, norm, s + deflated * i, ldh, Ax, m[1], s));
#if HPDDM_PETSC
      A.ksp_->rnorm = static_cast<PetscReal>(
        *std::max_element(reinterpret_cast<underlying_type<K> *>(Ax), reinterpret_cast<underlying_type<K> *>(Ax) + (m[1] > 1 ? 1 : deflated)));
      PetscCall(KSPLogResidualHistory(A.ksp_, A.ksp_->rnorm));
      PetscCall(KSPMonitor(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm));
      PetscCall((*A.ksp_->converged)(A.ksp_, HPDDM_IT(j, A), A.ksp_->rnorm, &A.ksp_->reason, A.ksp_->cnvP));
      if (A.ksp_->reason) converged = true;
      else if (A.ksp_->converged == KSPConvergedSkip) converged = false;
#endif
      if (converged) {
        dim = deflated * i;
        i   = 0;
        break;
      }
      ++HPDDM_IT(j, A);
    }
    bool converged;
    if (pivoted) Lapack<K>::lapmt(&i_1, &n, &mu, x, &n, piv);
    if (HPDDM_IT(j, A) != HPDDM_MAX_IT(m[2], A) + 1 && i == m[0]) {
      converged = false;
      if (pivoted && m[1] <= 1) Lapack<underlying_type<K>>::lapmt(&i_0, &i_1, &mu, norm, &i_1, piv);
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
      if (id[0] > 1) std::cout << "BGCRODR restart(" << m[0] << ", " << k << ")" << std::endl;
#endif
    } else {
      if (i == 0 && HPDDM_IT(j, A) == 0) break;
      converged = true;
      if (HPDDM_IT(j, A) == HPDDM_MAX_IT(m[2], A) + 1) dim = deflated * i;
    }
    HPDDM_CALL(updateSolRecycling<excluded>(A, id[1], n, x, H, s, v, s, C, U, &dim, k, mu, Ax, comm, deflated));
    if (pivoted) Lapack<K>::lapmt(&i_0, &n, &mu, x, &n, piv);
    if (i == m[0] && ((id[2] >> 2) & 7) == 0) {
      if (U) i -= k;
      if (!excluded && n) Blas<K>::trsm("R", "U", "N", "N", &n, &deflated, &(Wrapper<K>::d_1), save[i - 1] + i * deflated, &ldh, v[m[0]], &n);
    }
#if !HPDDM_PETSC
    if (id[4] / 4 <= 1)
#endif
    {
#if defined(PETSC_HAVE_SLEPC) && defined(PETSC_HAVE_DYNAMIC_LIBRARIES) && defined(PETSC_USE_SHARED_LIBRARIES)
      PetscBool   symmetric = PETSC_FALSE;
      std::string prefix    = "-";
      prefix += A.prefix() + "ksp_hpddm_recycle_symmetric";
      PetscCall(PetscOptionsGetBool(nullptr, nullptr, prefix.c_str(), &symmetric, nullptr));
#else
      constexpr bool symmetric = false;
#endif
      const int blocks = dim / deflated - (U ? k : 0);
      if (!excluded && n)
        for (i = 0; i < blocks; ++i)
          for (unsigned short nu = 0; nu < deflated; ++nu) std::fill(save[i] + nu * ldh + (i + 1) * deflated + nu + 1, save[i] + (nu + 1) * ldh, K());
      if (!U) {
        k = std::min(k, blocks);
        U = IterativeMethod::allocate<K>(A, n, deflated, k);
        C = U + k * ldv;
        if (!excluded && n) {
          const int dim = blocks * deflated;
          std::fill_n(s, deflated * ldh, K());
          if (!symmetric) {
            Blas<K>::gemm(&(Wrapper<K>::transc), "N", &deflated, &deflated, &deflated, &(Wrapper<K>::d_1), save[blocks - 1] + dim, &ldh, save[blocks - 1] + dim,
                          &ldh, &(Wrapper<K>::d_0), s + dim - deflated, &ldh);
            Lapack<K>::trtrs("U", &(Wrapper<K>::transc), "N", &dim, &deflated, *H, &ldh, s, &ldh, &info);
            for (i = blocks; i-- > 0;)
              Lapack<K>::mqr("L", "N", &N, &deflated, &N, H[i] + i * deflated, &ldh, tau + i * N, s + i * deflated, &ldh, Ax, &lwork, &info);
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
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, nullptr, &ldh, nullptr, nullptr, &ldh, query + 1, &lwork, &info);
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
          Blas<K>::gemm("N", "N", &n, &bK, &dim, &(Wrapper<K>::d_1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0], &n, vr, &dim, &(Wrapper<K>::d_0), U,
                        &n);
          Blas<K>::gemm("N", "N", &row, &bK, &dim, &(Wrapper<K>::d_1), *save, &ldh, vr, &dim, &(Wrapper<K>::d_0), *H, &ldh);
          delete[] vr;
          work = new K[lwork];
          Lapack<K>::geqrf(&row, &bK, *H, &ldh, tau, work, &lwork, &info);
          for (std::size_t p = 0; p < bK; ++p) {
            K *const column = *save + p * ldh;
            std::fill_n(column, row, K());
            column[p] = K(1.0);
          }
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, *H, &ldh, tau, *save, &ldh, work, &lwork, &info);
          Blas<K>::gemm("N", "N", &n, &bK, &row, &(Wrapper<K>::d_1), *v, &n, *save, &ldh, &(Wrapper<K>::d_0), C, &n);
          Blas<K>::trsm("R", "U", "N", "N", &n, &bK, &(Wrapper<K>::d_1), *H, &ldh, U, &n);
          delete[] work;
        }
      } else if (HPDDM_IT(j, A) > m[0] - k) {
        int bK   = deflated * k;
        int diff = dim - bK;
        K  *prod = (id[4] % 4 == HPDDM_RECYCLE_STRATEGY_B || symmetric ? nullptr : new K[static_cast<std::size_t>(bK) * (dim + deflated + 1)]);
        if (excluded || !n) {
          if (symmetric) {
            prod = new K[static_cast<std::size_t>(bK) * bK]();
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, bK * bK, Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
          } else if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B) {
            std::fill_n(prod, bK * (dim + deflated + 1), K());
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, bK * (dim + deflated + 1), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
          }
        } else {
          std::copy_n(C, k * ldv, *v);
          if (id[1] == HPDDM_VARIANT_FLEXIBLE) std::copy_n(v[m[0] + 1], k * ldv, U);
          K *a = new K[dim * (dim + 2 + !Wrapper<K>::is_complex)];
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric) {
            info = dim + deflated;
            if (d) {
              Wrapper<K>::diag(n, d, U, C, bK);
              Blas<K>::gemm(&(Wrapper<K>::transc), "N", &info, &bK, &n, &(Wrapper<K>::d_1), *v, &n, C, &n, &(Wrapper<K>::d_0), prod, &info);
              for (unsigned short nu = 0; nu < bK; ++nu) prod[bK * (dim + deflated) + nu] = Blas<K>::dot(&n, U + nu * n, &i_1, C + nu * n, &i_1);
            } else {
              Blas<K>::gemm(&(Wrapper<K>::transc), "N", &info, &bK, &n, &(Wrapper<K>::d_1), *v, &n, U, &n, &(Wrapper<K>::d_0), prod, &info);
              for (unsigned short nu = 0; nu < bK; ++nu) prod[bK * (dim + deflated) + nu] = Blas<K>::dot(&n, U + nu * n, &i_1, U + nu * n, &i_1);
            }
            ignore(MPI_Allreduce(MPI_IN_PLACE, prod, bK * (dim + deflated + 1), Wrapper<K>::mpi_type(), Wrapper<K>::mpi_op(MPI_SUM), comm));
            for (unsigned short nu = 0; nu < bK; ++nu) {
              prod[bK * (dim + deflated) + nu] = underlying_type<K>(1.0) / HPDDM::sqrt(HPDDM::real(prod[bK * (dim + deflated) + nu]));
              Blas<K>::scal(&n, prod + bK * (dim + deflated) + nu, U + nu * n, &i_1);
            }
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
              if (d) {
                Wrapper<K>::diag(n, d, U, C, bK);
                Blas<K>::gemm(&(Wrapper<K>::transc), "N", &bK, &bK, &n, &(Wrapper<K>::d_1), U, &n, C, &n, &(Wrapper<K>::d_0), B, &bK);
              } else {
                Blas<K>::gemm(&(Wrapper<K>::transc), "N", &bK, &bK, &n, &(Wrapper<K>::d_1), U, &n, U, &n, &(Wrapper<K>::d_0), B, &bK);
              }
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
          Wrapper<K>::template omatcopy<'N'>(bK, bK, vr, bDim, *H, ldh);
          if (id[4] % 4 != HPDDM_RECYCLE_STRATEGY_B && !symmetric)
            for (i = 0; i < bK; ++i) Blas<K>::scal(&bK, prod + bK * (dim + deflated) + i, *H + i, &ldh);
          Blas<K>::gemm("N", "N", &bK, &bK, &diff, &(Wrapper<K>::d_1), H[k], &ldh, vr + bK, &bDim, &(Wrapper<K>::d_1), *H, &ldh);
          row   = dim + deflated;
          lwork = -1;
          K query[2];
          Lapack<K>::geqrf(&row, &bK, nullptr, &ldh, nullptr, query, &lwork, &info);
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, nullptr, &ldh, nullptr, nullptr, &ldh, query + 1, &lwork, &info);
          lwork = std::max(HPDDM::real(query[0]), HPDDM::real(query[1]));
          work  = new K[lwork];
          Lapack<K>::geqrf(&row, &bK, *H, &ldh, tau, work, &lwork, &info);
          if (d) std::copy_n(*v, k * ldv, C);
          std::copy_n(U, k * ldv, v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0]);
          Blas<K>::gemm("N", "N", &n, &bK, &bDim, &(Wrapper<K>::d_1), v[id[1] == HPDDM_VARIANT_FLEXIBLE ? m[0] + 1 : 0], &n, vr, &bDim, &(Wrapper<K>::d_0), U,
                        &n);
          Blas<K>::trsm("R", "U", "N", "N", &n, &bK, &(Wrapper<K>::d_1), *H, &ldh, U, &n);
          std::copy_n(C, k * ldv, *v);
          for (std::size_t p = 0; p < bK; ++p) {
            K *const column = *save + p * ldh;
            std::fill_n(column, row, K());
            column[p] = K(1.0);
          }
          Lapack<K>::mqr("L", "N", &row, &bK, &bK, *H, &ldh, tau, *save, &ldh, work, &lwork, &info);
          Blas<K>::gemm("N", "N", &n, &bK, &row, &(Wrapper<K>::d_1), *v, &n, *save, &ldh, &(Wrapper<K>::d_0), C, &n);
          delete[] work;
          delete[] vr;
        }
        delete[] prod;
      }
    }
    if (converged) break;
  }
#if !HPDDM_PETSC
  if (HPDDM_IT(j, A) != 0 && HPDDM_IT(j, A) != HPDDM_MAX_IT(m[2], A) + 1 && id[4] / 4) (*Option::get())[A.prefix("recycle_same_system")] += 1;
#endif
  delete[] piv;
  A.end(allocate);
  delete[] *H;
  delete[] *save;
  delete[] H;
  if (HPDDM_IT(j, A) != 0 || deflated == -1) {
#if !defined(PETSC_PCHPDDM_MAXLEVELS)
    convergence<5>(id[0], HPDDM_IT(j, A), HPDDM_MAX_IT(m[2], A));
#endif
    return HPDDM_RET(std::min(HPDDM_IT(j, A), HPDDM_MAX_IT(m[2], A)));
  } else {
#if defined(PETSC_PCHPDDM_MAXLEVELS)
    A.ksp_->reason = KSP_DIVERGED_BREAKDOWN;
#endif
    return HPDDM_RET(GCRODR<excluded>(A, b, x, mu, comm));
  }
}
} // namespace HPDDM
