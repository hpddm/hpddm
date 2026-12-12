/*
   This file is part of HPDDM.

   Author(s): Pierre Jolivet <pierre@joliv.et>
        Date: 2012-12-15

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

#include <tuple>
#include "HPDDM_subdomain.hpp"
#if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD
  #include "HPDDM_coarse_operator_impl.hpp"
  #include "HPDDM_operator.hpp"
#endif

namespace HPDDM
{
/* Class: Preconditioner
 *
 *  A base class from which <Schwarz> and <Schur> inherit.
 *
 * Template Parameters:
 *    Solver         - Solver used for the factorization of local matrices.
 *    CoarseOperator - Class of the coarse operator.
 *    K              - Scalar type. */
template <
#if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD || HPDDM_PETSC
  #if !HPDDM_PETSC
  template <class> class Solver,
  #endif
  class CoarseOperator,
#endif
  class K>
class Preconditioner : public Subdomain<K> {
#if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD || HPDDM_PETSC
protected:
  using co_type = CoarseOperator;
  #if !HPDDM_PETSC
  /* Variable: s
         *  Solver used in <Schwarz::callNumfact> and <Schur::callNumfactPreconditioner> or <Schur::computeSchurComplement>. */
  Solver<K> s_;
  #endif
  /* Variable: co
         *  Pointer to a <Coarse operator>. */
  CoarseOperator *co_{};
  #if !HPDDM_PETSC
  /* Variable: ev
         *  Array of deflation vectors as needed by <Preconditioner::co>. */
  K **ev_{};
  /* Variable: uc
         *  Workspace array of size <Coarse operator::local>. */
  K *uc_{};
  #else
  Mat ev_{}, uc_{};
  #endif
  /* Function: buildTwo
         *
         *  Assembles and factorizes the coarse operator.
         *
         * Template Parameter:
         *    excluded       - Greater than 0 if the main processes are excluded from the domain decomposition, equal to 0 otherwise.
         *
         * Parameters:
         *    A              - Operator used in the definition of the Galerkin matrix.
         *    comm           - Global MPI communicator. */
  #if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD || HPDDM_SLEPC
  template <unsigned short excluded, class Operator, class Prcndtnr, typename... Types>
  typename CoarseOperator::return_type buildTwo(Prcndtnr *B, const MPI_Comm &comm,
    #if HPDDM_SLEPC
                                                Mat A, PetscInt n, PetscInt M, PC_HPDDM_Level **const levels,
    #endif
                                                Types &...args)
  {
    static_assert(std::is_same<typename Prcndtnr::super &, decltype(*this)>::value || std::is_same<typename Prcndtnr::super::super &, decltype(*this)>::value,
                  "Wrong preconditioner");
    typename CoarseOperator::return_type ret{};
    CoarseOperator                     *&co = std::get<Operator::factorize_ ? 0 : 1>(std::tie(co_, args...));
    constexpr bool schwarz = std::is_same<typename Prcndtnr::super &, decltype(*this)>::value || hpddm_method_id<typename Prcndtnr::super>::value == 1;
    unsigned short allUniform[4];
    allUniform[0] = Subdomain<K>::map_.size();
    #if !HPDDM_PETSC
    Option              &opt    = *Option::get();
    const std::string    prefix = opt.getPrefix().size() > 0 ? "" : super::prefix();
    const unsigned short nu     = Operator::factorize_ && co ? co->getLocal()
                                                             : opt.val<unsigned short>(prefix + "geneo_nu", opt.set(prefix + "geneo_threshold") ? 0 : 20);
    #else
    unsigned short nu;
    std::string    prefixC;
      #if HPDDM_SLEPC
    {
      const char *prefix;
      PetscCallContinue(KSPGetOptionsPrefix(levels[n]->ksp, &prefix));
      std::string    prefixF(prefix);
      unsigned int   pos    = prefixF.rfind("levels_", prefixF.size() - 1);
      unsigned short levelF = std::stoi(prefixF.substr(pos + 7, prefixF.size() - 1));
      if (levelF + 1 == M) prefixC = prefixF.substr(0, pos) + "coarse_";
      else prefixC = prefixF.substr(0, pos + 7) + std::to_string(levelF + 1) + "_";
      nu = Operator::factorize_ && co ? co->getLocal() : levels[n]->nu;
    }
      #endif
    #endif
    allUniform[1] = nu;
    allUniform[2] = static_cast<unsigned short>(~nu);
    allUniform[3] = nu ? allUniform[2] : 0;
    MPI_Allreduce(MPI_IN_PLACE, allUniform, HPDDM_PETSC && schwarz ? 3 : 4, MPI_UNSIGNED_SHORT, MPI_MAX, comm);
    if (allUniform[1]) {
      const bool uniform[2] = {allUniform[1] == static_cast<unsigned short>(~allUniform[2]), allUniform[1] == static_cast<unsigned short>(~allUniform[3])};
    #if !HPDDM_PETSC
      const bool force = schwarz && opt.set(prefix + "geneo_force_uniformity") && uniform[1];
    #else
      PetscBool force = PETSC_FALSE;
      PetscCallContinue(PetscOptionsGetBool(nullptr, prefixC.c_str(), "-force_uniformity", &force, nullptr));
    #endif
      if (Operator::factorize_) {
        delete co;
        co = new CoarseOperator;
      }
      co->setLocal(force ? allUniform[1] : nu);
    #if !HPDDM_PETSC
      double            construction = MPI_Wtime();
      const std::string prev         = opt.getPrefix();
      std::string       level;
      if (prev.size() == 0) {
        std::string sub;
        if (prefix.size() >= 8) {
          sub                    = prefix.substr(prefix.size() - 8, std::string::npos);
          const std::size_t find = sub.find("level_", 0);
          if (find == std::string::npos) level = prefix + "level_2_";
          else {
            sub   = sub.substr(6, 1);
            level = prefix.substr(0, prefix.size() - 2) + std::to_string(std::stoi(sub) + 1) + "_";
          }
        } else level = prefix + "level_2_";
      } else {
        std::string       sub  = prev.substr(6, std::string::npos);
        const std::size_t find = sub.find('_', 0);
        sub                    = sub.substr(0, find);
        level                  = prefix.substr(0, prefix.size() - prev.size()) + "level_" + std::to_string(std::stoi(sub) + 1) + "_";
      }
      {
        const unsigned short verbosity = opt.val<unsigned short>(prefix + "verbosity");
        opt.setPrefix(level);
        if (!opt.set("verbosity") && verbosity) opt["verbosity"] = verbosity;
      }
    #endif
      {
        Operator op(*B, allUniform[0], (allUniform[1] << 12) + allUniform[0],
    #if HPDDM_SLEPC
                    A, levels[n + 1], prefixC,
    #endif
                    args...);
        if (uniform[0] || force) ret = co->template construction<1, excluded>(std::move(op), comm);
        else if (!schwarz && uniform[1]) ret = co->template construction<2, excluded>(std::move(op), comm);
        else ret = co->template construction<0, excluded>(std::move(op), comm);
      }
    #if !HPDDM_PETSC
      if (co->getRank() == 0 && opt.val<char>("verbosity", 0) > 1) {
        std::stringstream ss;
        construction = MPI_Wtime() - construction;
        ss << std::setprecision(3) << construction;
        const unsigned short p    = opt.val<unsigned short>("p", 1);
        const std::string    line = " --- coarse operator transferred " + std::string(Operator::factorize_ ? "and factorized " : "") + std::string("by ") +
                                    to_string(p) + " process" + (p == 1 ? "" : "es") + " (in " + ss.str() + "s)";
        std::cout << line << std::endl;
        std::cout << std::right << std::setw(line.size())
                  << "(criterion = " + to_string(uniform[0] || force ? allUniform[1] : (!schwarz && uniform[1] ? -co->getLocal() : 0)) + ")" << std::endl;
        std::cout.unsetf(std::ios_base::adjustfield);
      }
      opt.setPrefix(prev);
    #endif
    } else {
      delete co;
      co = nullptr;
    }
    return ret;
  }
  #endif
  #if !HPDDM_PETSC
  void destroySolver()
  {
    s_.dtor();
    Option &opt = *Option::get();
    if (opt.val<unsigned short>("reuse_preconditioner") >= 1) opt["reuse_preconditioner"] = 1;
  }
  #endif
public:
  /* Function: start
         *
         *  Allocates the array <Preconditioner::uc> depending on the number of right-hand sides to be solved by an <Iterative method>.
         *
         * Parameter:
         *    mu             - Number of right-hand sides. */
  void start(const unsigned short &mu = 1) const
  {
  #if !HPDDM_PETSC
    delete[] uc_;
    K **ptr = const_cast<K **>(&uc_);
    *ptr    = new K[mu * co_->getSizeRHS()];
  #else
    const PetscInt n = getLocal(), p = co_->getSizeRHS();

    PetscFunctionBeginUser;
    PetscCallAbort(PETSC_COMM_WORLD, MatDestroy(const_cast<Mat *>(&uc_)));
    if (n) {
      PetscScalar *array = nullptr;
      VecType      type;
      PetscBool    host;

      PetscCallAbort(PETSC_COMM_WORLD, MatGetVecType(ev_, &type));
      PetscCallAbort(PETSC_COMM_WORLD, PetscObjectTypeCompareAny((PetscObject)ev_, &host, MATSEQDENSE, MATMPIDENSE, ""));
      if (p > n) PetscCallAbort(PETSC_COMM_WORLD, PetscMalloc1(static_cast<std::size_t>(mu) * p, &array));
      PetscCallAbort(PETSC_COMM_WORLD,
                     MatCreateDenseFromVecType(PETSC_COMM_SELF, type, n, mu, n, mu, PETSC_DECIDE, host ? array : nullptr, const_cast<Mat *>(&uc_)));
      if (array) PetscCallAbort(PETSC_COMM_WORLD, MatDenseReplaceArray(uc_, array));
    } else PetscCallAbort(PETSC_COMM_WORLD, MatCreateSeqDense(PETSC_COMM_SELF, p, mu, nullptr, const_cast<Mat *>(&uc_)));
    PetscFunctionReturnVoid();
  #endif
  }
  #if HPDDM_SCHWARZ
  struct CoarseCorrection {
    virtual void operator()(const K *const in, K *const out) = 0;
    virtual void operator()(const K *const in, K *const out, int n, unsigned short mu)
    {
      for (unsigned short nu = 0; nu < mu; ++nu) operator()(in + nu * n, out + nu * n);
    }
    virtual ~CoarseCorrection() = default;
  };
  CoarseCorrection *cc_{};
  #endif
  Preconditioner()                       = default;
  Preconditioner(const Preconditioner &) = delete;
  #if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD || (HPDDM_PETSC && defined(PETSC_PCHPDDM_MAXLEVELS))
  ~Preconditioner() { dtor(); }
  #else
  ~Preconditioner() = default;
  #endif
  /* Function: initialize
         *
         *  Initializes a two-level preconditioner.
         *
         * Parameter:
         *    deflation      - Number of local deflation vectors. */
  void initialize(const unsigned short &deflation)
  {
    if (!co_) {
      co_ = new CoarseOperator;
      co_->setLocal(deflation);
    }
  }
  #if !HPDDM_PETSC
  /* Function: callSolve
         *
         *  Applies <Preconditioner::s> to multiple right-hand sides in-place.
         *
         * Parameters:
         *    x              - Input right-hand sides, solution vectors are stored in-place.
         *    n              - Number of input right-hand sides. */
  void callSolve(K *const x, const unsigned short &n = 1) const { s_.solve(x, n); }
  /* Function: getVectors
         *  Returns a constant pointer to <Preconditioner::ev>. */
  const K *const *getVectors() const { return ev_; }
  /* Function: destroyVectors
         *  Destroys the pointer <Preconditioner::ev> using a custom deallocator. */
  void destroyVectors(void (*dtor)(void *))
  {
    if (ev_) dtor(*ev_);
    dtor(static_cast<void *>(ev_));
    ev_ = nullptr;
  }
  #else
  Mat getMat() const { return ev_; }
  #endif
  template <class T>
  void setVectors(T const &ev)
  {
    ev_ = ev;
  }
  /* Function: getLocal
         *  Returns the value of <Coarse operator::local>. */
  constexpr unsigned short getLocal() const { return co_ ? co_->getLocal() : 0; }
  /* Function: getAddrLocal
         *  Returns the address of <Coarse operator::local> or <i_0> if <Preconditioner::co> is not allocated. */
  const int *getAddrLocal() const { return co_ ? co_->getAddrLocal() : &i_0; }
#else
protected:
  Preconditioner() = default;

public:
  Preconditioner(const Preconditioner &)            = delete;
  Preconditioner &operator=(const Preconditioner &) = delete;
#endif
protected:
  explicit Preconditioner(const Subdomain<K> &s) : super(s) { }
#if HPDDM_SCHWARZ || HPDDM_FETI || HPDDM_BDD || (HPDDM_PETSC && defined(PETSC_PCHPDDM_MAXLEVELS))
  void dtor()
  {
  #if !HPDDM_PETSC
    s_.dtor();
    if (ev_) delete[] *ev_;
    delete[] ev_;
    ev_ = nullptr;
    delete[] uc_;
    uc_ = nullptr;
  #else
    PetscFunctionBeginUser;
    PetscCallAbort(PETSC_COMM_WORLD, MatDestroy(&ev_));
    PetscCallAbort(PETSC_COMM_WORLD, MatDestroy(&uc_));
  #endif
    delete co_;
    co_ = nullptr;
  #if HPDDM_SCHWARZ
    delete cc_;
    cc_ = nullptr;
  #endif
  #if HPDDM_PETSC
    PetscFunctionReturnVoid();
  #endif
  }
#endif
public:
  /* Typedef: super
         *  Type of the immediate parent class <Subdomain>. */
  using super = Subdomain<K>;
#if HPDDM_INEXACT_COARSE_OPERATOR
  template <class Preconditioner, class T>
  friend class MatrixAccumulation;
#endif
};
} // namespace HPDDM
