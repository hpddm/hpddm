#include "../cupm/hpddmcupm.hpp"

PetscErrorCode KSPSolve_HPDDM_CUDA_Private(KSP_HPDDM *data, const PetscScalar *b, PetscScalar *x, PetscInt n, MPI_Comm comm)
{
  PetscFunctionBegin;
  PetscCall(KSPHPDDMCUPM<Petsc::device::cupm::DeviceType::CUDA>::Solve(data, b, x, n, comm));
  PetscFunctionReturn(PETSC_SUCCESS);
}
