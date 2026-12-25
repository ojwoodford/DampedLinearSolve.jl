"""
    DampedLinearSolve

Solve, without allocating, the damped linear problems a second-order optimizer poses,
`(H + λD) x = −g` and `min ‖J x + r‖² + λ‖x‖²_D`, and report the outcome well enough for the
optimizer to decide what to do next. It applies the damping it is given and never chooses it.

The contract a linear system meets is in the documentation ("The linear-system contract"); the
systems for `SMatrix`, `Matrix` and `SparseMatrixCSC` Hessians and Jacobians are built by
[`makehessiansystem`](@ref) and [`makejacobiansystem`](@ref), and [`check_linear_system`](@ref) checks
an implementation.
"""
module DampedLinearSolve

using LinearAlgebra, SparseArrays, StaticArrays, Static, LDLFactorizations
using SparseArrays: CHOLMOD

# The public API: the linear-system contract, its constructors and its conformance check. Every
# exported name is documented in the API reference, and nothing else is exported. The test suite
# pins this list (test/publicapi.jl).
export AbstractLinearSystem, SolveStatus, Success, NotPositiveDefinite, Indefinite
export makehessiansystem, makejacobiansystem, structurekey, analyzecholesky
export checkhessian, checkjacobian, check_jacobian_linsolver, jacobian_ncols, jacobian_nrows
export checklinsolver, validatelinsolver
export getA, zero!, getJ, getr, gradient!, markstale!, zerovector
export solve!
export zero!!, solve!!, factorize!!, getdiag!!, sethessian, fillsbyvalue
export max_diag, getdiag!, quadform, quadratic_model_change, dampingfloor, isfinitesystem, systemeltype
export copy_structure
export check_linear_system, conformance_matrix, conformance_fill!, conformance_fillb!, conformance_traits

# Utilities
include("utils.jl")

# The element types a system is built in, and which solver offers which
include("precision.jl")

# Conditioning inside the solve: the scale, and the systems' internal switch
include("conditioning.jl")

# The contract, and the systems with a square Hessian: static, dense and sparse
include("flag.jl")
include("ordering.jl")
include("linearsystem.jl")
include("linearsolver.jl")

# The Jacobian systems: dense, sparse and static
include("jacobiansystem.jl")
include("jacobiannormalsystem.jl")
include("sparsejacobiansystem.jl")
include("staticjacobiansystem.jl")

# Conformance check for linear systems
include("conformance.jl")

# API docstrings
include("docstrings.jl")

end # module DampedLinearSolve
