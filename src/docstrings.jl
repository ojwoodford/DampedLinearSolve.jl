"""
    AbstractLinearSystem

Supertype of the linear systems: a symmetric matrix `A` of dimension `n`, held for solving `(A + λD) x = b`, with
the workspaces its solves need. The right-hand side `b`, the solution `x` and the damping belong to the caller, who
hands them to each solve. The built-in systems are built by
[`makehessiansystem`](@ref) (static, dense and sparse `A`) and [`makejacobiansystem`](@ref) (`A = JᵀJ`
held as a Jacobian `J` and a residual `r`, dense, sparse or static). A new system type implements
the functions of the contract below, as methods of `DampedLinearSolve`'s functions, and should
pass [`check_linear_system`](@ref). The documentation's "The linear-system contract" page states
each rule.

| Function | Contract |
|:---|:---|
| [`getA`](@ref) | The storage of `A`. |
| [`zerovector`](@ref) | A zero vector to use as `b` or `x`. |
| [`zero!`](@ref) | Prepares a fresh fill: zeroes accumulated storage, invalidates what was computed from the old fill. |
| [`getJ`](@ref), [`getr`](@ref), [`gradient!`](@ref), [`markstale!`](@ref) | A Jacobian system's storage: `J` and `r`, `b = Jᵀr`, and "`J` or `r` was written". |
| [`solve!`](@ref) | Solves the system, damped by `λI` or `λ·Diagonal(s)`, into `x`, leaving `A` and `b` as filled; returns a [`SolveStatus`](@ref). |
| [`max_diag`](@ref), [`getdiag!`](@ref), [`quadform`](@ref), [`quadratic_model_change`](@ref), [`dampingfloor`](@ref), [`isfinitesystem`](@ref), [`systemeltype`](@ref) | Queries on the undamped system, and its element type. |
| [`copy_structure`](@ref) | A spare system of the same structure. |
| [`zero!!`](@ref), [`solve!!`](@ref), [`getdiag!!`](@ref) | The may-mutate forms: each returns the system, `x` or `d`, which the caller uses. |
| [`fillsbyvalue`](@ref), [`sethessian`](@ref) | Whether the system is filled by value, and the fill by value. |
| [`factorize!!`](@ref) | The system with the factor of its undamped `A`, for solving it with several `b`. |

A system is a mutable object or an immutable value. The functions above that change their first argument have a `!!`
form, which returns it: a mutable system (or its vector) is changed and returned (the generic methods call the `!`
form), and for a value system (the static Hessian system) a new value is returned, the `!` forms not defined. A caller that uses the `!!`
forms and what they return works with both.
"""
AbstractLinearSystem

"""
    SolveStatus

Enum returned by [`solve!`](@ref):
- [`Success`](@ref): `x` solves the damped system, and is finite.
- [`NotPositiveDefinite`](@ref): the factorization failed, or the solution is not finite: the damped
  matrix is not positive definite, singular to working precision, or not finite. `x` is unspecified.
- [`Indefinite`](@ref): the solve completed but found the damped matrix indefinite (`:ldl` from its
  pivots, `:cg` from nonpositive curvature). `x` solves the damped system, as for `Success`, but is
  not a descent direction to rely on.
"""
SolveStatus

"""
    Success

[`SolveStatus`](@ref) indicating that the linear system was solved successfully.
"""
Success

"""
    NotPositiveDefinite

[`SolveStatus`](@ref) indicating that the factorization failed (for example a non-positive pivot in
Cholesky) or that the solution is not finite.
"""
NotPositiveDefinite

"""
    Indefinite

[`SolveStatus`](@ref) indicating that the matrix was found indefinite, or negative curvature was
encountered, by a solve that completed: `x` solves the damped system, but is not a descent direction
to rely on. An implementation of the contract that returns `Indefinite` must leave the whole of `x`
solved, not part of it.
"""
Indefinite

"""
    makehessiansystem(H, linsolver; keepfactor = static(false)) -> AbstractLinearSystem
    makehessiansystem(n, linsolver; keepfactor = static(false)) -> AbstractLinearSystem

A linear system built from a Hessian prototype `H`, whose `A` is stored as `H` describes, or,
without a prototype, a system of `n` variables: static (`StaticArrays`, stack allocated) when `n`
is a `Static.StaticInt`, dense when it is an `Int`.

- `H::StaticMatrix` (an `MMatrix` or an `SMatrix`): a static system, an immutable value of its own
  (`H` is not written), filled by value ([`sethessian`](@ref)) and solved through the `!!` forms.
- `H::Matrix`: a dense system that writes into `H`; any other `AbstractMatrix`: a dense system on a
  copy of the same element type.
- `H::SparseMatrixCSC`: a sparse system that writes into `H`, or into a copy with explicit
  zeros added if a diagonal entry is missing.

The element type of `H`, `Float64` or `Float32`, is the system's ([`systemeltype`](@ref)): `A` and its
factorization are held in it, while `b`, `x`, the damping and the queries are `Float64`. Any other element
type is an `ArgumentError`, as is a `linsolver` that does not offer `Float32` for that kind of system
(see the contract's "Precision"). Without a prototype the system is `Float64`. The dense and sparse
systems are conditioned inside the solve (the contract's "Conditioning"); the static system is not.

`keepfactor = static(true)` builds a dense or sparse system that keeps the factorization of its undamped `A` from the
first undamped solve and reuses it in the later ones, until [`zero!`](@ref) begins a new `A`: for a caller that solves
one matrix with several right-hand sides. The solutions are those of a newly filled system, bit for bit. A damped solve
factorizes as usual and leaves the kept factor, which has storage of its own, alone. `:auto`, `:cholesky` and `:ldl` use
it; `:qr`, the iterative solvers and `:pardiso` keep nothing. A static system needs no place for a factor, so the
keyword does not change it: [`factorize!!`](@ref) returns one that holds it, and works for every system.

A package that implements the contract adds methods for its own prototypes. `linsolver` (a
`Symbol` or a `StaticSymbol`) is used to preallocate the solver's workspace, and the system must be
solved with it. Validate `H` first with [`checkhessian`](@ref).

# Example
```julia
ls = makehessiansystem(zeros(3, 3), :ldl)      # dense, Bunch–Kaufman workspace preallocated
ls = makehessiansystem(static(2), :auto)        # static 2 × 2
```
"""
makehessiansystem

"""
    makejacobiansystem(J, n, linsolver) -> AbstractLinearSystem

A Jacobian linear system built from a Jacobian prototype `J`, for `n` variables: `A = JᵀJ` held as `J`
and the residual `r` ([`getJ`](@ref), [`getr`](@ref)), solved for `b = Jᵀr`, each solve the solution of
`min ‖J x − r‖² + λ xᵀD x` from `J` and `r`, without forming `JᵀJ` unless `linsolver` is `:cholesky` or `:ldl`.

- `J::Matrix`: a dense system that writes into `J` (with the values it holds); static
  (`StaticArrays`) when `n` is a `Static.StaticInt`, `linsolver` is QR (`:auto` or `:qr`) and
  `m·n` is small.
- `J::Integer`: the same, for `m = J` residuals, with its own `J` starting as zeros.
- `J::SparseMatrixCSC{T, Int}`: a sparse system, solved by SuiteSparse's SPQR, its symbolic
  analysis done here, once.

The element type of a matrix `J`, `Float64` or `Float32`, is the system's ([`systemeltype`](@ref)): `J`,
its reductions and factorizations are held in it, while `r`, `b`, `x` and the queries are `Float64`
(an integer `m` gives a `Float64` system). Any other element type is an `ArgumentError`, as is a
`linsolver` that does not offer `Float32` for the system: SPQR, for one (see the contract's
"Precision"). The dense and sparse systems are conditioned inside the solve; the static one is not.

`linsolver` is `:auto` or `:qr` (QR of `J`), or `:lsmr` with Krylov.jl loaded. For a dense `J` (a
`Matrix` or an integer `m`) it can also be `:cholesky` or `:ldl`: the normal equations,
`JᵀJ` formed once per linearization (BLAS `syrk`) and `JᵀJ + λD` factored per damping by Cholesky or
Bunch–Kaufman; always the dense system, never the static one, whatever `n`. They square the condition
number of `J`, so `:auto` is QR (see `DenseJacobianLinearSystem` for costs). Validate `J` first with
[`checkjacobian`](@ref) and [`check_jacobian_linsolver`](@ref).

# Example
```julia
ls = makejacobiansystem(20, 3, :auto)     # 20 residuals, 3 variables, dense
```
"""
makejacobiansystem

"""
    structurekey(P)

A value equal for two prototypes from which systems of the same structure are built (for a matrix,
its type and size), for a caller that caches systems. A package with its own prototype type adds a
method.
"""
structurekey

"""
    analyzecholesky(A::SparseArrays.CHOLMOD.Sparse) -> SparseArrays.CHOLMOD.Factor

The symbolic Cholesky analysis of the symmetric sparse `A` (`CHOLMOD.Sparse(Symmetric(S, :U))` of a `SparseMatrixCSC` `S`),
with a fill-reducing ordering chosen for its pattern, as a sparse system built for `:cholesky` or `:auto` has. Pass the
result to `cholesky!(factor, A)` for the numeric factorization, any number of times while the pattern stays the same.

For a package that holds its own sparse factorization. Which ordering is chosen is not part of the contract, and may
differ between patterns, and between versions for the same pattern; the type of the result does not depend on it.
"""
analyzecholesky

"""
    checkhessian(H, n::Integer) -> nothing

Throws, before anything is built, if `H` cannot be the Hessian prototype of a system of `n`
variables: a `DimensionMismatch` for a matrix that is not `n × n`. `H = nothing` (no prototype)
passes.
"""
checkhessian

"""
    checkjacobian(J) -> nothing

Throws an `ArgumentError` if `J` is not a Jacobian prototype a Jacobian system can be built from: a
`Matrix` or `SparseMatrixCSC{T, Int}` with `T` = `Float64` or `Float32` and at least one row, or an integer
number of residuals `m ≥ 1` (or a prototype a package that implements the contract adds). Whether the
solver offers `Float32` is checked when the system is built.
"""
checkjacobian

"""
    check_jacobian_linsolver(J, linsolver::Symbol) -> nothing

Throws an `ArgumentError` if the Jacobian system of the Jacobian prototype `J` does not take
`linsolver`. The built-in prototypes take `:auto`, `:qr` and `:lsmr` (the last with Krylov.jl
loaded, which [`checklinsolver`](@ref) checks); a dense one (a `Matrix` or an integer `m`)
also takes `:cholesky` and `:ldl` (the normal equations), and a `SparseMatrixCSC` one does not.
"""
check_jacobian_linsolver

"""
    jacobian_ncols(J) -> Union{Int, Nothing}

The number of columns of the Jacobian prototype `J` (the number of variables of its system), or
`nothing` for an integer `m`, whose system is sized by the `n` passed to [`makejacobiansystem`](@ref).
"""
jacobian_ncols

"""
    jacobian_nrows(J) -> Int

The number of residuals the Jacobian prototype `J` stands for: `m` for an integer, the number of
rows of a matrix.
"""
jacobian_nrows

"""
    checklinsolver(linsolver) -> true

Returns `true` if a solver of that name is available, and otherwise throws an `ArgumentError` that
says which package provides it (`:cg`, `:minres` and `:lsmr`: Krylov.jl; `:pardiso`: Pardiso.jl), or
that the name is unknown. `linsolver` is a `Symbol` or a `StaticSymbol`.
"""
checklinsolver

"""
    validatelinsolver(linsolver::Union{Symbol, StaticSymbol}) -> Bool

Returns `true` if `linsolver` names a solver of a loaded package, `false` otherwise. The built-in
solvers are `:auto`, `:cholesky`, `:ldl` and `:qr`; loading Krylov.jl adds `:cg`, `:minres` and
`:lsmr`, and loading Pardiso.jl adds `:pardiso`.
"""
validatelinsolver

"""
    getA(ls)

The storage of the system's matrix `A`: a `Matrix`, a `SparseMatrixCSC`, or a storage type of the
system's own (for a Jacobian system, one holding `J` and `r`: see [`getJ`](@ref)). For a system filled by
value ([`fillsbyvalue`](@ref)), the static Hessian system, it is the matrix as a value, an
`SHermitianCompact` (its lower triangle), which is read, not written.
"""
getA

"""
    zerovector(ls) -> AbstractVector{Float64}

A zero vector of the system's length `n`, of the type to use for its right-hand side and solution: a new `Vector`, or an
`SVector` for a value system.

# Example
```julia
ls = makehessiansystem([2.0 0.0; 0.0 4.0], :auto)
x = zerovector(ls)
solve!(x, ls, [4.0, 8.0], :auto)   # Success; x == [2.0, 2.0]
```
"""
zerovector

"""
    zero!(ls)

Prepares the system for a fresh fill, keeping its structure (pattern, workspaces): zeroes
any storage that is accumulated into (`A` of a Hessian system), and invalidates everything computed
from the previous fill. A Jacobian system's `J` and `r` are set by the fill, not accumulated, so they are
not zeroed; their factorization and column norms are invalidated.

# Example
```julia
ls = makehessiansystem(3, :auto)
zero!(ls)
```
"""
zero!

"""
    getJ(A)

The Jacobian `J` in the storage `A = getA(ls)` of a Jacobian system, which the caller writes (it is set,
not accumulated). After writing it and [`getr`](@ref)`(A)`, call [`gradient!`](@ref) and
[`markstale!`](@ref).
"""
getJ

"""
    getr(A)

The residual `r` in the storage `A = getA(ls)` of a Jacobian system, which the caller writes.
"""
getr

"""
    gradient!(b, A) -> b

Writes `b = Jᵀr`, the right-hand side a Jacobian system is solved for, from the storage `A`'s current `J` and `r`. For a
sparse `J` it first checks that the pattern is the one the system was built for, and throws an
`ArgumentError` if an entry was added.
"""
gradient!

"""
    markstale!(A) -> A

Marks the Jacobian storage `A`'s factorization and column norms as out of date. Call it after writing
`J` or `r` and before the next solve or query.
"""
markstale!

"""
    solve!(x, ls, b, linsolver = static(:auto), λ = 0, s = nothing) -> SolveStatus

Solves the damped system `(A + λD) x = b` into `x` with the solver `linsolver` (a `Symbol` or a `StaticSymbol`, the one
the system was built for) and returns a [`SolveStatus`](@ref). `D` is `I`, or `Diagonal(s)` with `s` in the units of the
diagonal of `A` (for a Jacobian system, of `JᵀJ`), not squared; `λ = 0` is undamped. `x`, `b` and `s` have length `n`, or
a `DimensionMismatch` is thrown.

`A` and `b` are left exactly as they are, whether the solve succeeds or fails, and nothing of the damping stays for the
next solve. `x` may not alias `b`. A Jacobian system is solved for `b = Jᵀr` ([`gradient!`](@ref)) alone: QR and LSMR
work from the `r` it holds.

An implementation of the contract defines the method with all six arguments,
`solve!(x, ls, b, linsolver::StaticSymbol, λ::Float64, s)`; the shorter forms call it.

# Solvers
- `:auto` (Cholesky for a static, dense or sparse `A`, CHOLMOD for a sparse one where it has the element type and
  LDLᵀ otherwise; QR of `J` for a Jacobian system),
  `:cholesky`, `:ldl` (Bunch–Kaufman for a dense `A`, LDLᵀ for a sparse one) and `:qr`.
- With Krylov.jl loaded: `:cg` and `:minres` (dense and sparse `A`; Jacobi preconditioned on a sparse
  `A` whenever the damped diagonal is positive) and `:lsmr` (a Jacobian system, on `J`).
- With Pardiso.jl loaded: `:pardiso` (sparse, and dense through a sparse copy).

On a static system, `:qr` is an LU solve (StaticArrays has no pivoted QR), and `:ldl` uses Cholesky,
falling back to LU when the matrix is not positive definite (the solve is then reported as
`Indefinite`).

# Example
```julia
ls = makehessiansystem([2.0 0.0; 0.0 4.0], :cholesky)
x = zeros(2)
solve!(x, ls, [4.0, 8.0], :cholesky)        # Success; x == [2.0, 2.0]
solve!(x, ls, [4.0, 8.0], :cholesky, 2.0)   # Success; x == [1.0, 4/3]
```
"""
solve!

"""
    max_diag(ls)

The largest absolute diagonal entry of the undamped `A` (for a Jacobian system, the largest squared
column norm of `J`); `NaN` if a diagonal entry is `NaN`.
"""
max_diag

"""
    getdiag!(d, ls) -> d

Writes the diagonal of the undamped `A` into `d` (for a Jacobian system, the squared column norms of
`J`) and returns `d`. For building a Marquardt scaling.
"""
getdiag!

"""
    quadform(A, v)

The quadratic form `vᵀ A v` of the storage `A = getA(ls)` (for a Jacobian system, `‖J v‖²`), with
single-threaded loops for `Matrix`, `StaticArray` and `SparseMatrixCSC`; any other storage falls back
to `LinearAlgebra.dot(v, A, v)`.
"""
quadform

"""
    quadratic_model_change(ls, b, dx)

`dxᵀ A dx / 2 + bᵀ dx` for the undamped system: the change in the quadratic model for a step `dx`
when `b` is the gradient at which `A` is the Hessian (negative for a descent step).
"""
quadratic_model_change

"""
    dampingfloor(ls) -> Float64

The smallest damping the system's solver resolves, relative to the diagonal: `eps(T)` for a
factorization of `A + λD`, including a dense Jacobian system built for `:cholesky` or `:ldl` (which
factors `JᵀJ + λD`), and `eps(T)^2` for a Jacobian system solved by QR of `J` (or LSMR), which
works with the condition number of `J`. `T` is the system's element type ([`systemeltype`](@ref)); the
value is a `Float64` either way.
"""
dampingfloor

"""
    systemeltype(ls) -> Type

The element type of the linear system: the type its matrix (`A`, or `J` of a Jacobian system) and every
copy, reduction and factorization of it are held in, `Float64` or `Float32`. It is the element type of the
prototype the system was built from (`Float64` for a system built from a number of variables or residuals).
`b`, `x`, `r`, the damping and every query's result are `Float64` whatever it is. An optimizer reads it to
set the tolerances that depend on the precision of the matrix, such as its damping floor. A system of
another package that does not implement it is taken to be `Float64`.
"""
systemeltype

"""
    isfinitesystem(ls) -> Bool

Whether every stored value of `A` (for a Jacobian system, of `J` and `r`) is finite. Damping cannot repair
a non-finite matrix.
"""
isfinitesystem

"""
    copy_structure(ls)

A system of the same structure with its own `A` (contents unspecified; a Jacobian system's copy
starts with the same `J`), for a trial point. It may share solver workspaces with `ls`;
filling and solving one never changes the other's next solution.
"""
copy_structure

"""
    zero!!(ls) -> ls

The may-mutate form of [`zero!`](@ref): returns the system prepared for a fresh fill. A mutable system is
zeroed in place and returned; a value system is returned as a new value with `A` zero.
"""
zero!!

"""
    solve!!(x, ls, b, linsolver = static(:auto), λ = 0, s = nothing) -> (x, status::SolveStatus)

The may-mutate form of [`solve!`](@ref): returns the solution and the [`SolveStatus`](@ref). For a mutable system the
solution is written into `x`, which is returned; for a value system it is a new `SVector`, and after a
`NotPositiveDefinite` solve the `x` that was given.
"""
solve!!

"""
    factorize!!(ls, linsolver = static(:auto)) -> ls

The system with the factor of its undamped `A` ready to reuse, for a caller about to solve one `A` undamped with several
right-hand sides. The solutions are the same (bit for bit for a dense or sparse system, to rounding for a value system,
whose factorization is compiled into the code around it), and damped solves do not use it.

A value system is returned with its Cholesky factor (under `:auto`, `:cholesky` and `:ldl`), a value of another type;
[`sethessian`](@ref) and [`zero!!`](@ref) return one without. Every other system is returned as it is: a dense or
sparse one built with `keepfactor = static(true)` ([`makehessiansystem`](@ref)) keeps its factor from the first
undamped solve on, and any other factorizes at each solve.

# Example
```julia
ls = sethessian(makehessiansystem(static(2), :auto), SMatrix{2, 2}(2.0, 0.0, 0.0, 4.0))
ls = factorize!!(ls, :auto)
x1, status = solve!!(zerovector(ls), ls, SVector(4.0, 8.0), :auto)   # [2.0, 2.0]
x2, status = solve!!(zerovector(ls), ls, SVector(2.0, 4.0), :auto)   # [1.0, 1.0], no factorization
```
"""
factorize!!

"""
    getdiag!!(d, ls) -> d

The may-mutate form of [`getdiag!`](@ref): returns the diagonal of the undamped `A` (for a Jacobian
system, the squared column norms of `J`), written into `d` when `d` can be written, or as a new
`SVector` for a value system.
"""
getdiag!!

"""
    fillsbyvalue(ls) -> StaticBool

How the system is filled, as a property of its type: `False()` for a system filled in place, through
the storage [`getA`](@ref) (and [`getJ`](@ref), [`getr`](@ref) for a Jacobian system),
which every mutable system is; `True()` for a value system, the static Hessian system, which is filled
by [`sethessian`](@ref).
"""
fillsbyvalue

"""
    sethessian(ls, H) -> ls

The fill by value: returns the value system `ls` holding the Hessian `H` as `A` (its lower triangle, each entry rounded
once to the system's element type), without any factor of an earlier `A`. `H` is a static matrix (an `SMatrix`, an
`MMatrix` or an `SHermitianCompact`) or any matrix of the system's size. Defined only for a system that
[`fillsbyvalue`](@ref).

# Example
```julia
ls = sethessian(makehessiansystem(static(2), :auto), SMatrix{2, 2}(2.0, 0.0, 0.0, 4.0))
x, status = solve!!(zerovector(ls), ls, SVector(4.0, 8.0), :auto)   # [2.0, 2.0], Success
```
"""
sethessian
