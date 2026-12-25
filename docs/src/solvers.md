# Solvers

A solver is named by a `Symbol` or a `Static.StaticSymbol` when the system is built
([`makehessiansystem`](@ref), [`makejacobiansystem`](@ref)), which preallocates its workspace, and again
when it is solved ([`solve!`](@ref)); the two must agree. [`validatelinsolver`](@ref) says whether a
name is available, and [`checklinsolver`](@ref) throws, naming the package to load, when it is not.

| System (built from) | `:auto` | `:cholesky` | `:ldl` | `:qr` |
|---|---|---|---|---|
| static (`MMatrix`, `StaticMatrix`, a `StaticInt` size) | Cholesky | Cholesky | Cholesky, then LU (`Indefinite`) | LU |
| dense (`Matrix`, an `Int` size) | Cholesky | Cholesky | Bunch–Kaufman (LAPACK `sytrf`, preallocated) | column-pivoted QR of `A` |
| sparse (`SparseMatrixCSC`) | CHOLMOD (analysed once); LDLᵀ for `Float32` where CHOLMOD is `Float64` only | CHOLMOD (analysed once) | LDLᵀ (LDLFactorizations, analysed once) | sparse QR of `A` |
| Jacobian, dense (`Matrix`, an integer `m`) | QR of `[J r]`, then of `[R; √λ D^½]` | Cholesky of `JᵀJ`, formed once per linearization (BLAS `syrk`) | Bunch–Kaufman of `JᵀJ` | as `:auto` |
| Jacobian, static (a `StaticInt` `n`, `m·n ≤ 48`) | QR of `[J r]`, then of `[R; √λ D^½]` | | | as `:auto` |
| Jacobian, sparse (`SparseMatrixCSC`) | SPQR of `[J; √λ D^½]` (analysed once) | | | as `:auto` |

With Krylov.jl loaded, `:cg` and `:minres` solve dense and sparse systems (Jacobi preconditioned on a
sparse `A` whenever the damped diagonal is positive; CG reports nonpositive curvature as
`Indefinite`), and `:lsmr` solves a dense or sparse Jacobian system on `J` (not the static one). With
Pardiso.jl loaded and a Pardiso library available, `:pardiso` solves sparse systems (analysis once,
numeric factorization per solve) and dense ones through a sparse copy.

A system built with `makehessiansystem(H, linsolver; keepfactor = static(true))`, and a static system from
[`factorize!!`](@ref), reuses the factorization of its undamped `A` until `A` is replaced, under `:auto`, `:cholesky` and `:ldl` (for a static system, under `:ldl` only for a
positive-definite `A`). `:qr` factorizes at every solve, as does any solver when the system is damped; the iterative
solvers and `:pardiso` keep nothing either.

## How `:auto` chooses

`:auto` depends only on the storage: Cholesky for a static, dense or sparse `A`, the cheapest
factorization of a positive-definite matrix (CHOLMOD for a sparse one, which is supernodal and uses
threaded BLAS; LDLᵀ for a `Float32` one where this SparseArrays's CHOLMOD is `Float64` only); and QR of `J` for a Jacobian system, which works with the condition number of `J`
rather than of `JᵀJ`. An indefinite `A` fails a Cholesky factorization (`NotPositiveDefinite`);
choose `:ldl` to have it solved and reported as `Indefinite`.

`:auto` never chooses the normal equations of a dense Jacobian system (`:cholesky`, `:ldl`): choose
them for a well-conditioned `J` with `m` well above `n`, where forming `JᵀJ` (about `mn²/2`
multiply-adds, once per linearization) and factoring `JᵀJ + λD` (`n³/3` per damping) costs less
than QR (about `2mn²`). Forming `JᵀJ` squares the condition number of `J`, so on an
ill-conditioned `J` they lose accuracy that QR keeps; that is why `:auto` does not. A system built
for them with a static `n` is the dense Jacobian system, never the static one.

## The ordering of a sparse Cholesky factorization

A sparse system built for `:cholesky` or `:auto` is given a fill-reducing ordering when it is analysed. The ordering is
chosen from the sparsity pattern: AMD, or METIS's nested dissection where factorizing is expensive enough for the time METIS takes to be
repaid and METIS leaves fewer operations. There is no option for it. A package with its own CHOLMOD factorization gets the same choice from
[`analyzecholesky`](@ref).

## The static Jacobian system

A Jacobian system with a static number of variables `n` (a `StaticInt`), a dense Jacobian and a QR
solver (`:auto` or `:qr`) is static when `m·n ≤ 48`, a threshold measured against the dense Jacobian system on Julia 1.10
and 1.13 (a starting value, not a tuned one). The caller decides whether `n` is static.
