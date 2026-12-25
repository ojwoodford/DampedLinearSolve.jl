# Tutorial: solving damped systems

```@meta
DocTestSetup = :(using DampedLinearSolve, LinearAlgebra, SparseArrays, Static)
```

## A dense Hessian

```jldoctest dense
julia> H = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]; g = [1.0, 0.0, -1.0];

julia> ls = makehessiansystem(copy(H), :ldl);    # Bunch–Kaufman workspace preallocated

julia> x = zerovector(ls);

julia> solve!(x, ls, g, :ldl, 0.1)
Success::SolveStatus = 0

julia> x ≈ (H + 0.1I) \ g                        # the damped Newton step is -x
true

julia> quadratic_model_change(ls, g, -x) < 0     # a descent step
true
```

An indefinite matrix is reported, not hidden:

```jldoctest dense
julia> getA(ls)[1, 1] = -4.0; solve!(x, ls, g, :ldl)
Indefinite::SolveStatus = 2

julia> solve!(x, makehessiansystem(copy(getA(ls)), :cholesky), g, :cholesky)
NotPositiveDefinite::SolveStatus = 1
```

## A sparse Hessian

The sparse system writes into the prototype's storage; its symbolic analysis is done once, when the
system is built.

```jldoctest sparse
julia> H = spdiagm(-1 => fill(-1.0, 4), 0 => fill(2.5, 5), 1 => fill(-1.0, 4));

julia> ls = makehessiansystem(copy(H), :auto); x = zerovector(ls);

julia> solve!(x, ls, ones(5), :auto, 1e-3)
Success::SolveStatus = 0

julia> x ≈ (Matrix(H) + 1e-3I) \ ones(5)
true

julia> max_diag(ls)
2.5
```

## A Jacobian system

A Jacobian system holds `J` and `r`; the caller writes them, forms the `b = Jᵀr` to solve for with
[`gradient!`](@ref), and marks the old factorization stale with [`markstale!`](@ref).

```jldoctest jacobian
julia> J = [1.0 0.0; 1.0 1.0; 1.0 2.0; 1.0 3.0]; r = [1.0, 2.0, 2.0, 4.0];

julia> ls = makejacobiansystem(4, 2, :auto); A = getA(ls); b = zerovector(ls); x = zerovector(ls);

julia> getJ(A) .= J; getr(A) .= r; gradient!(b, A); markstale!(A);

julia> b ≈ J' * r
true

julia> solve!(x, ls, b, :auto)
Success::SolveStatus = 0

julia> x ≈ J \ r                                 # the least-squares solution
true

julia> solve!(x, ls, b, :auto, 0.5); x ≈ (J' * J + 0.5I) \ (J' * r)
true
```

The factorization of `J` is kept between the two solves: a new damping refactors only an `n × n`
block. A spare system for a trial point comes from [`copy_structure`](@ref).

The same system built for `:cholesky` solves the normal equations instead: it forms `JᵀJ` once per
linearization and factors `JᵀJ + λI` for each damping. That is cheaper than QR when `m` is well
above `n`, and squares the condition number of `J`, so it suits a well-conditioned `J`.

```jldoctest jacobian
julia> ne = makejacobiansystem(4, 2, :cholesky); B = getA(ne); y = zerovector(ne);

julia> getJ(B) .= J; getr(B) .= r; gradient!(b, B); markstale!(B);

julia> solve!(y, ne, b, :cholesky, 0.5)
Success::SolveStatus = 0

julia> y ≈ x                                     # the damped solution of the QR-built system
true
```
