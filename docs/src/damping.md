# Damping

```@meta
DocTestSetup = :(using DampedLinearSolve, LinearAlgebra, SparseArrays, Static)
```

A solve takes its damping as arguments ([`solve!`](@ref)), and solves `(A + λD) x = b`:

- `solve!(x, ls, b, linsolver, λ)`: `D = I`, the damping of Levenberg's method;
- `solve!(x, ls, b, linsolver, λ, s)`: `D = Diagonal(s)`, with `s` in the units of the diagonal of `A` (not squared).
  With `s` built from the diagonal of `A` this is Marquardt's damping, which makes the step invariant
  to a rescaling of the variables. [`getdiag!`](@ref) writes the undamped diagonal (for a Jacobian system
  the squared column norms of `J`) for building `s`.

The rules:

- **Not stored.** The damping is of that solve alone. It is applied to a scratch copy (dense and static systems),
  to the diagonal with the original restored afterwards (sparse systems), or as extra rows `√λ D^½` of the
  least-squares problem (Jacobian systems). `A` and `b` are left exactly as they were, so the same fill can be solved
  at many dampings, and returning to an earlier damping gives the identical `x`. `λ = 0` is undamped.
- **Never chosen.** The system does not pick or update `λ`. [`dampingfloor`](@ref) says how small a
  damping, relative to the diagonal, its solver still resolves: about `eps(T)` for a
  factorization of `A + λD`, and `eps(T)^2` for QR of `J`, with `T` the system's element type. [`max_diag`](@ref) gives the scale.

```jldoctest
julia> ls = makehessiansystem([2.0 0.0; 0.0 8.0], :auto); b = [1.0, 1.0]; x = zeros(2);

julia> solve!(x, ls, b, :auto, 0.5, [2.0, 8.0]); x ≈ [1/3, 1/12]
true

julia> solve!(x, ls, b, :auto); x ≈ [1/2, 1/8]
true

julia> getA(ls)
2×2 Matrix{Float64}:
 2.0  0.0
 0.0  8.0
```
