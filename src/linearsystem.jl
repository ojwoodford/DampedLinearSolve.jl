@enum SolveStatus Success NotPositiveDefinite Indefinite   # COV_EXCL_LINE: some Julia versions count the macro's generated code here, but never run it

# A solver is named by a Symbol or a StaticSymbol
linsolver_symbol(s::Symbol) = s
linsolver_symbol(s::StaticSymbol) = dynamic(s)

abstract type AbstractLinearSystem end
function solve! end
function dampen! end

# The systems are parametric in `T`, the element type of `A` (and of its copies and factorization): Float64 or
# Float32 (precision.jl). `b` and `x`, the damping `λ` and a Marquardt scaling are Float64 whatever `T` is. A
# solve narrows `b` into the scratch `rhs` (in `T`), solves there, and widens the result into `x`.

# Static linear system: an immutable value (improvements.md item 19, stage 3). `A` is the lower triangle of the symmetric
# matrix (an `SHermitianCompact` in `T`), `b` and `x` are `SVector`s in Float64. The damping is `lambda` and, when
# `scaled`, the Marquardt scaling `scaling`: the scaling is always an `SVector`, and `scaled` says whether it applies, so
# that the type of the system is the same whichever `dampen!!` set it. A function of the contract that changes the
# system returns a new value (its `!!` form); the `!` forms are not defined for it. It is filled by value
# (`setsystem`, or `setgradient` for a new `b` alone), not through `getA` and `getb`, which return values.
# `factor` is `nothing`, or, for a system built with `keepfactor = static(true)`, a `KeptFactor`: the Cholesky factor of
# the undamped `A`, once an undamped solve has computed it. What sets a new `A` drops it; everything else carries it. It
# is a type parameter, so that a system that keeps no factor has the size it would have without the field.
struct StaticLinearSystem{N, T, L, F} <: AbstractLinearSystem
    A::SHermitianCompact{N, T, L}
    b::SVector{N, Float64}
    x::SVector{N, Float64}
    lambda::Float64
    scaling::SVector{N, Float64}
    scaled::WordFlag
    factor::F
end
trianglesize(N) = (N * (N + 1)) >> 1
StaticLinearSystem{N, T}() where {N, T} = StaticLinearSystem{N, T}(nothing)
function StaticLinearSystem{N, T}(factor::F) where {N, T, F}
    L = trianglesize(N)
    z = zero(SVector{N, Float64})
    return StaticLinearSystem{N, T, L, F}(SHermitianCompact{N, T, L}(zero(SVector{L, T})), z, z, 0.0, z, false, factor)
end
StaticLinearSystem{N}() where N = StaticLinearSystem{N, Float64}()

# The factor a static system keeps: `factors`, the upper triangular matrix that `cholesky` returned, when `valid`
struct KeptFactor{N, T, N2}
    factors::SMatrix{N, N, T, N2}
    valid::WordFlag
end
KeptFactor{N, T}() where {N, T} = KeptFactor{N, T, N * N}(zero(SMatrix{N, N, T, N * N}), false)
# The system's `factor` field when its `A` is replaced: no factor
@inline dropfactor(::Nothing) = nothing
@inline dropfactor(k::KeptFactor{N, T, N2}) where {N, T, N2} = KeptFactor{N, T, N2}(k.factors, false)

# The factor a dense or sparse system keeps (`keepfactor = static(true)`), of its undamped `A`: `ws`, storage of its own
# (a damped solve overwrites the system's scratch), `cs`, the conditioning scale it was computed with, and the status of
# its solves, `Success` or `Indefinite`, when `valid`. `zero!`, which begins a new fill of `A`, clears `valid`. It is
# mutable, so the systems that share an `A` (`sharex`) share it.
mutable struct KeptFactorization{WS}
    const ws::WS
    const cs::Vector{Float64}
    status::SolveStatus
    valid::Bool
end
KeptFactorization(ws, n::Integer) = KeptFactorization(ws, Vector{Float64}(undef, n), NotPositiveDefinite, false)
@inline dropfactor!(::Nothing) = nothing
@inline dropfactor!(k::KeptFactorization) = (k.valid = false; nothing)

# Dense linear system. `solver_ws` holds preallocated factorization or Krylov workspaces
# (`nothing` when the solver needs none), built by `makedensews`. `rhs` (length n, in `T`) holds the
# right-hand side of the factorized system and then its solution.
# `cs` is the conditioning scale of the current fill, valid while `scalevalid` (`zero!` clears it), and `condition`
# the internal switch (conditioning.jl). `factor` is `nothing` or a `KeptFactorization`; its type is a parameter, so a
# system that keeps none has the size it would have without the field.
mutable struct DenseLinearSystem{T, W, F} <: AbstractLinearSystem
    const A::Matrix{T}
    const b::Vector{Float64}
    const x::Vector{Float64}
    const A_scratch::Matrix{T}
    const rhs::Vector{T}
    const cs::Vector{Float64}
    const condition::Bool
    const solver_ws::W
    lambda::Float64
    scaling::Union{Nothing, Vector{Float64}}
    scalevalid::Bool
    const factor::F
end
function DenseLinearSystem{T}(A::Matrix{T}, b::Vector{Float64}, x::Vector{Float64}, A_scratch::Matrix{T}, solver_ws::W, lambda, scaling; condition::Bool=true, factor::F=nothing) where {T, W, F}
    n = length(b)
    return DenseLinearSystem{T, W, F}(A, b, x, A_scratch, Vector{T}(undef, n), Vector{Float64}(undef, n), condition, solver_ws, lambda, scaling, false, factor)
end
function DenseLinearSystem{T}(A::Matrix{T}, b::Vector{Float64}, x::Vector{Float64}, A_scratch::Matrix{T}, lambda, scaling; condition::Bool=true) where T
    return DenseLinearSystem{T}(A, b, x, A_scratch, nothing, lambda, scaling; condition)
end
function DenseLinearSystem{T}(n::Integer; solver_ws=nothing, condition::Bool=true, factor=nothing) where T
    return DenseLinearSystem{T}(Matrix{T}(undef, n, n), Vector{Float64}(undef, n), Vector{Float64}(undef, n), Matrix{T}(undef, n, n), solver_ws, 0.0, nothing; condition, factor)
end
function DenseLinearSystem{T}(A::Matrix{T}, b::Vector{Float64}, x::Vector{Float64}, A_scratch::Matrix{T}=Matrix{T}(undef, size(A)); solver_ws=nothing, condition::Bool=true, factor=nothing) where T
    return DenseLinearSystem{T}(A, b, x, A_scratch, solver_ws, 0.0, nothing; condition, factor)
end
DenseLinearSystem(n::Integer; kwargs...) = DenseLinearSystem{Float64}(n; kwargs...)
DenseLinearSystem(A::Matrix{T}, b::Vector{Float64}, x::Vector{Float64}; kwargs...) where T = DenseLinearSystem{T}(A, b, x; kwargs...)

# Sparse linear system. A direct solve factorizes `Aw`, a matrix of A's pattern with values of its own, into which it
# writes the conditioned, damped matrix, so `A` is never written; `rhs` and `sol` (length n, in `T`) are the
# right-hand side and the solution of the factorized system, and `cs` the conditioning scale of the current fill,
# valid while `scalevalid`. A system and its `copy_structure` copy share `Aw`, `rhs` and `sol`: each solve writes them
# in full before reading them; each has its own `cs`. The
# Krylov and Pardiso solves (extensions) damp `A` in place and restore its diagonal from `diag_cache`. `factor` is as
# in the dense system.
mutable struct SparseLinearSystem{T, Ti, SWS, F} <: AbstractLinearSystem
    const A::SparseMatrixCSC{T, Ti}
    const b::Vector{Float64}
    const x::Vector{Float64}
    const diag_inds::Vector{Ti}
    const solver_ws::SWS
    const diag_cache::Vector{T}
    const Aw::SparseMatrixCSC{T, Ti}
    const rhs::Vector{T}
    const sol::Vector{T}
    const cs::Vector{Float64}
    const condition::Bool
    lambda::Float64
    scaling::Union{Nothing, Vector{Float64}}
    scalevalid::Bool
    const factor::F
end
function SparseLinearSystem(A::SparseMatrixCSC{T, Ti}, b::Vector{Float64}, x::Vector{Float64}, diag_inds::Vector{Ti}, solver_ws::SWS, diag_cache::Vector{T}=copy(A.nzval[diag_inds]); condition::Bool=true, factor::F=nothing) where {T, Ti, SWS, F}
    n = length(b)
    Aw = SparseMatrixCSC(A.m, A.n, A.colptr, A.rowval, similar(A.nzval))
    return SparseLinearSystem{T, Ti, SWS, F}(A, b, x, diag_inds, solver_ws, diag_cache, Aw, Vector{T}(undef, n), Vector{T}(undef, n),
                                             Vector{Float64}(undef, n), condition, 0.0, nothing, false, factor)
end

systemeltype(::StaticLinearSystem{N, T}) where {N, T} = T
systemeltype(::DenseLinearSystem{T}) where T = T
systemeltype(::SparseLinearSystem{T}) where T = T

function ensure_diag_and_inds(A::SparseMatrixCSC{T, Ti}) where {T, Ti}
    @assert A.m == A.n "Hessian matrix must be square"
    n = A.n
    diag_inds = Vector{Ti}(undef, n)
    missing_diag = false
    for col in 1:n
        found = false
        for idx in nzrange(A, col)
            if A.rowval[idx] == col
                diag_inds[col] = idx
                found = true
                break
            end
        end
        if !found
            missing_diag = true
            break
        end
    end

    if !missing_diag
        return A, diag_inds
    end

    # Insert structural zeros on the diagonal. The result is a new matrix with a different
    # `nzval` layout from `A`, so `fdf!` is then handed this matrix, not the caller's prototype.
    I = Ti[]
    J = Ti[]
    V = T[]
    sizehint!(I, nnz(A) + n)
    sizehint!(J, nnz(A) + n)
    sizehint!(V, nnz(A) + n)
    for col in 1:n
        has_diag = false
        for idx in nzrange(A, col)
            r = A.rowval[idx]
            if r == col
                has_diag = true
            end
            push!(I, r)
            push!(J, col)
            push!(V, A.nzval[idx])
        end
        if !has_diag
            push!(I, col)
            push!(J, col)
            push!(V, zero(T))
        end
    end
    new_A = sparse(I, J, V, n, n)::SparseMatrixCSC{T, Ti}
    new_diag_inds = Vector{Ti}(undef, n)
    for col in 1:n
        for idx in nzrange(new_A, col)
            if new_A.rowval[idx] == col
                new_diag_inds[col] = idx
                break
            end
        end
    end
    return new_A, new_diag_inds
end

# `:auto` is CHOLMOD where it factorizes the element type (Float64, and Float32 from SparseArrays 1.13: CHOLMOD_SINGLE),
# as the dense and static `:auto` are Cholesky; otherwise LDLᵀ (LDLFactorizations), which is generic. CHOLMOD is
# supernodal and threaded through BLAS, which LDLFactorizations is not: on a reduced camera system a quarter full it
# factorizes 12 to 30 times faster.
makesparsews(A::SparseMatrixCSC{T}, ::StaticSymbol{:auto}) where T =
    offers_eltype(T, :sparse, static(:cholesky)) ? makesparsews(A, static(:cholesky)) : makesparsews(A, static(:ldl))
makesparsews(A, ::StaticSymbol{:ldl}) = LDLFactorizations.ldl_analyze(A)
makesparsews(A, ::StaticSymbol{:cholesky}) = SparseArrays.cholesky(Symmetric(A, :U); check=false)
makesparsews(A, ::StaticSymbol{:qr}) = nothing
makesparsews(A, ::StaticSymbol{S}) where S = nothing
makesparsews(A, s::Symbol) = makesparsews(A, static(s))

# The prototype's element type is the system's (Float64 or Float32, precision.jl); a solver that does not offer it
# is an ArgumentError here, before anything is built (decision 10).
# `makehessiansystem` builds the system conditioned (conditioning.jl); `hessiansystem(H, linsolver, condition)` is the
# internal builder, whose `condition = false` (for tests only) builds a conditioned system type unconditioned. The
# static systems are never conditioned and ignore it.
makehessiansystem(H::AbstractMatrix, linsolver; keepfactor::StaticBool = False()) = keptsystem(keepfactor, H, linsolver)
makehessiansystem(n::Union{Integer, StaticInt}, linsolver; keepfactor::StaticBool = False()) = keptsystem(keepfactor, n, linsolver)
# With `keepfactor`, the system with a place for its factor
keptsystem(::False, H, linsolver) = hessiansystem(H, linsolver, true)
keptsystem(::True, H::Union{StaticMatrix, StaticInt}, linsolver) = withkeptfactor(hessiansystem(H, linsolver, true))
keptsystem(::True, H, linsolver) = hessiansystem(H, linsolver, true, True())
withkeptfactor(::StaticLinearSystem{N, T}) where {N, T} = StaticLinearSystem{N, T}(KeptFactor{N, T}())

function hessiansystem(H::SparseMatrixCSC{T}, linsolver, condition::Bool, keep::StaticBool = False()) where T
    check_eltype(T, "The sparse Hessian prototype")
    check_offers(T, :sparse, linsolver)
    A, diag_inds = ensure_diag_and_inds(H)
    sym = static(linsolver_symbol(linsolver))
    ws = makesparsews(A, sym)
    diag_cache = copy(A.nzval[diag_inds])
    return SparseLinearSystem(A, zeros(Float64, size(A, 1)), zeros(Float64, size(A, 1)), diag_inds, ws, diag_cache; condition, factor = keptsparse(keep, A, sym))
end

# A static prototype gives the type of the static system, which holds its own values (an `MMatrix` is not written)
function hessiansystem(H::StaticMatrix{N, N}, linsolver, ::Bool) where N
    T = eltype(H)
    check_eltype(T, "The static Hessian prototype")
    check_offers(T, :static, linsolver)
    return StaticLinearSystem{N, T}()
end

# Preallocated workspace for a dense solve, or `nothing`. Extensions add methods for their solvers.
# `T` is the element type of the system the workspace is for
makedensews(n, s, ::Type{T}=Float64) where T = makedensews(n, static(linsolver_symbol(s)), T)
makedensews(n, ::StaticSymbol{:ldl}, ::Type{T}) where T = DenseLDLWorkspace{T}(n)
makedensews(n, ::StaticSymbol, ::Type) = nothing

function hessiansystem(H::Matrix{T}, linsolver, condition::Bool, keep::StaticBool = False()) where T
    check_eltype(T, "The dense Hessian prototype")
    check_offers(T, :dense, linsolver)
    n = size(H, 1)
    return DenseLinearSystem{T}(H, zeros(Float64, n), zeros(Float64, n); solver_ws=makedensews(n, linsolver, T), condition, factor=keptdense(keep, n, static(linsolver_symbol(linsolver)), T))
end

# Another dense prototype (a `Diagonal`, a `Symmetric`, ...) is copied into a `Matrix` of its element type
function hessiansystem(H::AbstractMatrix, linsolver, condition::Bool, keep::StaticBool = False())
    T = eltype(H)
    check_eltype(T, "The Hessian prototype")
    return hessiansystem(Matrix{T}(H), linsolver, condition, keep)
end

# Without a prototype: a system of `n` variables, in Float64, static (StaticArrays) when `n` is a
# `StaticInt` and dense when it is an `Int`. The caller decides which by the type of `n`.
hessiansystem(n::StaticInt, linsolver, ::Bool) = StaticLinearSystem{dynamic(n), Float64}()
hessiansystem(n::Integer, linsolver, condition::Bool, keep::StaticBool = False()) =
    DenseLinearSystem{Float64}(Int(n); solver_ws=makedensews(Int(n), linsolver), condition, factor=keptdense(keep, Int(n), static(linsolver_symbol(linsolver)), Float64))

# The place for a kept factor, for the solvers that factorize `A` by a method that is kept: `nothing` for the others
# (`:qr`, the iterative solvers, Pardiso), whose system is then as without `keepfactor`
const KeptSolver = Union{StaticSymbol{:auto}, StaticSymbol{:cholesky}, StaticSymbol{:ldl}}
keptdense(::StaticBool, n, linsolver, ::Type) = nothing
keptdense(::True, n, ::Union{StaticSymbol{:auto}, StaticSymbol{:cholesky}}, ::Type{T}) where T = KeptFactorization((factors = Matrix{T}(undef, n, n),), n)
keptdense(::True, n, ::StaticSymbol{:ldl}, ::Type{T}) where T = KeptFactorization((factors = Matrix{T}(undef, n, n), ipiv = Vector{LinearAlgebra.BlasInt}(undef, n)), n)
keptsparse(::StaticBool, A, linsolver) = nothing
keptsparse(::True, A, linsolver::KeptSolver) = KeptFactorization(makesparsews(A, linsolver), size(A, 1))

getA(ls::AbstractLinearSystem) = ls.A
getb(ls::AbstractLinearSystem) = ls.b
getx(ls::AbstractLinearSystem) = ls.x

# Whether every stored value of the system's matrix is finite. An optimizer asks after a failed solve:
# damping cannot repair a non-finite matrix, so they stop retrying (each system type has a method).
isfinitesystem(ls::DenseLinearSystem) = all(isfinite, ls.A)
isfinitesystem(ls::StaticLinearSystem) = all(isfinite, ls.A.lowertriangle)
isfinitesystem(ls::SparseLinearSystem) = all(isfinite, nonzeros(ls.A))


function zero!(ls::AbstractLinearSystem)
    fill!(getb(ls), zero(eltype(getb(ls))))
    fill!(getA(ls), zero(eltype(getA(ls))))
    return ls
end
function zero!(ls::DenseLinearSystem)
    fill!(getb(ls), zero(eltype(getb(ls))))
    fill!(getA(ls), zero(eltype(getA(ls))))
    ls.scalevalid = false
    dropfactor!(ls.factor)
    return ls
end
function zero!(ls::SparseLinearSystem)
    fill!(ls.b, zero(eltype(ls.b)))
    fill!(ls.A.nzval, zero(eltype(ls.A.nzval)))
    ls.scalevalid = false
    dropfactor!(ls.factor)
    return ls
end

# Unified damping interface: dampen! records, solve! applies
dampen!(ls::AbstractLinearSystem, lambda::Real) = (ls.lambda = convert(eltype(getb(ls)), lambda); ls.scaling = nothing; ls)
dampen!(ls::AbstractLinearSystem, lambda::Real, scaling) = (ls.lambda = convert(eltype(getb(ls)), lambda); ls.scaling = scaling; ls)

# The may-mutate forms of the contract (`!!`). Each returns the system (`solve!!` the system and the status), and the
# caller uses what is returned. A system that is a mutable object implements the `!` forms: these generic methods call
# them and return the same object, so every such system meets the `!!` forms with no method of its own. A system that
# is an immutable value (the static Hessian system) implements the `!!` forms only, and returns a new value.
zero!!(ls::AbstractLinearSystem) = (zero!(ls); ls)
dampen!!(ls::AbstractLinearSystem, lambda::Real) = (dampen!(ls, lambda); ls)
dampen!!(ls::AbstractLinearSystem, lambda::Real, scaling) = (dampen!(ls, lambda, scaling); ls)
solve!!(ls::AbstractLinearSystem, linsolver) = (status = solve!(ls, linsolver); (ls, status))
solve!!(ls::AbstractLinearSystem) = solve!!(ls, static(:auto))
getdiag!!(d, ls::AbstractLinearSystem) = (getdiag!(d, ls); d)
# Writes `x` into the system's solution (a step the caller formed, or the solution negated): in place, unless `x` is the
# system's own storage already
setx!!(ls::AbstractLinearSystem, x) = (x === getx(ls) || copyto!(getx(ls), x); ls)

# Filling: in place, through the storage `getA` and `getb` (and `getJ`, `getr`), or by value, by `setsystem`. Which one
# a system takes is a property of its type (rules.md 4, 5).
fillsbyvalue(::AbstractLinearSystem) = False()
fillsbyvalue(::StaticLinearSystem) = True()

# The static system's `!!` forms
zero!!(ls::StaticLinearSystem{N, T, L, F}) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(SHermitianCompact{N, T, L}(zero(SVector{L, T})), zero(SVector{N, Float64}), ls.x, ls.lambda, ls.scaling, ls.scaled, dropfactor(ls.factor))
dampen!!(ls::StaticLinearSystem{N, T, L, F}, lambda::Real) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(ls.A, ls.b, ls.x, Float64(lambda), ls.scaling, false, ls.factor)
dampen!!(ls::StaticLinearSystem, lambda::Real, ::Nothing) = dampen!!(ls, lambda)
dampen!!(ls::StaticLinearSystem{N, T, L, F}, lambda::Real, scaling) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(ls.A, ls.b, ls.x, Float64(lambda), SVector{N, Float64}(scaling), true, ls.factor)
getdiag!!(d, ls::StaticLinearSystem{N}) where N = SVector{N, Float64}(ntuple(i -> @inbounds(Float64(ls.A[i, i])), Val(N)))
setx!!(ls::StaticLinearSystem{N, T, L, F}, x) where {N, T, L, F} = StaticLinearSystem{N, T, L, F}(ls.A, ls.b, SVector{N, Float64}(x), ls.lambda, ls.scaling, ls.scaled, ls.factor)

# The lower triangle of `H` (column-major, as `SHermitianCompact` stores it), in `T`: each entry rounded once, as a
# store into the system's storage rounds it
@generated function lowertriangle(H::AbstractMatrix, ::Val{N}, ::Type{T}) where {N, T}
    entries = [:(T(@inbounds H[$i, $j])) for j in 1:N for i in j:N]
    return :(@inline; SVector{$(length(entries)), T}($(entries...)))
end
@inline statichessian(H::SHermitianCompact{N, T, L}, ::Type{SHermitianCompact{N, T, L}}) where {N, T, L} = H
@inline statichessian(H::AbstractMatrix, ::Type{SHermitianCompact{N, T, L}}) where {N, T, L} = SHermitianCompact{N, T, L}(lowertriangle(H, Val(N), T))
@inline setsystem(ls::StaticLinearSystem{N, T, L, F}, g, H) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(statichessian(H, SHermitianCompact{N, T, L}), SVector{N, Float64}(g), ls.x, ls.lambda, ls.scaling, ls.scaled, dropfactor(ls.factor))
# A new gradient for the same Hessian: `A`, its factor if one is kept, and the damping as they are
@inline setgradient(ls::StaticLinearSystem{N, T, L, F}, g) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(ls.A, SVector{N, Float64}(g), ls.x, ls.lambda, ls.scaling, ls.scaled, ls.factor)

# Copy structure for trial relinearization (LevMarDataTrial)
# The static system's copy is a value with `A` and `b` zero, and `x` and the damping of the original. A copy has no factor
copy_structure(ls::StaticLinearSystem{N, T, L, F}) where {N, T, L, F} =
    StaticLinearSystem{N, T, L, F}(SHermitianCompact{N, T, L}(zero(SVector{L, T})), zero(SVector{N, Float64}), ls.x, ls.lambda, ls.scaling, ls.scaled, dropfactor(ls.factor))
# (nor, for a dense or sparse system, a place for one)
copy_structure(ls::DenseLinearSystem{T, W}) where {T, W} = DenseLinearSystem{T, W, Nothing}(Matrix{T}(undef, size(ls.A)), Vector{Float64}(undef, length(ls.b)), ls.x, Matrix{T}(undef, size(ls.A)), Vector{T}(undef, length(ls.b)), Vector{Float64}(undef, length(ls.b)), ls.condition, ls.solver_ws, ls.lambda, ls.scaling, false, nothing)
# The copy shares the solve's scratch (`Aw`, `rhs`, `sol`): each solve writes it in full before reading it; the
# conditioning scale is per fill, so the copy has its own
copy_structure(ls::SparseLinearSystem{T, Ti, SWS}) where {T, Ti, SWS} = SparseLinearSystem{T, Ti, SWS, Nothing}(
    SparseMatrixCSC(ls.A.m, ls.A.n, ls.A.colptr, ls.A.rowval, Vector{T}(undef, length(ls.A.nzval))),
    Vector{Float64}(undef, length(ls.b)),
    ls.x,
    ls.diag_inds,
    ls.solver_ws,
    copy(ls.diag_cache),
    ls.Aw,
    ls.rhs,
    ls.sol,
    similar(ls.cs),
    ls.condition,
    ls.lambda,
    ls.scaling,
    false,
    nothing
)

# A system and its sharex form share A, so they share the fill, its conditioning scale and its kept factor
# A value cannot share storage: the static system's `sharex` is a copy holding `from`'s `x`
sharex(ls::StaticLinearSystem{N, T, L, F}, from) where {N, T, L, F} = StaticLinearSystem{N, T, L, F}(ls.A, ls.b, getx(from), ls.lambda, ls.scaling, ls.scaled, ls.factor)
sharex(ls::DenseLinearSystem{T, W, F}, from) where {T, W, F} = ls.x === from.x ? ls : DenseLinearSystem{T, W, F}(ls.A, ls.b, from.x, ls.A_scratch, ls.rhs, ls.cs, ls.condition, ls.solver_ws, ls.lambda, ls.scaling, ls.scalevalid, ls.factor)
sharex(ls::SparseLinearSystem{T, Ti, SWS, F}, from) where {T, Ti, SWS, F} = ls.x === from.x ? ls : SparseLinearSystem{T, Ti, SWS, F}(ls.A, ls.b, from.x, ls.diag_inds, ls.solver_ws, ls.diag_cache, ls.Aw, ls.rhs, ls.sol, ls.cs, ls.condition, ls.lambda, ls.scaling, ls.scalevalid, ls.factor)

# Diagonal operations for damping
function uniformscaling!(A::AbstractMatrix, k)
    LinearAlgebra.checksquare(A)
    @inbounds for i in axes(A, 1)
        A[i, i] += k
    end
end

function uniformscaling!(ls, k)
    uniformscaling!(getA(ls), k)
end

# The sparse system damps A in place, so these first save the undamped diagonal, from which every
# sparse solve restores it afterwards. Saving here, when the damping is applied, means a solve
# leaves A as it found it however A was written.
function uniformscaling!(ls::SparseLinearSystem, k)
    @inbounds for (i, idx) in enumerate(ls.diag_inds)
        ls.diag_cache[i] = ls.A.nzval[idx]
        ls.A.nzval[idx] += k
    end
end

# A Float64, whatever the element type of A
function max_diag(A::AbstractMatrix)
    LinearAlgebra.checksquare(A)
    m = 0.0
    @inbounds for i in axes(A, 1)
        m = max(m, Float64(abs(A[i, i])))
    end
    return m
end
function max_diag(ls::SparseLinearSystem)
    m = 0.0
    @inbounds for idx in ls.diag_inds
        m = max(m, Float64(abs(ls.A.nzval[idx])))
    end
    return m
end
max_diag(ls) = max_diag(getA(ls))

function damp_marquardt!(A::AbstractMatrix, scaling, dlambda)
    LinearAlgebra.checksquare(A)
    @inbounds for i in axes(A, 1)
        A[i, i] += dlambda * scaling[i]
    end
end
function damp_marquardt!(ls::SparseLinearSystem, scaling, dlambda)
    @inbounds for (i, idx) in enumerate(ls.diag_inds)
        ls.diag_cache[i] = ls.A.nzval[idx]
        ls.A.nzval[idx] += dlambda * scaling[i]
    end
end
damp_marquardt!(ls, scaling, dlambda) = damp_marquardt!(getA(ls), scaling, dlambda)

# A value equal for two prototypes from which systems of the same structure are built, for a caller
# that caches systems. A package with its own prototype type adds a method.
structurekey(H::AbstractMatrix) = (typeof(H), size(H))

# The diagonal of the undamped A, written into d
function getdiag!(d::AbstractVector, ls::AbstractLinearSystem)
    A = getA(ls)
    @inbounds for i in axes(A, 1)
        d[i] = A[i, i]
    end
    return d
end
function getdiag!(d::AbstractVector, ls::SparseLinearSystem)
    @inbounds for (i, idx) in enumerate(ls.diag_inds)
        d[i] = ls.A.nzval[idx]
    end
    return d
end

# The smallest damping the solver resolves, relative to the diagonal: below about eps times the
# diagonal, Cholesky of A + λD no longer sees the damping. The Jacobian system, solved by QR of J,
# tolerates about eps² (see jacobiansystem.jl). eps of the system's element type; a Float64.
dampingfloor(ls) = Float64(eps(systemeltype(ls)))

# Change in the undamped quadratic model, 0.5 dx'H dx + g'dx, for a step dx (negative for a
# descent step)
function quadratic_model_change(ls::AbstractLinearSystem, dx)
    return 0.5 * quadform(getA(ls), dx) + fast_dot(getb(ls), dx)
end
