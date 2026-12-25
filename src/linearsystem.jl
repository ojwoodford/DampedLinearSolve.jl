@enum SolveStatus Success NotPositiveDefinite Indefinite   # COV_EXCL_LINE: some Julia versions count the macro's generated code here, but never run it

# A solver is named by a Symbol or a StaticSymbol
linsolver_symbol(s::Symbol) = s
linsolver_symbol(s::StaticSymbol) = dynamic(s)

abstract type AbstractLinearSystem end
function solve! end

# A system is the matrix of the problem, with its solver's workspace, its conditioning scale and its factor. The right-hand
# side `b`, the solution `x` and the damping (`λ`, with a Marquardt scaling or `nothing`) belong to the caller, who hands
# them to each solve: `solve!(x, ls, b, linsolver, λ, scaling)`.
#
# The systems are parametric in `T`, the element type of `A` (and of its copies and factorization): Float64 or
# Float32 (precision.jl). `b` and `x`, the damping `λ` and a Marquardt scaling are Float64 whatever `T` is. A
# solve narrows `b` into the scratch `rhs` (in `T`), solves there, and widens the result into `x`.

# Static linear system: an immutable value (improvements.md item 19, stage 3). `A` is the lower triangle of the symmetric
# matrix (an `SHermitianCompact` in `T`). It is filled by value (`sethessian`), not through `getA`, which returns a value.
# `factor` is `nothing`, or, for a system that `factorize!!` returned, a `KeptFactor`: the Cholesky factor of the
# undamped `A`. It is a type parameter, so that a system without a factor has no room for one, and a function that sets a
# new `A` returns a system without it.
struct StaticLinearSystem{N, T, L, F} <: AbstractLinearSystem
    A::SHermitianCompact{N, T, L}
    factor::F
end
trianglesize(N) = (N * (N + 1)) >> 1
function StaticLinearSystem{N, T}() where {N, T}
    L = trianglesize(N)
    return StaticLinearSystem{N, T, L, Nothing}(SHermitianCompact{N, T, L}(zero(SVector{L, T})), nothing)
end
StaticLinearSystem{N}() where N = StaticLinearSystem{N, Float64}()

# The factor a static system keeps: `factors`, the upper triangular matrix that `cholesky` returned, `valid` when `A` is
# positive definite
struct KeptFactor{N, T, N2}
    factors::SMatrix{N, N, T, N2}
    valid::WordFlag
end

# The factor a dense or sparse system keeps (`keepfactor = static(true)`), of its undamped `A`: `ws`, storage of its own
# (a damped solve overwrites the system's scratch), `cs`, the conditioning scale it was computed with, and the status of
# its solves, `Success` or `Indefinite`, when `valid`. `zero!`, which begins a new fill of `A`, clears `valid`. It is
# mutable, as the system's scale is.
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
    const A_scratch::Matrix{T}
    const rhs::Vector{T}
    const cs::Vector{Float64}
    const condition::Bool
    const solver_ws::W
    scalevalid::Bool
    const factor::F
end
function DenseLinearSystem{T}(A::Matrix{T}; solver_ws::W=nothing, condition::Bool=true, factor::F=nothing) where {T, W, F}
    n = LinearAlgebra.checksquare(A)
    return DenseLinearSystem{T, W, F}(A, Matrix{T}(undef, n, n), Vector{T}(undef, n), Vector{Float64}(undef, n), condition, solver_ws, false, factor)
end
DenseLinearSystem{T}(n::Integer; kwargs...) where T = DenseLinearSystem{T}(Matrix{T}(undef, n, n); kwargs...)
DenseLinearSystem(n::Integer; kwargs...) = DenseLinearSystem{Float64}(n; kwargs...)
DenseLinearSystem(A::Matrix{T}; kwargs...) where T = DenseLinearSystem{T}(A; kwargs...)

# Sparse linear system. A direct solve factorizes `Aw`, a matrix of A's pattern with values of its own, into which it
# writes the conditioned, damped matrix, so `A` is never written; `rhs` and `sol` (length n, in `T`) are the
# right-hand side and the solution of the factorized system, and `cs` the conditioning scale of the current fill,
# valid while `scalevalid`. A system and its `copy_structure` copy share `Aw`, `rhs` and `sol`: each solve writes them
# in full before reading them; each has its own `cs`. The
# Krylov and Pardiso solves (extensions) damp `A` in place and restore its diagonal from `diag_cache`. `factor` is as
# in the dense system.
mutable struct SparseLinearSystem{T, Ti, SWS, F} <: AbstractLinearSystem
    const A::SparseMatrixCSC{T, Ti}
    const diag_inds::Vector{Ti}
    const solver_ws::SWS
    const diag_cache::Vector{T}
    const Aw::SparseMatrixCSC{T, Ti}
    const rhs::Vector{T}
    const sol::Vector{T}
    const cs::Vector{Float64}
    const condition::Bool
    scalevalid::Bool
    const factor::F
end
function SparseLinearSystem(A::SparseMatrixCSC{T, Ti}, diag_inds::Vector{Ti}, solver_ws::SWS, diag_cache::Vector{T}=copy(A.nzval[diag_inds]); condition::Bool=true, factor::F=nothing) where {T, Ti, SWS, F}
    n = size(A, 1)
    Aw = SparseMatrixCSC(A.m, A.n, A.colptr, A.rowval, similar(A.nzval))
    return SparseLinearSystem{T, Ti, SWS, F}(A, diag_inds, solver_ws, diag_cache, Aw, Vector{T}(undef, n), Vector{T}(undef, n),
                                             Vector{Float64}(undef, n), condition, false, factor)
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
makesparsews(A, ::StaticSymbol{:cholesky}) = analyzecholesky(CHOLMOD.Sparse(Symmetric(A, :U)))   # no numeric factorization: each solve does its own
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
# With `keepfactor`, the system with a place for its factor (a static system needs none: `factorize!!` returns one that has it)
keptsystem(::False, H, linsolver) = hessiansystem(H, linsolver, true)
keptsystem(::True, H::Union{StaticMatrix, StaticInt}, linsolver) = hessiansystem(H, linsolver, true)
keptsystem(::True, H, linsolver) = hessiansystem(H, linsolver, true, True())

function hessiansystem(H::SparseMatrixCSC{T}, linsolver, condition::Bool, keep::StaticBool = False()) where T
    check_eltype(T, "The sparse Hessian prototype")
    check_offers(T, :sparse, linsolver)
    A, diag_inds = ensure_diag_and_inds(H)
    sym = static(linsolver_symbol(linsolver))
    ws = makesparsews(A, sym)
    diag_cache = copy(A.nzval[diag_inds])
    return SparseLinearSystem(A, diag_inds, ws, diag_cache; condition, factor = keptsparse(keep, A, sym))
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
    return DenseLinearSystem{T}(H; solver_ws=makedensews(n, linsolver, T), condition, factor=keptdense(keep, n, static(linsolver_symbol(linsolver)), T))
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

# A zero vector of the type and length of the system's `b` and `x`: a new array, or a value for a static system
zerovector(ls::AbstractLinearSystem) = zeros(Float64, size(getA(ls), 1))
zerovector(::StaticLinearSystem{N}) where N = zero(SVector{N, Float64})

# Whether every stored value of the system's matrix is finite. An optimizer asks after a failed solve:
# damping cannot repair a non-finite matrix, so they stop retrying (each system type has a method).
isfinitesystem(ls::DenseLinearSystem) = all(isfinite, ls.A)
# By constant indices, as `quadform` reads a static system (utils.jl)
@inline isfinitesystem(ls::StaticLinearSystem{N, T, L}) where {N, T, L} = foldl(&, ntuple(i -> isfinite(@inbounds(ls.A.lowertriangle[i])), Val(L)))
isfinitesystem(ls::SparseLinearSystem) = all(isfinite, nonzeros(ls.A))


function zero!(ls::AbstractLinearSystem)
    fill!(getA(ls), zero(eltype(getA(ls))))
    return ls
end
function zero!(ls::DenseLinearSystem)
    fill!(getA(ls), zero(eltype(getA(ls))))
    ls.scalevalid = false
    dropfactor!(ls.factor)
    return ls
end
function zero!(ls::SparseLinearSystem)
    fill!(ls.A.nzval, zero(eltype(ls.A.nzval)))
    ls.scalevalid = false
    dropfactor!(ls.factor)
    return ls
end

# The may-mutate forms of the contract (`!!`). Each returns what the `!` form changes, and the caller uses what is
# returned. A system that is a mutable object implements the `!` forms: these generic methods call them and return the
# same objects, so every such system meets the `!!` forms with no method of its own. A system that is an immutable value
# (the static Hessian system), whose vectors are values too, implements the `!!` forms only, and returns new values.
zero!!(ls::AbstractLinearSystem) = (zero!(ls); ls)
@inline solve!!(x, ls::AbstractLinearSystem, b, linsolver::StaticSymbol, lambda::Float64, scaling) = (status = solve!(x, ls, b, linsolver, lambda, scaling); (x, status))
getdiag!!(d, ls::AbstractLinearSystem) = (getdiag!(d, ls); d)

# The solves' shorter forms: `:auto` without a solver, undamped without a damping. An implementation's method takes all of
# them, `solve!(x, ls, b, linsolver::StaticSymbol, lambda::Float64, scaling)`, with `scaling` a vector or `nothing`.
for f in (:solve!, :solve!!)
    @eval begin
        @inline $f(x, ls::AbstractLinearSystem, b) = $f(x, ls, b, static(:auto), 0.0, nothing)
        @inline $f(x, ls::AbstractLinearSystem, b, linsolver) = $f(x, ls, b, static(linsolver), 0.0, nothing)
        @inline $f(x, ls::AbstractLinearSystem, b, linsolver, lambda::Real) = $f(x, ls, b, static(linsolver), Float64(lambda), nothing)
        @inline $f(x, ls::AbstractLinearSystem, b, linsolver::Symbol, lambda::Real, scaling) = $f(x, ls, b, static(linsolver), Float64(lambda), scaling)
        @inline $f(x, ls::AbstractLinearSystem, b, linsolver::StaticSymbol, lambda::Union{Integer, Float32}, scaling) = $f(x, ls, b, linsolver, Float64(lambda), scaling)
    end
end

# The vectors a solve is handed, checked before they are indexed without bounds checks
@inline function checkvectors(x, ls, b, scaling)
    n = size(getA(ls), 1)
    (length(x) == n && length(b) == n && (isnothing(scaling) || length(scaling) == n)) || wronglength(x, n, b, scaling)
    return nothing
end
@noinline wronglength(x, n, b, scaling) = throw(DimensionMismatch("The system has $n variables, but x has length $(length(x)), b length $(length(b))" *
    (isnothing(scaling) ? "." : " and the damping's scaling length $(length(scaling)).")))

# The system with the factor of its undamped `A` ready, for a caller about to solve one `A` undamped with several `b`. A
# mutable system keeps its factor (or none) by itself, from the first undamped solve.
@inline factorize!!(ls::AbstractLinearSystem, ::StaticSymbol) = ls
@inline factorize!!(ls::AbstractLinearSystem, linsolver::Symbol) = factorize!!(ls, static(linsolver))
@inline factorize!!(ls::AbstractLinearSystem) = factorize!!(ls, static(:auto))

# Filling: in place, through the storage `getA` (and `getJ`, `getr`), or by value, by `sethessian`. Which one
# a system takes is a property of its type (rules.md 4, 5).
fillsbyvalue(::AbstractLinearSystem) = False()
fillsbyvalue(::StaticLinearSystem) = True()

# The static system's `!!` forms
zero!!(::StaticLinearSystem{N, T}) where {N, T} = StaticLinearSystem{N, T}()
getdiag!!(d, ls::StaticLinearSystem{N}) where N = SVector{N, Float64}(ntuple(i -> @inbounds(Float64(ls.A[i, i])), Val(N)))

# The lower triangle of `H` (column-major, as `SHermitianCompact` stores it), in `T`: each entry rounded once, as a
# store into the system's storage rounds it
@generated function lowertriangle(H::AbstractMatrix, ::Val{N}, ::Type{T}) where {N, T}
    entries = [:(T(@inbounds H[$i, $j])) for j in 1:N for i in j:N]
    return :(@inline; SVector{$(length(entries)), T}($(entries...)))
end
@inline statichessian(H::SHermitianCompact{N, T, L}, ::Type{SHermitianCompact{N, T, L}}) where {N, T, L} = H
@inline statichessian(H::AbstractMatrix, ::Type{SHermitianCompact{N, T, L}}) where {N, T, L} = SHermitianCompact{N, T, L}(lowertriangle(H, Val(N), T))
@inline sethessian(::StaticLinearSystem{N, T, L}, H) where {N, T, L} =
    StaticLinearSystem{N, T, L, Nothing}(statichessian(H, SHermitianCompact{N, T, L}), nothing)

# Copy structure for trial relinearization (LevMarDataTrial). A copy has no factor
copy_structure(::StaticLinearSystem{N, T}) where {N, T} = StaticLinearSystem{N, T}()
# (nor, for a dense or sparse system, a place for one)
copy_structure(ls::DenseLinearSystem{T, W}) where {T, W} = DenseLinearSystem{T, W, Nothing}(Matrix{T}(undef, size(ls.A)), Matrix{T}(undef, size(ls.A)), similar(ls.rhs), similar(ls.cs), ls.condition, ls.solver_ws, false, nothing)
# The copy shares the solve's scratch (`Aw`, `rhs`, `sol`): each solve writes it in full before reading it; the
# conditioning scale is per fill, so the copy has its own
copy_structure(ls::SparseLinearSystem{T, Ti, SWS}) where {T, Ti, SWS} = SparseLinearSystem{T, Ti, SWS, Nothing}(
    SparseMatrixCSC(ls.A.m, ls.A.n, ls.A.colptr, ls.A.rowval, Vector{T}(undef, length(ls.A.nzval))),
    ls.diag_inds,
    ls.solver_ws,
    copy(ls.diag_cache),
    ls.Aw,
    ls.rhs,
    ls.sol,
    similar(ls.cs),
    ls.condition,
    false,
    nothing
)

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
@inline max_diag(ls::StaticLinearSystem{N}) where N = foldl(max, ntuple(i -> @inbounds(Float64(abs(ls.A[i, i]))), Val(N)); init = 0.0)   # by constant indices, as `quadform` (utils.jl)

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
function quadratic_model_change(ls::AbstractLinearSystem, b, dx)
    return 0.5 * quadform(getA(ls), dx) + fast_dot(b, dx)
end
