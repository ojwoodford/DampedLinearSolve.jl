# The linsolver a sparse system's solver workspace was built for by `makesparsews`, as text, for
# the error raised when `solve!` is asked for another solver. Extensions add methods for their
# workspace types.
builtfor(::LDLFactorizations.LDLFactorization) = ":auto or :ldl"
builtfor(::SparseArrays.CHOLMOD.Factor) = ":auto or :cholesky"
builtfor(::Nothing) = ":qr"
builtfor(ws) = "an unknown solver (workspace type $(typeof(ws)))"

# The error for a system solved with a solver it was not built for: a system is solved with the
# linsolver it was built for, so only a caller that mixes the two can reach it.
solverworkspace(ls) = ls.solver_ws
function solvermismatch(ls, asked::Symbol)
    throw(ArgumentError("Internal inconsistency: solve! was asked for linsolver = :$asked, but this " *
        "$(nameof(typeof(ls))) was built by makehessiansystem or makejacobiansystem for linsolver = $(builtfor(solverworkspace(ls))). " *
        "A linear system must be solved with the linsolver it was built for."))
end

validatelinsolver(::StaticSymbol{:auto}) = true
validatelinsolver(::StaticSymbol{:cholesky}) = true
validatelinsolver(::StaticSymbol{:ldl}) = true
validatelinsolver(::StaticSymbol{:qr}) = true
validatelinsolver(::StaticSymbol{S}) where S = false
validatelinsolver(s::Symbol) = validatelinsolver(static(s))

# Checks on the Hessian prototype `H` of a system of `n` variables, run before the system is built
checkhessian(H, n::Integer) = nothing
function checkhessian(H::AbstractMatrix, n::Integer)
    size(H) == (n, n) || throw(DimensionMismatch("Hessian prototype H has size $(size(H)), but the variables have $n degrees of freedom, so H must be $n×$n."))
    return nothing
end

function checklinsolver(s::Symbol)
    validatelinsolver(s) && return true
    if s === :pardiso
        throw(ArgumentError("Linear solver :pardiso requires Pardiso.jl. Please run `using Pardiso` first."))
    elseif s in (:cg, :minres, :lsmr)
        throw(ArgumentError("Linear solver :$s requires Krylov.jl. Please run `using Krylov` first."))
    end
    throw(ArgumentError("Unknown linear solver: $s"))
end
checklinsolver(s::StaticSymbol) = checklinsolver(dynamic(s))

# Indefiniteness tests on a factorization's pivots. A pivot counts as negative when it is below
# `-rtol` times the largest pivot magnitude, so the test is independent of the matrix's scale. `rtol` is 1e-6 for a
# Float64 factorization and its single-precision counterpart for Float32 (`indefinite_rtol`, precision.jl).

# Eigenvalues of the symmetric 2x2 block [a b; b c], smallest first
@inline function eig2x2(a, b, c)
    m = 0.5 * (a + c)
    r = hypot(0.5 * (a - c), b)
    return m - r, m + r
end

# Indefiniteness of the block-diagonal factor of a (non-rook) Bunch-Kaufman factorization, read
# straight from the packed factor `LD` and pivots `ipiv` as LAPACK's `sytrf` leaves them: a
# negative `ipiv[k]` starts a 2x2 block at (k, k+1), whose off-diagonal entry is stored in the
# triangle `uplo`. Reading the packed factor avoids materialising `bk.D`.
function is_indefinite_packed(LD::AbstractMatrix, ipiv::AbstractVector, uplo::Char, rtol::Float64=indefinite_rtol(eltype(LD)))
    n = length(ipiv)
    # The largest pivot magnitude, and the smallest pivot (eigenvalue, for 2x2 blocks)
    maxabs = 0.0
    minpivot = Inf
    k = 1
    @inbounds while k <= n
        if ipiv[k] < 0 && k < n
            off = uplo == 'U' ? LD[k, k+1] : LD[k+1, k]
            lo, hi = eig2x2(LD[k, k], off, LD[k+1, k+1])
            maxabs = max(maxabs, abs(lo), abs(hi))
            minpivot = min(minpivot, lo)
            k += 2
        else
            d = LD[k, k]
            maxabs = max(maxabs, abs(d))
            minpivot = min(minpivot, d)
            k += 1
        end
    end
    return minpivot < -rtol * maxabs
end

function is_indefinite(bk::BunchKaufman, rtol::Float64=indefinite_rtol(eltype(bk)))
    bk.rook || return is_indefinite_packed(bk.LD, bk.ipiv, bk.uplo, rtol)
    # Rook pivoting stores its pivots differently, so go through `bk.D`, materialised once
    # (it rebuilds the block-diagonal matrix on every access)
    D = bk.D
    n = length(bk.ipiv)
    maxabs = 0.0
    minpivot = Inf
    k = 1
    @inbounds while k <= n
        if bk.ipiv[k] < 0
            lo, hi = eig2x2(D[k, k], D[k, k+1], D[k+1, k+1])
            maxabs = max(maxabs, abs(lo), abs(hi))
            minpivot = min(minpivot, lo)
            k += 2
        else
            d = D[k, k]
            maxabs = max(maxabs, abs(d))
            minpivot = min(minpivot, d)
            k += 1
        end
    end
    return minpivot < -rtol * maxabs
end

function is_indefinite(F::LDLFactorizations.LDLFactorization, rtol::Float64=indefinite_rtol(eltype(F.d)))
    maxabs = 0.0
    minpivot = Inf
    @inbounds for d in F.d
        maxabs = max(maxabs, abs(d))
        minpivot = min(minpivot, d)
    end
    return minpivot < -rtol * maxabs
end

# `getfield`, not `C.factors`: where the factorization's type is not fully inferred (StaticArrays' on Julia 1.10),
# `getproperty(::Cholesky, ::Symbol)` is compiled with all its branches, including `UpperTriangular(::Any)`, which is
# invalidated whenever a package (ChainRulesCore) adds a method to `UpperTriangular`
@inline function has_positive_pivots(C::Cholesky)
    F = getfield(C, :factors)
    @inbounds for i in 1:size(F, 1)
        if !(F[i, i] > 0)
            return false
        end
    end
    return true
end

function try_cholesky!(x::StaticVector, A::StaticMatrix, b::StaticVector)
    A_ = SMatrix(A)
    b_ = SVector(b)
    cholfac = cholesky(Symmetric(A_); check=false)
    if issuccess(cholfac) && has_positive_pivots(cholfac)
        x .= cholfac \ b_
        return Success
    end
    return NotPositiveDefinite
end

function try_cholesky!(x, A, b)
    cholfac = cholesky(Symmetric(A); check=false)
    if issuccess(cholfac)
        ldiv!(x, cholfac, b)
        return Success
    end
    return NotPositiveDefinite
end

# Linear solve dispatching on solver symbol: :auto, :cholesky, :ldl, :qr
# The static system's solve, a function of values: `staticsolve(A, b, λ, scaling, linsolver) -> (status, x)`, `A` the
# static matrix, `b` the right-hand side, `scaling` the Marquardt scaling or `nothing`. `x` is in Float64, and is
# meaningful only when the status is not NotPositiveDefinite. The system's `solve!!` calls it, and returns the `x` it was
# given when it fails. A_ is the damped matrix in
# `T`; the damping is formed in Float64 and narrowed once.
@inline function damped_static(A::StaticMatrix{N, N, T}, lambda, scaling) where {N, T}
    A_ = SMatrix{N, N, T}(A)
    if lambda > 0
        if isnothing(scaling)
            A_ = A_ + convert(T, lambda) * I
        else
            A_ = A_ + Diagonal(SVector{N, T}(lambda .* scaling))
        end
    end
    return A_
end

@inline function staticsolve(A::StaticMatrix{N, N, T}, b, lambda, scaling, ::Union{StaticSymbol{:auto}, StaticSymbol{:cholesky}}) where {N, T}
    A_ = damped_static(A, lambda, scaling)
    cholfac = cholesky(Symmetric(A_); check=false)
    if issuccess(cholfac) && has_positive_pivots(cholfac)
        return Success, SVector{N, Float64}(@inline(cholfac \ SVector{N, T}(b)))
    end
    return NotPositiveDefinite, zero(SVector{N, Float64})
end

# Static `:ldl`: Cholesky when positive definite, otherwise LU (StaticArrays has no
# Bunch-Kaufman, and its `eigen` allocates above 3x3). Once Cholesky has failed, a nonsingular
# symmetric matrix has a negative eigenvalue, so the solve is reported as `Indefinite`, as the
# dense and sparse `:ldl` do.
@inline function staticsolve(A::StaticMatrix{N, N, T}, b, lambda, scaling, ::StaticSymbol{:ldl}) where {N, T}
    A_ = damped_static(A, lambda, scaling)
    z = zero(SVector{N, Float64})
    cholfac = cholesky(Symmetric(A_); check=false)
    if issuccess(cholfac) && has_positive_pivots(cholfac)
        return Success, SVector{N, Float64}(@inline(cholfac \ SVector{N, T}(b)))
    end
    all(isfinite, A_) || return NotPositiveDefinite, z
    lufac = lu(A_; check=false)
    issuccess(lufac) || return NotPositiveDefinite, z
    x_ = lufac \ SVector{N, T}(b)
    all(isfinite, x_) || return NotPositiveDefinite, z
    return Indefinite, SVector{N, Float64}(x_)
end

# Static `:qr` uses LU: StaticArrays has no pivoted QR. A singular or non-finite matrix is a failed
# solve, not an exception.
@inline function staticsolve(A::StaticMatrix{N, N, T}, b, lambda, scaling, ::StaticSymbol{:qr}) where {N, T}
    A_ = damped_static(A, lambda, scaling)
    z = zero(SVector{N, Float64})
    lufac = lu(A_; check=false)
    issuccess(lufac) || return NotPositiveDefinite, z
    x_ = lufac \ SVector{N, T}(b)
    all(isfinite, x_) || return NotPositiveDefinite, z
    return Success, SVector{N, Float64}(x_)
end

const StaticSolver = Union{StaticSymbol{:auto}, StaticSymbol{:cholesky}, StaticSymbol{:ldl}, StaticSymbol{:qr}}
@inline function solve!!(x, ls::StaticLinearSystem, b, s::StaticSolver, lambda::Float64, scaling)
    status, y = keptsolve(ls.factor, ls.A, b, lambda, scaling, s)
    return status == NotPositiveDefinite ? x : y, status
end
@inline keptsolve(factor, A, b, lambda, scaling, s) = staticsolve(A, b, lambda, scaling, s)
# A system that holds its factor: an undamped solve uses it. Everything else is solved as without one: a damped solve,
# `:qr` (an LU, which is not kept), and an undamped matrix that is not positive definite, whose failure (or, for `:ldl`,
# whose LU) is found again at each solve.
@inline function keptsolve(kept::KeptFactor, A, b, lambda, scaling, s::KeptSolver)
    !(lambda > 0) && isset(kept.valid) && return Success, factorsolve(Cholesky(kept.factors, 'U', 0), b)
    return staticsolve(A, b, lambda, scaling, s)
end
@inline factorsolve(cholfac::Cholesky{T}, b::StaticVector{N}) where {N, T} = SVector{N, Float64}(@inline(cholfac \ SVector{N, T}(b)))
# The factor, by the same operations as `staticsolve`. A solve with it can still differ in the last bits: StaticArrays'
# Cholesky uses `muladd`, which the compiler fuses or not depending on the code it is inlined into
@inline function factorize!!(ls::StaticLinearSystem{N, T, L}, ::KeptSolver) where {N, T, L}
    cholfac = cholesky(Symmetric(SMatrix{N, N, T}(ls.A)); check=false)
    kept = KeptFactor{N, T, N * N}(getfield(cholfac, :factors), issuccess(cholfac) && has_positive_pivots(cholfac))
    return StaticLinearSystem{N, T, L, typeof(kept)}(ls.A, kept)
end

# DenseLinearSystem. `prepare_dense!` writes the conditioned, damped matrix S(A + λD)S into `A_scratch` and the
# right-hand side S b into `rhs` (narrowed to `T`); the factorization solves `rhs` in place, and `finish_dense!` widens
# x = S y into `x`. Unconditioned, S = I. Conditioned, each entry s_i·A_ij·s_j, and on the diagonal s_j²·(A_jj + λ·D_jj),
# is formed in Float64 and narrowed once. The scale is computed at the first solve after a fill, and recomputed when the
# damping has moved far from the one it was computed at (conditioning.jl).
function prepare_dense!(ls::DenseLinearSystem{T}, b, lambda, scaling) where T
    A, M, n = ls.A, ls.A_scratch, length(b)
    if ls.condition
        s = ls.cs
        refreshscale!(ls, lambda, scaling)
        conditioned_dense!(ls, lambda, scaling)
        @inbounds for i in 1:n
            ls.rhs[i] = s[i] * b[i]
        end
    else
        copyto!(M, A)
        if lambda > 0
            if isnothing(scaling)
                uniformscaling!(M, lambda)
            else
                damp_marquardt!(M, scaling, lambda)
            end
        end
        copyto!(ls.rhs, b)
    end
    return ls
end
# Makes `cs` the scale to solve with at the current damping: the stored one, unless there is none or it has drifted
function refreshscale!(ls::DenseLinearSystem{T}, lambda, scaling) where T
    A = ls.A
    if ls.scalevalid && scale_drifted(j -> Float64(A[j, j]), ls.cs, lambda, scaling, T)
        Threads.atomic_add!(RESCALES, 1)
        ls.scalevalid = false
    end
    ls.scalevalid || dense_scale!(ls, max(lambda, 0.0), scaling)
    return ls
end
# The scale of the fill at the current damping (decision 13)
function dense_scale!(ls::DenseLinearSystem{T}, lambda, scaling) where T
    @inbounds for j in eachindex(ls.cs)
        ls.cs[j] = conditioning_scale(Float64(ls.A[j, j]) + damping_entry(lambda, scaling, j), T)
    end
    ls.scalevalid = true
    return ls
end
# S(A + λD)S into `A_scratch`
function conditioned_dense!(ls::DenseLinearSystem{T}, lambda, scaling) where T
    A, M, s, n = ls.A, ls.A_scratch, ls.cs, length(ls.cs)
    @inbounds for j in 1:n
        sj = s[j]
        for i in 1:n
            v = (Float64(A[i, j]) * s[i]) * sj
            if i == j && lambda > 0
                v += damping_entry(lambda, scaling, j) * (sj * sj)
            end
            M[i, j] = v
        end
    end
    return ls
end
# The kept factor (`KeptFactorization`): an undamped solve uses it, `rhs` being formed with the scale it was computed
# with, or computes and keeps it, by the operations of a solve without one, so with the same bits. A damped solve neither
# uses nor touches it, and an undamped factorization that fails is not kept, so it fails again at each solve.
@inline usesfactor(::Nothing, lambda) = false
@inline usesfactor(k::KeptFactorization, lambda) = k.valid && !(lambda > 0)
@inline keepsfactor(::Nothing, lambda) = false
@inline keepsfactor(::KeptFactorization, lambda) = !(lambda > 0)
function setfactor!(k::KeptFactorization, ls, status::SolveStatus)
    ls.condition && copyto!(k.cs, ls.cs)
    k.status = status
    k.valid = true
    return nothing
end
# The system's own scale is kept up as a solve without the factor would, so that later damped solves are the same too
function keptrhs!(ls, k::KeptFactorization, b, lambda, scaling)
    if ls.condition
        refreshscale!(ls, lambda, scaling)
        @inbounds for i in eachindex(ls.rhs)
            ls.rhs[i] = k.cs[i] * b[i]
        end
    else
        copyto!(ls.rhs, b)
    end
    return ls.rhs
end
# x from the solved `rhs`; a non-finite solution is a failed solve (whether a NaN fails a factorization
# depends on the LAPACK)
function finish_dense!(x, ls, s = ls.cs)
    if ls.condition
        @inbounds for i in eachindex(ls.rhs)
            x[i] = s[i] * ls.rhs[i]
        end
    else
        copyto!(x, ls.rhs)
    end
    return all(isfinite, x)
end

function solve!(x, ls::DenseLinearSystem, b, ::Union{StaticSymbol{:auto}, StaticSymbol{:cholesky}}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    k = ls.factor
    if usesfactor(k, lambda)
        ldiv!(Cholesky(k.ws.factors, 'U', 0), keptrhs!(ls, k, b, lambda, scaling))
        return finish_dense!(x, ls, k.cs) ? Success : NotPositiveDefinite
    end
    prepare_dense!(ls, b, lambda, scaling)
    cholfac = cholesky!(Symmetric(ls.A_scratch); check=false)
    if issuccess(cholfac)
        if keepsfactor(k, lambda)
            copyto!(k.ws.factors, ls.A_scratch)
            setfactor!(k, ls, Success)
        end
        ldiv!(cholfac, ls.rhs)
        return finish_dense!(x, ls) ? Success : NotPositiveDefinite
    end
    return NotPositiveDefinite
end

const BlasInt = LinearAlgebra.BlasInt

# Preallocated pivots and LAPACK work array for dense Bunch-Kaufman (`dsytrf`, `ssytrf`), so the
# factorization doesn't allocate in the loop
struct DenseLDLWorkspace{T}
    ipiv::Vector{BlasInt}
    work::Vector{T}
end
DenseLDLWorkspace(n::Integer) = DenseLDLWorkspace{Float64}(n)

for (T, sytrf) in ((Float64, :dsytrf_), (Float32, :ssytrf_))
    @eval begin
        function DenseLDLWorkspace{$T}(n::Integer)
            ipiv = Vector{BlasInt}(undef, n)
            work = Vector{$T}(undef, 1)
            if n > 0
                # Workspace size query (lwork = -1): only the dimensions are read
                A = Matrix{$T}(undef, n, n)
                info = Ref{BlasInt}()
                ccall((LinearAlgebra.BLAS.@blasfunc($sytrf), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
                      (Ref{UInt8}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt},
                       Ptr{BlasInt}, Ptr{$T}, Ref{BlasInt}, Ref{BlasInt}, Clong),
                      'U', n, A, max(1, n), ipiv, work, BlasInt(-1), info, 1)
                resize!(work, max(1, Int(work[1])))
            end
            return DenseLDLWorkspace{$T}(ipiv, work)
        end

        # Bunch-Kaufman factorization of the upper triangle of `A` in place; returns LAPACK's `info`
        # (positive when the block-diagonal factor is exactly singular)
        function sytrf_ws!(A::Matrix{$T}, ws::DenseLDLWorkspace{$T})
            n = LinearAlgebra.checksquare(A)
            length(ws.ipiv) == n || throw(DimensionMismatch("DenseLDLWorkspace is for size $(length(ws.ipiv)), got $n"))
            n == 0 && return BlasInt(0)
            info = Ref{BlasInt}()
            ccall((LinearAlgebra.BLAS.@blasfunc($sytrf), LinearAlgebra.BLAS.libblastrampoline), Cvoid,
                  (Ref{UInt8}, Ref{BlasInt}, Ptr{$T}, Ref{BlasInt},
                   Ptr{BlasInt}, Ptr{$T}, Ref{BlasInt}, Ref{BlasInt}, Clong),
                  'U', n, A, max(1, stride(A, 2)), ws.ipiv, ws.work, BlasInt(length(ws.work)), info, 1)
            LinearAlgebra.LAPACK.chkargsok(info[])
            return info[]
        end
    end
end

function solve!(x, ls::DenseLinearSystem{T, DenseLDLWorkspace{T}}, b, ::StaticSymbol{:ldl}, lambda::Float64, scaling) where T
    checkvectors(x, ls, b, scaling)
    k = ls.factor
    if usesfactor(k, lambda)
        LinearAlgebra.LAPACK.sytrs!('U', k.ws.factors, k.ws.ipiv, keptrhs!(ls, k, b, lambda, scaling))
        return finish_dense!(x, ls, k.cs) ? k.status : NotPositiveDefinite
    end
    prepare_dense!(ls, b, lambda, scaling)
    sytrf_ws!(ls.A_scratch, ls.solver_ws) == 0 || return NotPositiveDefinite
    LinearAlgebra.LAPACK.sytrs!('U', ls.A_scratch, ls.solver_ws.ipiv, ls.rhs)
    finish_dense!(x, ls) || return NotPositiveDefinite
    status = is_indefinite_packed(ls.A_scratch, ls.solver_ws.ipiv, 'U') ? Indefinite : Success
    if keepsfactor(k, lambda)
        copyto!(k.ws.factors, ls.A_scratch)
        copyto!(k.ws.ipiv, ls.solver_ws.ipiv)
        setfactor!(k, ls, status)
    end
    return status
end

# Without a preallocated workspace (a system not built by `makehessiansystem`)
function solve!(x, ls::DenseLinearSystem, b, ::StaticSymbol{:ldl}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    prepare_dense!(ls, b, lambda, scaling)
    bk = bunchkaufman!(Symmetric(ls.A_scratch); check=false)
    if issuccess(bk)
        ldiv!(bk, ls.rhs)
        finish_dense!(x, ls) || return NotPositiveDefinite
        if is_indefinite(bk)
            return Indefinite
        end
        return Success
    end
    return NotPositiveDefinite
end

function solve!(x, ls::DenseLinearSystem, b, ::StaticSymbol{:qr}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    prepare_dense!(ls, b, lambda, scaling)
    qrfac = qr!(ls.A_scratch, ColumnNorm())
    ldiv!(qrfac, ls.rhs)
    return finish_dense!(x, ls) ? Success : NotPositiveDefinite
end

# SparseLinearSystem. `prepare_sparse!` writes the conditioned, damped matrix S(A + λD)S into `Aw` (A's pattern, its
# own values) and S b into `rhs`, as `prepare_dense!` does for the dense system; `finish_sparse!` widens x = S y from
# the solution `y`. A is never written.
function prepare_sparse!(ls::SparseLinearSystem{T}, b, lambda, scaling) where T
    A, w, n = ls.A, nonzeros(ls.Aw), length(b)
    nzv = nonzeros(A)
    if ls.condition
        s = ls.cs
        refreshscale!(ls, lambda, scaling)
        conditioned_sparse!(ls, lambda, scaling)
        @inbounds for i in 1:n
            ls.rhs[i] = s[i] * b[i]
        end
    else
        copyto!(w, nzv)
        if lambda > 0
            @inbounds for (j, idx) in enumerate(ls.diag_inds)
                w[idx] += isnothing(scaling) ? lambda : lambda * scaling[j]
            end
        end
        copyto!(ls.rhs, b)
    end
    return ls
end
function refreshscale!(ls::SparseLinearSystem{T}, lambda, scaling) where T
    nzv = nonzeros(ls.A)
    if ls.scalevalid && scale_drifted(j -> Float64(nzv[ls.diag_inds[j]]), ls.cs, lambda, scaling, T)
        Threads.atomic_add!(RESCALES, 1)
        ls.scalevalid = false
    end
    ls.scalevalid || sparse_scale!(ls, max(lambda, 0.0), scaling)
    return ls
end
function sparse_scale!(ls::SparseLinearSystem{T}, lambda, scaling) where T
    nzv = nonzeros(ls.A)
    @inbounds for (j, idx) in enumerate(ls.diag_inds)
        ls.cs[j] = conditioning_scale(Float64(nzv[idx]) + damping_entry(lambda, scaling, j), T)
    end
    ls.scalevalid = true
    return ls
end
function conditioned_sparse!(ls::SparseLinearSystem{T}, lambda, scaling) where T
    A, w, s, n = ls.A, nonzeros(ls.Aw), ls.cs, length(ls.cs)
    nzv, rv = nonzeros(A), rowvals(A)
    @inbounds for j in 1:n
        sj = s[j]
        dj = ls.diag_inds[j]
        for k in nzrange(A, j)
            v = (Float64(nzv[k]) * s[rv[k]]) * sj
            if k == dj && lambda > 0
                v += damping_entry(lambda, scaling, j) * (sj * sj)
            end
            w[k] = v
        end
    end
    return ls
end
function finish_sparse!(x, ls::SparseLinearSystem, y::AbstractVector, s = ls.cs)
    if ls.condition
        @inbounds for i in eachindex(ls.rhs)
            x[i] = s[i] * y[i]
        end
    else
        copyto!(x, y)
    end
    return all(isfinite, x)
end

# `:auto` solves by the factorization its workspace was built for (`makesparsews`)
solve!(x, ls::SparseLinearSystem, b, ::StaticSymbol{:auto}, lambda::Float64, scaling) = solve!(x, ls, b, autosolver(ls.solver_ws), lambda, scaling)
autosolver(::LDLFactorizations.LDLFactorization) = static(:ldl)
autosolver(::SparseArrays.CHOLMOD.Factor) = static(:cholesky)

# A system that keeps its factor factorizes its undamped `A` in the kept factor's own workspace
@inline undampedws(::Nothing, ls, lambda) = ls.solver_ws
@inline undampedws(k::KeptFactorization, ls, lambda) = lambda > 0 ? ls.solver_ws : k.ws

function solve!(x, ls::SparseLinearSystem, b, ::StaticSymbol{:ldl}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    k = ls.factor
    if usesfactor(k, lambda)
        ldiv!(k.ws, keptrhs!(ls, k, b, lambda, scaling))
        return finish_sparse!(x, ls, ls.rhs, k.cs) ? k.status : NotPositiveDefinite
    end
    prepare_sparse!(ls, b, lambda, scaling)
    F = ldl_factorize!(ls.Aw, undampedws(k, ls, lambda))
    if LDLFactorizations.factorized(F)
        ldiv!(F, ls.rhs)
        finish_sparse!(x, ls, ls.rhs) || return NotPositiveDefinite
        status = is_indefinite(F) ? Indefinite : Success
        keepsfactor(k, lambda) && setfactor!(k, ls, status)
        return status
    end
    return NotPositiveDefinite
end

# The damping is on the diagonal of `Aw`, for uniform damping too: λS² is not uniform, so CHOLMOD's `shift` does not
# apply to a conditioned system, and one route serves both
function solve!(x, ls::SparseLinearSystem, b, ::StaticSymbol{:cholesky}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    k = ls.factor
    if usesfactor(k, lambda)
        keptrhs!(ls, k, b, lambda, scaling)
        return finish_sparse!(x, ls, cholmodsolve!(ls, k.ws), k.cs) ? Success : NotPositiveDefinite
    end
    prepare_sparse!(ls, b, lambda, scaling)
    cholfac = cholesky!(undampedws(k, ls, lambda), Symmetric(ls.Aw, :U); check=false)
    if issuccess(cholfac)
        keepsfactor(k, lambda) && setfactor!(k, ls, Success)
        return finish_sparse!(x, ls, cholmodsolve!(ls, cholfac)) ? Success : NotPositiveDefinite
    end
    return NotPositiveDefinite
end
function cholmodsolve!(ls::SparseLinearSystem, cholfac)
    @static if VERSION >= v"1.12.0-"   # COV_EXCL_LINE: Julia 1.10 counts this line, but it runs at macro expansion
        ldiv!(ls.sol, cholfac, ls.rhs)   # in place; this method first appears in Julia 1.12
    else
        ls.sol .= cholfac \ ls.rhs
    end
    return ls.sol
end

function solve!(x, ls::SparseLinearSystem, b, ::StaticSymbol{:qr}, lambda::Float64, scaling)
    checkvectors(x, ls, b, scaling)
    prepare_sparse!(ls, b, lambda, scaling)
    ls.sol .= qr(ls.Aw) \ ls.rhs
    return finish_sparse!(x, ls, ls.sol) ? Success : NotPositiveDefinite
end

# Symmetric matrix inversion
invsym(A::AbstractMatrix) = inv(bunchkaufman(A))
invsym(A::StaticMatrix) = Size(A)[1] <= 14 ? inv(A) : inv(bunchkaufman(A))
