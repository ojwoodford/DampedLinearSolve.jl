using DampedLinearSolve, StaticArrays, SparseArrays, LinearAlgebra, Static, Test
using DampedLinearSolve: AbstractLinearSystem, check_linear_system
const DLS = DampedLinearSolve

# A3: the linear-system interface, checked on every core system, and the checker itself checked
# on deliberately broken systems

# A system that forwards to another (a DenseLinearSystem, unless built from one), with one behaviour broken on request
mutable struct BrokenSystem{S} <: AbstractLinearSystem
    inner::S
    broken::Symbol
    calls::Dict{Symbol, Int}            # solves with each kind of damping, for the :drift_* faults
    seen::Set{Any}                      # the dampings solved with, and
    cache::Dict{Any, Any}               # their last solutions, for :copy_shares_cache
    scaling::Any                        # the last scaling, for :scaling_persists
    skip::Bool                          # the next solve! does nothing, for :zero_skips_solve
end
BrokenSystem(inner, broken, cache=Dict{Any, Any}()) = BrokenSystem(inner, broken, Dict{Symbol, Int}(), Set{Any}(), cache, nothing, false)
BrokenSystem(n::Integer, broken) = BrokenSystem(DLS.DenseLinearSystem{Float64}(zeros(n, n)), broken)
DLS.getA(w::BrokenSystem) = DLS.getA(w.inner)
DLS.zerovector(w::BrokenSystem) = w.broken === :zerovector_not_zero ? ones(size(DLS.getA(w.inner), 1)) : DLS.zerovector(w.inner)
DLS.systemeltype(w::BrokenSystem) = DLS.systemeltype(w.inner)
DLS.conformance_fillb!(w::BrokenSystem, b::AbstractVector) = (DLS.conformance_fillb!(w.inner, b); w)
# :drift_<kind>: from the second solve with that kind of damping on, the damping is slightly off
function drift(w::BrokenSystem, kind::Symbol, λ)
    w.calls[kind] = get(w.calls, kind, 0) + 1
    return w.broken === Symbol(:drift_, kind) && w.calls[kind] > 1 ? λ + 1e-8 : λ
end
function DLS.solve!(x, w::BrokenSystem, b, s::StaticSymbol, λ::Float64, scaling)
    w.skip && (w.skip = false; fill!(x, 0.0); return Success)   # as if a factorization from before zero! were reused
    damping = (λ, scaling)
    w.broken === :copy_shares_cache && damping in w.seen && (x .= w.cache[damping]; return Success)
    λ = drift(w, isnothing(scaling) ? (iszero(λ) ? :undamped : :uniform) : :scaled, λ)
    w.broken === :scaling_ignored && (scaling = nothing)
    w.broken === :scaling_persists && (scaling = w.scaling = something(scaling, w.scaling, Some(nothing)))
    status = DLS.solve!(x, w.inner, b, s, λ, scaling)
    w.broken === :solve_mutates_A && (w.inner.A[1, 1] += λ)   # leaves damping behind
    w.broken === :solve_mutates_b && (b[1] += λ)
    w.broken === :copy_shares_cache && (push!(w.seen, damping); w.cache[damping] = copy(x))
    w.broken === :singular_success && return Success
    return status
end
function DLS.factorize!!(w::BrokenSystem, s::StaticSymbol)
    w.broken === :factorize_changes_A && (w.inner.A[1, 1] += 1e-3)
    return w
end
function DLS.copy_structure(w::BrokenSystem)
    inner = w.broken === :copy_aliases_A ? DLS.DenseLinearSystem{Float64}(w.inner.A) : DLS.copy_structure(w.inner)
    return BrokenSystem(inner, w.broken, w.broken === :copy_shares_cache ? w.cache : Dict{Any, Any}())
end
function DLS.zero!(w::BrokenSystem)
    w.broken === :zero_keeps_A || DLS.zero!(w.inner)
    w.broken === :zero_skips_solve && (w.skip = true)
    return w
end
DLS.dampingfloor(w::BrokenSystem) = w.broken === :floor_zero ? 0.0 : DLS.dampingfloor(w.inner)
DLS.max_diag(w::BrokenSystem) = w.broken === :max_diag_skips_nan ? maximum(x -> isnan(x) ? 0.0 : abs(x), diag(w.inner.A)) :
                                w.broken === :max_diag_is_min ? minimum(abs, diag(w.inner.A)) : DLS.max_diag(w.inner)
DLS.quadratic_model_change(w::BrokenSystem, b, dx) = DLS.quadratic_model_change(w.inner, b, dx) + (w.broken === :model_change_offset)

# A system that forwards to another and reports its element type as Float64
struct ClaimsFloat64{S} <: DLS.AbstractLinearSystem
    inner::S
end
for f in (:getA, :zerovector, :max_diag, :dampingfloor, :isfinitesystem)
    @eval DLS.$f(w::ClaimsFloat64) = DLS.$f(w.inner)
end
DLS.solve!(x, w::ClaimsFloat64, b, s::StaticSymbol, λ::Float64, scaling) = DLS.solve!(x, w.inner, b, s, λ, scaling)
DLS.zero!(w::ClaimsFloat64) = (DLS.zero!(w.inner); w)
DLS.copy_structure(w::ClaimsFloat64) = ClaimsFloat64(DLS.copy_structure(w.inner))
DLS.systemeltype(::ClaimsFloat64) = Float64

checker_message(make_ls; kwargs...) = try check_linear_system(make_ls; kwargs...); nothing catch e; e end

@testset "conformance.jl" begin
    solvers = (:auto, :cholesky, :ldl, :qr)

    @testset "StaticLinearSystem" begin
        for n in (1, 2, 5)
            @test check_linear_system(s -> DLS.makehessiansystem(static(n), s); n, linsolvers=solvers) === nothing
            @test check_linear_system(s -> DLS.makehessiansystem(zeros(MMatrix{n, n}), s); n, linsolvers=solvers) === nothing
            @test DLS.makehessiansystem(static(n), :auto) isa DLS.StaticLinearSystem
            @test check_linear_system(s -> DLS.makehessiansystem(static(n), s; keepfactor=static(true)); n, linsolvers=solvers) === nothing
        end
    end

    @testset "DenseLinearSystem" begin
        for n in (1, 6)
            @test check_linear_system(s -> DLS.makehessiansystem(zeros(n, n), s); n, linsolvers=solvers) === nothing
            # also without the preallocated :ldl workspace
            @test check_linear_system(() -> DLS.DenseLinearSystem{Float64}(zeros(n, n)); n, linsolvers=solvers) === nothing
            @test DLS.makehessiansystem(zeros(n, n), :auto) isa DLS.DenseLinearSystem
            @test check_linear_system(s -> DLS.makehessiansystem(zeros(n, n), s; keepfactor=static(true)); n, linsolvers=solvers) === nothing
        end
    end

    @testset "SparseLinearSystem" begin
        n = 8
        pattern = spdiagm(-2 => ones(n - 2), -1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1), 2 => ones(n - 2))
        pattern[1, n] = pattern[n, 1] = 1.0
        @test check_linear_system(s -> DLS.makehessiansystem(copy(pattern), s); n, linsolvers=solvers) === nothing
        # a prototype missing diagonal entries (they are inserted) and an Int32 index type
        missing_diag = sparse([1, 2, 3, 1, 4, 5, 6, 7, 8, 8, 7], [2, 1, 1, 3, 4, 5, 6, 7, 8, 7, 8], ones(11), n, n)
        @test check_linear_system(s -> DLS.makehessiansystem(copy(missing_diag), s); n, linsolvers=solvers) === nothing
        @test check_linear_system(s -> DLS.makehessiansystem(SparseMatrixCSC{Float64, Int32}(pattern), s); n, linsolvers=solvers) === nothing
        @test DLS.makehessiansystem(copy(pattern), :auto) isa DLS.SparseLinearSystem
        @test check_linear_system(s -> DLS.makehessiansystem(copy(pattern), s; keepfactor=static(true)); n, linsolvers=solvers) === nothing
    end

    @testset "Krylov solvers" begin
        using Krylov
        n = 8
        pattern = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
        @test check_linear_system(s -> DLS.makehessiansystem(copy(pattern), s); n, linsolvers=(:cg, :minres), rtol=1e-6) === nothing
        @test check_linear_system(s -> DLS.makehessiansystem(zeros(n, n), s); n, linsolvers=(:cg, :minres), rtol=1e-6) === nothing
    end

    @testset "Pardiso" begin
        using Pardiso
        if Pardiso.mkl_is_available() || Pardiso.panua_is_available()
            n = 8
            pattern = spdiagm(-1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1))
            @test check_linear_system(s -> DLS.makehessiansystem(copy(pattern), s); n, linsolvers=(:pardiso,)) === nothing
            @test check_linear_system(s -> DLS.makehessiansystem(zeros(n, n), s); n, linsolvers=(:pardiso,)) === nothing
        else
            @test_skip "Pardiso library not available"
        end
    end

    # A Float32 system, held to the tolerances in proportion to eps(Float32) (single-precision.md, SP-D6)
    @testset "Float32 systems" begin
        n = 6
        pattern = spdiagm(-2 => ones(n - 2), -1 => ones(n - 1), 0 => ones(n), 1 => ones(n - 1), 2 => ones(n - 2))
        sparse32 = Float32 <: SparseArrays.CHOLMOD.VTypes ? (:auto, :cholesky, :ldl) : (:auto, :ldl)
        @test check_linear_system(s -> DLS.makehessiansystem(zeros(MMatrix{n, n, Float32}), s); n, linsolvers=solvers) === nothing
        @test check_linear_system(s -> DLS.makehessiansystem(zeros(Float32, n, n), s); n, linsolvers=solvers) === nothing
        @test check_linear_system(() -> DLS.DenseLinearSystem{Float32}(zeros(Float32, n, n)); n, linsolvers=solvers) === nothing
        @test check_linear_system(s -> DLS.makehessiansystem(SparseMatrixCSC{Float32, Int}(pattern), s); n, linsolvers=sparse32) === nothing
        for m in (9, 4)
            @test check_linear_system(s -> DLS.makejacobiansystem(zeros(Float32, m, n), n, s); n, linsolvers=(:auto, :qr, :cholesky, :ldl)) === nothing
        end
        @test check_linear_system(s -> DLS.makejacobiansystem(zeros(Float32, 6, 3), static(3), s); n=3, linsolvers=(:auto, :qr)) === nothing
        # The check is not weakened for Float64: a Float32 system that says it is Float64 fails it
        err = checker_message(() -> ClaimsFloat64(DLS.DenseLinearSystem{Float32}(zeros(Float32, n, n))); n, linsolvers=(:cholesky,))
        @test err isa ErrorException && occursin("round-trip", err.msg)
    end

    @testset "The checker catches broken systems" begin
        n = 4
        @test checker_message(() -> BrokenSystem(n, :none); n, linsolvers=solvers) === nothing
        for (broken, rule, detail) in ((:zerovector_not_zero, "zerovector is a zero Float64 vector of length n", ""),
                                       (:copy_aliases_A, "copy_structure gives its own A", ""),
                                       (:solve_mutates_A, "solve! leaves A as it was written", ""),
                                       (:solve_mutates_b, "solve! leaves b as it was written", ""),
                                       (:scaling_persists, "a solve damped by λ solves (A + λI) x = b", ""),
                                       (:scaling_ignored, "a solve damped by λ, s solves (A + λ Diagonal(s)) x = b", ""),
                                       (:drift_scaled, "no damping stays for the next solve (no drift)", "returning to the damping λ, s"),
                                       (:drift_uniform, "no damping stays for the next solve (no drift)", "returning to the damping λ gave"),
                                       (:drift_undamped, "no damping stays for the next solve (no drift)", "returning to no damping"),
                                       (:factorize_changes_A, "", ""),
                                       (:copy_shares_cache, "copy_structure shares nothing a solve corrupts", ""),
                                       (:model_change_offset, "quadratic_model_change(ls, b, dx) == dx' A dx / 2 + b' dx", ""),
                                       (:zero_keeps_A, "zero! zeroes A", ""),
                                       (:zero_skips_solve, "solve! solves A * x = b", "after zero! and refilling"),
                                       (:max_diag_is_min, "max_diag is the largest absolute diagonal entry", ""),
                                       (:max_diag_skips_nan, "max_diag is NaN if a diagonal entry is NaN", ""),
                                       (:floor_zero, "dampingfloor is a relative damping in (0, 1e-6]", ""))
            err = checker_message(() -> BrokenSystem(n, broken); n, linsolvers=(:cholesky,))
            @test err isa ErrorException
            @test occursin(isempty(rule) ? "" : "rule \"$rule\"", err.msg) && occursin(detail, err.msg)
        end
        # Jacobian storage: not exact, not accumulated into, and of rank min(m, n)
        for m in (2n, n - 1)
            @test checker_message(() -> BrokenSystem(DLS.DenseJacobianLinearSystem(m, n), :none); n, linsolvers=(:qr,)) === nothing
        end
        for (m, broken, rule) in ((n - 1, :singular_success, "an undamped solve of a singular A does not return Success"),
                                  (2n, :zero_skips_solve, "zero! invalidates what was computed from the old A"))
            err = checker_message(() -> BrokenSystem(DLS.DenseJacobianLinearSystem(m, n), broken); n, linsolvers=(:qr,))
            @test err isa ErrorException
            @test occursin("rule \"$rule\"", err.msg)
        end
        # A sparse Jacobian that does not store every entry cannot hold the test matrix
        Jsp = sparse([i >= j ? 1.0 : 0.0 for i in 1:2n, j in 1:n])
        err = checker_message(s -> DLS.makejacobiansystem(copy(Jsp), n, s); n, linsolvers=(:qr,))
        @test err isa ErrorException && occursin("rule \"conformance_fill! and conformance_matrix round-trip\"", err.msg) &&
              occursin("relative", err.msg)
        # the wrong dimension
        err = checker_message(() -> BrokenSystem(n + 1, :none); n, linsolvers=(:auto,))
        @test err isa ErrorException && occursin("zerovector is a zero Float64 vector of length n", err.msg)
    end
end
