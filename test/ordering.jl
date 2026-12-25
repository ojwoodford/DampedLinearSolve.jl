using DampedLinearSolve, SparseArrays, LinearAlgebra, Test, Static
using SparseArrays: CHOLMOD
include("problem.jl")

# The Laplacian of a k×k×k grid plus I: nested dissection leaves fewer operations than AMD on a large one
function gridlaplacian(k, ::Type{Ti}=Int) where Ti
    T = spdiagm(-1 => fill(-1.0, k - 1), 0 => fill(2.0, k), 1 => fill(-1.0, k - 1))
    E = sparse(1.0I, k, k)
    return SparseMatrixCSC{Float64, Ti}(kron(T, E, E) + kron(E, T, E) + kron(E, E, T) + I)
end
cholmodcopy(A) = CHOLMOD.Sparse(Symmetric(A, :U))
# The operations of the factorization with ordering `perm` (AMD's without one), as CHOLMOD predicts them
flops(A, perm...) = (F = isempty(perm) ? CHOLMOD.symbolic(A) : CHOLMOD.symbolic(A; perm = perm[1]); sum(abs2, columncounts(F)))
function columncounts(F)
    s = unsafe_load(pointer(F))
    return copy(unsafe_wrap(Array, Ptr{typeof(F).parameters[2]}(s.ColCount), Int(s.n)))
end
ordering(F) = (s = unsafe_load(pointer(F)); copy(unsafe_wrap(Array, Ptr{typeof(F).parameters[2]}(s.Perm), Int(s.n))) .+ 1)

@testset "ordering.jl" begin
    @testset "analyzecholesky, $Ti indices" for Ti in (Int64, Int32)
        A = cholmodcopy(gridlaplacian(16, Ti))
        F = analyzecholesky(A)
        @test F isa CHOLMOD.Factor{Float64, Ti}
        p = ordering(F)
        @test isperm(p)
        @test sum(abs2, columncounts(F)) < flops(A)                    # METIS's ordering, which beats AMD's here
        @test ordering(analyzecholesky(A)) == p                        # the same each time
        @test typeof(F) === typeof(CHOLMOD.symbolic(A))                # whichever ordering is taken
        small = cholmodcopy(gridlaplacian(4, Ti))                      # too cheap to factorize for METIS to be tried
        @test ordering(analyzecholesky(small)) == ordering(CHOLMOD.symbolic(small))
        perm = DampedLinearSolve.metisordering(small)
        @test perm isa Vector{Ti} && isperm(perm)
    end

    @testset "When METIS is tried" begin
        @test DampedLinearSolve.trymetis(1e9, 1e5, 1e4)
        @test !DampedLinearSolve.trymetis(1e7, 1e5, 1e4)               # a cheap factorization
        n = 5000.0
        @test !DampedLinearSolve.trymetis(n^3 / 3, n * (n + 1) / 2, n) # a full matrix: no ordering helps
    end

    @testset "Solves" begin
        A = gridlaplacian(16)
        n = size(A, 1)
        x = sinpi.((1:n) ./ 7)
        for solver in (:auto, :cholesky)
            ls = makehessiansystem(A, solver)
            y = zeros(n)
            @test solve!(y, ls, A * x, solver) == Success
            @test y ≈ x rtol=1e-10
            @test solve!(y, ls, A * x + 0.5 * x, solver, 0.5, ones(n)) == Success   # a damped retry, on the same analysis
            @test y ≈ x rtol=1e-10
            B = copy(A)
            B[1, 1] = -100.0
            @test solve!(y, makehessiansystem(B, solver), A * x, solver) == NotPositiveDefinite
        end
    end
end
