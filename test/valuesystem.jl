using DampedLinearSolve, StaticArrays, SparseArrays, LinearAlgebra, Static, Test
using DampedLinearSolve: solve!   # Pardiso, which other test files load, exports a `solve!` too
const DLS = DampedLinearSolve

# A fill and a damped solve of a value system, and their allocation after a warm call
vs_fill_solve(ls0, g, H, λ) = first(solve!!(zero(g), sethessian(ls0, H), g, static(:auto), λ))
vs_fill_solve_allocs(ls0, g, H, λ) = (vs_fill_solve(ls0, g, H, λ); @allocated vs_fill_solve(ls0, g, H, λ))
# A solve of a system that is filled already
vs_solve(ls, g) = first(solve!!(zero(g), ls, g))
vs_solve_allocs(ls, g) = (vs_solve(ls, g); @allocated vs_solve(ls, g))

# The may-mutate forms of the contract and the static system as a value (the contract's "Mutable systems and value
# systems")
@testset "valuesystem.jl" begin
    H = [4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.0]
    g = [1.0, -2.0, 0.5]
    gs = SVector{3}(g)
    sc = [1.5, 2.0, 0.5]

    @testset "the generic !! forms return the mutable system, or the vector, they change" begin
        for ls in (makehessiansystem(copy(H), :auto), makehessiansystem(sparse(H), :auto), makejacobiansystem(4, 3, :qr))
            @test fillsbyvalue(ls) === False()
            @test zero!!(ls) === ls
            @test factorize!!(ls, :qr) === ls
            if !(ls isa DLS.AbstractJacobianLinearSystem)
                getA(ls) isa SparseMatrixCSC ? (nonzeros(getA(ls)) .= nonzeros(sparse(H))) : (getA(ls) .= H)
                x = zeros(3)
                x2, status = solve!!(x, ls, g, :auto, 0.5)
                @test x2 === x && status == Success && x ≈ (H + 0.5I) \ g
                x3, status = solve!!(x, ls, g)
                @test x3 === x && status == Success && x ≈ H \ g
            end
            d = zeros(3)
            @test getdiag!!(d, ls) === d
            @test zerovector(ls) == zeros(3) && zerovector(ls) isa Vector{Float64} && zerovector(ls) !== zerovector(ls)
            @test_throws MethodError sethessian(ls, H)
        end
    end

    @testset "the static system is a value" begin
        for ls0 in (makehessiansystem(static(3), :auto), makehessiansystem(zeros(MMatrix{3, 3}), :ldl), makehessiansystem(zeros(SMatrix{3, 3}), :qr))
            @test fillsbyvalue(ls0) === True()
            @test !ismutable(ls0) && isbits(ls0)
            # the matrix alone: no vector, damping or flag is held with it
            @test sizeof(ls0) == sizeof(getA(ls0)) == 6 * sizeof(Float64)
            @test zerovector(ls0) === zero(SVector{3, Float64})
            ls = sethessian(ls0, H)
            @test ls isa typeof(ls0)
            @test getA(ls) == H && getA(ls) isa SHermitianCompact{3, Float64, 6}
            @test getA(ls0) == zeros(3, 3)     # the value it was made from is unchanged
            # the lower triangle is what is taken, and an SHermitianCompact is taken as it is
            Hu = copy(H); Hu[1, 2] = 99.0
            @test getA(sethessian(ls0, Hu)) == H
            @test getA(sethessian(ls0, getA(ls))) === getA(ls)
            @test getA(sethessian(ls0, SMatrix{3, 3}(H))) == H
            for s in (:auto, :cholesky, :ldl, :qr)
                x1, st1 = solve!!(zero(gs), ls, gs, s, 0.5)
                @test st1 == Success && x1 isa SVector{3, Float64} && x1 ≈ (H + 0.5I) \ g
                x2, st2 = solve!!(zero(gs), ls, gs, static(s), 0.25, sc)
                @test st2 == Success && x2 ≈ (H + 0.25 * Diagonal(sc)) \ g
                # nothing of one solve stays for the next
                @test solve!!(x2, ls, gs, s, 0.5) === (x1, st1)
            end
            # :auto: bitwise the static Cholesky of the damped matrix
            A_ = SMatrix{3, 3}(H) + 0.5 * I
            @test first(solve!!(zero(gs), ls, gs, :auto, 0.5)) === SVector{3, Float64}(cholesky(Symmetric(A_)) \ gs)
            # zero!!, getdiag!! and copy_structure
            @test getA(zero!!(ls)) == zeros(3, 3)
            @test getdiag!!(zeros(SVector{3}), ls) === SVector(4.0, 3.0, 2.0)
            @test getdiag!!(zeros(3), ls) == [4.0, 3.0, 2.0]
            c = copy_structure(ls)
            @test c isa typeof(ls) && getA(c) == zeros(3, 3)
            # the in-place forms are not defined for a value
            @test_throws ErrorException DLS.zero!(ls)          # setindex! on a static vector
            @test_throws MethodError solve!(zeros(3), ls, g, static(:auto))
            # nothing allocates (measured behind a function barrier: Julia 1.10 boxes variables captured at testset scope)
            @test vs_fill_solve_allocs(ls0, gs, SMatrix{3, 3}(H), 0.5) == 0
            @test vs_solve_allocs(ls, gs) == 0
        end
        # A kept factor (`factorize!!`): the same solutions as without one, to rounding (StaticArrays' Cholesky uses
        # `muladd`, which the compiler fuses or not according to the code around it)
        @testset "kept factor, $T, :$s" for T in (Float64, Float32), s in (:auto, :cholesky, :ldl, :qr)
            plain = sethessian(makehessiansystem(zeros(MMatrix{3, 3, T}), s; keepfactor = static(true)), H)
            @test isbits(plain) && plain.factor === nothing    # none until `factorize!!`
            sol(ls, g, damping...) = solve!!(zero(gs), ls, SVector{3}(g), s, damping...)
            same((x, stx), (y, sty)) = stx == sty && isapprox(x, y; rtol = 32 * eps(T))
            kept = factorize!!(plain, s)
            @test getA(kept) === getA(plain) && (s === :qr ? kept === plain : kept.factor isa DLS.KeptFactor) && isbits(kept)
            for b in (g, [0.3, 0.1, -4.0]), damping in ((), (0.0,), (0.5,), (0.25, sc))
                @test same(sol(kept, b, damping...), sol(plain, b, damping...))
            end
            # it is used, undamped only: another factor in its place gives another solution
            if s !== :qr
                other = factorize!!(sethessian(plain, H + I), s)
                fake = typeof(kept)(kept.A, other.factor)
                @test same(sol(fake, g), sol(other, g)) && !same(sol(fake, g), sol(plain, g))
                @test same(sol(fake, g, 0.5), sol(plain, g, 0.5))
            end
            # dropped with the matrix it is of
            H2 = H + Diagonal(sc)
            @test zero!!(kept).factor === copy_structure(kept).factor === nothing
            @test sethessian(kept, H2) === sethessian(plain, H2)
            # a failure is found again at each solve, and the x given is returned
            N = sethessian(plain, [-1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0])
            kn = factorize!!(N, s)
            @test same(sol(kn, g), sol(N, g)) && last(sol(kn, g)) == (s === :ldl ? Indefinite : s === :qr ? Success : NotPositiveDefinite)
            @test vs_solve_allocs(kept, gs) == 0
        end
        # Float32: the matrix rounded once into the system's element type
        H1 = H .+ 1e-9
        l = sethessian(makehessiansystem(zeros(MMatrix{3, 3, Float32}), :auto), H1)
        @test getA(l) isa SHermitianCompact{3, Float32, 6} && getA(l) == Float32.(H1) && zerovector(l) isa SVector{3, Float64}
        @test systemeltype(l) === Float32
        # a failed solve returns the x it was given
        lneg = sethessian(makehessiansystem(static(2), :auto), [-1.0 0.0; 0.0 1.0])
        @test solve!!(SVector(5.0, 6.0), lneg, SVector(1.0, 1.0), :cholesky) === (SVector(5.0, 6.0), NotPositiveDefinite)
        @test isfinitesystem(lneg) && !isfinitesystem(sethessian(lneg, [NaN 0.0; 0.0 1.0]))
        @test max_diag(lneg) == 1.0 && quadform(getA(lneg), SVector(1.0, 2.0)) == 3.0
        @test quadratic_model_change(lneg, SVector(1.0, 1.0), SVector(1.0, 2.0)) == 0.5 * 3.0 + 3.0
    end
end
