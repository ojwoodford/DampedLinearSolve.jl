using DampedLinearSolve, StaticArrays, SparseArrays, LinearAlgebra, Static, Test
const DLS = DampedLinearSolve

# A fill, damping and solve of a value system, and its allocation after a warm call
vs_fill_solve(ls0, g, H, λ) = getx(first(solve!!(dampen!!(setsystem(ls0, g, H), λ))))
vs_fill_solve_allocs(ls0, g, H, λ) = (vs_fill_solve(ls0, g, H, λ); @allocated vs_fill_solve(ls0, g, H, λ))

vs_gradient_solve(ls0, g) = getx(first(solve!!(setgradient(ls0, g))))
vs_gradient_solve_allocs(ls0, g) = (vs_gradient_solve(ls0, g); @allocated vs_gradient_solve(ls0, g))

# The may-mutate forms of the contract and the static system as a value (the contract's "Mutable systems and value
# systems")
@testset "valuesystem.jl" begin
    H = [4.0 1.0 0.5; 1.0 3.0 1.0; 0.5 1.0 2.0]
    g = [1.0, -2.0, 0.5]
    sc = [1.5, 2.0, 0.5]

    @testset "the generic !! forms return the mutable system they change" begin
        for ls in (makehessiansystem(copy(H), :auto), makehessiansystem(sparse(H), :auto), makejacobiansystem(4, 3, :qr))
            @test fillsbyvalue(ls) === False()
            @test zero!!(ls) === ls
            @test dampen!!(ls, 0.5) === ls && ls.lambda == 0.5
            @test dampen!!(ls, 0.25, sc) === ls && ls.lambda == 0.25 && ls.scaling == sc
            if !(ls isa DLS.AbstractJacobianLinearSystem)
                getA(ls) isa SparseMatrixCSC ? (nonzeros(getA(ls)) .= nonzeros(sparse(H))) : (getA(ls) .= H)
                getb(ls) .= g
                dampen!!(ls, 0.5)
                ls2, status = solve!!(ls, :auto)
                @test ls2 === ls && status == Success && getx(ls) ≈ (H + 0.5I) \ g
                ls3, status = solve!!(ls)
                @test ls3 === ls && status == Success
            end
            d = zeros(3)
            @test getdiag!!(d, ls) === d
            x = getx(ls)
            @test setx!!(ls, x) === ls && getx(ls) === x
            @test setx!!(ls, [1.0, 2.0, 3.0]) === ls && getx(ls) === x && x == [1.0, 2.0, 3.0]
            @test_throws MethodError setsystem(ls, g, H)
            @test_throws MethodError setgradient(ls, g)
        end
    end

    @testset "the static system is a value" begin
        for ls0 in (makehessiansystem(static(3), :auto), makehessiansystem(zeros(MMatrix{3, 3}), :ldl), makehessiansystem(zeros(SMatrix{3, 3}), :qr))
            @test fillsbyvalue(ls0) === True()
            @test !ismutable(ls0) && isbits(ls0)
            # no padding: its flag is a full word (Julia 1.13 copies a Bool's padding through memory at each rebuild)
            @test sizeof(ls0) == sum(sizeof, fieldtypes(typeof(ls0)))
            ls = setsystem(ls0, g, H)
            @test ls isa typeof(ls0)
            @test getA(ls) == H && getA(ls) isa SHermitianCompact{3, Float64, 6} && getb(ls) == g && getb(ls) isa SVector{3, Float64}
            @test getA(ls0) == zeros(3, 3)     # the value it was made from is unchanged
            # the lower triangle is what is taken, and an SHermitianCompact is taken as it is
            Hu = copy(H); Hu[1, 2] = 99.0
            @test getA(setsystem(ls0, g, Hu)) == H
            @test getA(setsystem(ls0, g, getA(ls))) === getA(ls)
            @test getA(setsystem(ls0, SVector{3}(g), SMatrix{3, 3}(H))) == H
            # a new gradient alone: the matrix, the solution and the damping stay
            d = dampen!!(setx!!(ls, [7.0, 8.0, 9.0]), 0.25, sc)
            dg = setgradient(d, [3.0, 2.0, 1.0])
            @test dg === setsystem(d, SVector(3.0, 2.0, 1.0), H) && getA(dg) === getA(d) && getb(d) == g
            @test getx(first(solve!!(dg))) === getx(first(solve!!(setsystem(d, [3.0, 2.0, 1.0], H))))
            # each !! form returns a new value of the same type, and leaves the value it was given as it was
            for s in (:auto, :cholesky, :ldl, :qr)
                l1 = dampen!!(ls, 0.5)
                l2 = dampen!!(ls, 0.25, sc)
                l3 = dampen!!(ls, 0.25, nothing)
                @test typeof(l1) === typeof(l2) === typeof(l3) === typeof(ls)
                @test ls.lambda == 0 && l1.lambda == 0.5 && !DLS.isset(l1.scaled) && DLS.isset(l2.scaled) && l2.scaling == sc && l3 === dampen!!(ls, 0.25)
                r1, st1 = solve!!(l1, s)
                @test st1 == Success && getx(r1) ≈ (H + 0.5I) \ g && getx(r1) isa SVector{3, Float64} && getx(l1) == zeros(3)
                r2, st2 = solve!!(l2, static(s))
                @test st2 == Success && getx(r2) ≈ (H + 0.25 * Diagonal(sc)) \ g
                # the damping of r2 is replaced, scaling included
                @test getx(first(solve!!(dampen!!(r2, 0.5), s))) == getx(r1)
            end
            # :auto: bitwise the static Cholesky of the damped matrix
            A_ = SMatrix{3, 3}(H) + 0.5 * I
            @test getx(first(solve!!(dampen!!(ls, 0.5)))) === SVector{3, Float64}(cholesky(Symmetric(A_)) \ SVector{3}(g))
            # zero!!, setx!!, getdiag!!, sharex and copy_structure
            z = zero!!(dampen!!(ls, 0.5))
            @test getA(z) == zeros(3, 3) && getb(z) == zeros(3) && z.lambda == 0.5
            @test getx(setx!!(ls, [1.0, 2.0, 3.0])) === SVector(1.0, 2.0, 3.0)
            @test getdiag!!(zeros(SVector{3}), ls) === SVector(4.0, 3.0, 2.0)
            @test getdiag!!(zeros(3), ls) == [4.0, 3.0, 2.0]
            solved = first(solve!!(ls))
            @test getx(sharex(ls0, solved)) === getx(solved) && getA(sharex(ls0, solved)) === getA(ls0)
            c = copy_structure(solved)
            @test c isa typeof(ls) && getA(c) == zeros(3, 3) && getx(c) === getx(solved)
            # the in-place forms are not defined for a value
            @test_throws ErrorException DLS.zero!(ls)          # setindex! on a static vector
            @test_throws ErrorException DLS.dampen!(ls, 0.5)   # setfield! on an immutable
            @test_throws MethodError DLS.solve!(ls, static(:auto))
            # nothing allocates (measured behind a function barrier: Julia 1.10 boxes variables captured at testset scope)
            @test vs_fill_solve_allocs(ls0, SVector{3}(g), SMatrix{3, 3}(H), 0.5) == 0
            @test vs_gradient_solve_allocs(ls, SVector{3}(g)) == 0
        end
        # A kept factor (`keepfactor`): the same solutions as without one, bit for bit
        @testset "kept factor, $T, :$s" for T in (Float64, Float32), s in (:auto, :cholesky, :ldl, :qr)
            P = zeros(MMatrix{3, 3, T})
            plain = setsystem(makehessiansystem(P, s), g, H)
            kept0 = makehessiansystem(P, s; keepfactor = static(true))
            @test isbits(kept0) && plain.factor === nothing
            isvalid(ls) = DLS.isset(ls.factor.valid)
            sol(ls) = (r = solve!!(ls, s); (getx(r[1]), r[2]))
            kept = setsystem(kept0, g, H)
            @test !isvalid(kept0) && !isvalid(kept)
            # a damped solve neither computes a factor nor uses one
            kd, st = solve!!(dampen!!(kept, 0.5), s)
            @test st == Success && !isvalid(kd) && getx(kd) === sol(dampen!!(plain, 0.5))[1]
            k1, st = solve!!(kept, s)
            @test st == Success && isvalid(k1) == (s !== :qr) && getx(k1) === sol(plain)[1]
            # carried by a new gradient, a damping, a set solution and sharex, and used after them
            g2 = [0.3, 0.1, -4.0]
            k2 = sharex(setx!!(dampen!!(dampen!!(setgradient(k1, g2), 0.25, sc), 0.0), g), k1)
            @test k2.factor === k1.factor && sol(k2) === sol(setgradient(plain, g2))
            # it is used: another factor in its place gives another solution, undamped only
            if s !== :qr
                other = first(solve!!(setsystem(kept0, g, H + I), s))
                fake = typeof(k1)(k1.A, k1.b, k1.x, k1.lambda, k1.scaling, k1.scaled, other.factor)
                @test sol(fake)[1] === getx(other)
                @test sol(dampen!!(fake, 0.5)) === sol(dampen!!(plain, 0.5))
            end
            for λs in ((0.5,), (0.25, sc))
                kd, st = solve!!(dampen!!(k2, λs...), s)
                @test kd.factor === k1.factor && (getx(kd), st) === sol(dampen!!(setgradient(plain, g2), λs...))
            end
            # dropped with the matrix it is of
            @test !isvalid(zero!!(k1)) && !isvalid(copy_structure(k1)) && copy_structure(k1) isa typeof(k1)
            H2 = H + Diagonal(sc)
            @test !isvalid(setsystem(k1, g, H2)) && sol(setsystem(k1, g, H2)) === sol(setsystem(plain, g, H2))
            # a failure is found again at each solve, and is not kept
            N = [-1.0 0.2 0.0; 0.2 1.0 0.0; 0.0 0.0 1.0]
            kn, st = solve!!(setsystem(k1, g, N), s)
            @test !isvalid(kn) && st == sol(setsystem(plain, g, N))[2] && solve!!(kn, s)[2] == st
            @test vs_fill_solve_allocs(kept0, SVector{3}(g), SMatrix{3, 3}(H), 0.0) == 0
            @test vs_gradient_solve_allocs(k1, SVector{3}(g)) == 0
        end
        for (H_, l) in ((zeros(3, 3), :auto), (sparse(1.0I, 3, 3), :auto), (3, :auto))
            @test_throws ArgumentError makehessiansystem(H_, l; keepfactor = static(true))
        end
        # Float32: the matrix rounded once into the system's element type
        ls32 = makehessiansystem(zeros(MMatrix{3, 3, Float32}), :auto)
        H1 = H .+ 1e-9
        l = setsystem(ls32, g, H1)
        @test getA(l) isa SHermitianCompact{3, Float32, 6} && getA(l) == Float32.(H1) && getb(l) isa SVector{3, Float64}
        @test systemeltype(l) === Float32
        # a failed solve returns the system as it was
        lneg = setsystem(makehessiansystem(static(2), :auto), [1.0, 1.0], [-1.0 0.0; 0.0 1.0])
        lres, st = solve!!(lneg, :cholesky)
        @test st == NotPositiveDefinite && lres === lneg
        @test isfinitesystem(lneg) && !isfinitesystem(setsystem(lneg, [1.0, 1.0], [NaN 0.0; 0.0 1.0]))
        @test max_diag(lneg) == 1.0 && quadform(getA(lneg), SVector(1.0, 2.0)) == 3.0
        @test quadratic_model_change(lneg, SVector(1.0, 2.0)) == 0.5 * 3.0 + 3.0
    end
end
