# Over `axes(a, 1)`, not `eachindex(a, b)`: where the vectors' types are not inferred (an optimizer's prediction of the
# change in cost, compiled for an abstract system), `eachindex` was compiled through `IndexStyle(::AbstractVector)`,
# invalidated by every package that adds an array type with its own `IndexStyle` (ImageMorphology, under VGO)
function fast_dot(a::AbstractVector, b::AbstractVector)
    axes(a, 1) == axes(b, 1) || throw(DimensionMismatch("vectors have axes $(axes(a, 1)) and $(axes(b, 1))"))
    total = zero(promote_type(eltype(a), eltype(b)))
    @inbounds @fastmath @simd for i in axes(a, 1)
        total += a[i] * b[i]
    end   # COV_EXCL_LINE: the end of an @simd loop; Julia 1.10 counts it, but never runs it
    return total
end

# quadform(A, v) is the quadratic form v' A v, for whatever storage A the Hessian has. The generic
# method is LinearAlgebra's three-argument dot, so any storage that has a `dot(x, A, y)` method needs
# nothing here. Matrix, StaticArray and SparseMatrixCSC have hand-written native loops instead:
# single-threaded, so they never call BLAS (see rules.md, 23).
quadform(A, v) = dot(v, A, v)

function quadform(A::Matrix, b::Vector)
    total = zero(eltype(b))
    @inbounds for i in eachindex(b)
        subtotal = zero(eltype(b))
        @fastmath @simd for j in eachindex(b)
            subtotal += A[j, i] * b[j]
        end   # COV_EXCL_LINE: the end of an @simd loop; Julia 1.10 counts it, but never runs it
        total += b[i] * subtotal
    end
    return total
end

# Inlined, so that a static system and step stay in registers across the call (a static system is small)
@inline function quadform(A::StaticArray, b::StaticArray)
    total = zero(eltype(b))
    @inbounds for i in eachindex(b)
        subtotal = zero(eltype(b))
        @fastmath @simd for j in eachindex(b)
            subtotal += A[j, i] * b[j]
        end   # COV_EXCL_LINE: the end of an @simd loop; Julia 1.10 counts it, but never runs it
        total += b[i] * subtotal
    end
    return total
end

# A static system's matrix, expanded first. The loops above index with run-time indices: applied to the system's own value
# (as a function that indexes it so, or takes it by reference, is), they make the compiler hold the matrix in memory, and
# copy it whole wherever an optimizer's loop passes it on. Here they index a temporary
@inline quadform(A::SHermitianCompact{N}, b::StaticArray) where N = quadform(SMatrix{N, N}(A), b)

function quadform(A::SparseMatrixCSC, b::Vector)
    total = zero(eltype(b))
    for i in eachindex(b)
        coltotal = zero(eltype(b))
        for j in nzrange(A, i)
            @inbounds @fastmath coltotal += A.nzval[j] * b[A.rowval[j]]
        end
        @inbounds @fastmath coltotal *= b[i]
        total += coltotal
    end
    return total
end
