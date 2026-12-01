function fast_dot(a::AbstractVector, b::AbstractVector)
    total = zero(promote_type(eltype(a), eltype(b)))
    @inbounds @fastmath @simd for i in eachindex(a, b)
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
