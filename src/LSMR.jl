# LSMR (Fong & Saunders, SIAM J. Sci. Comput. 33(5), 2950–2971, 2011) for stacks of right-hand sides
# sharing one operator. A stack holds `B` columns along its last axis, each a contiguous run of
# `length(A) ÷ B` entries.

"""
    LSMRStatus

Why a column of [`lsmr!`](@ref) stopped, with `r = b - A x` (`[b; 0] - [A; λI] x` under damping):

- `LSMR_RUNNING`: it has not.
- `LSMR_ZERO`: `A†b = 0`, so `x = 0` solves the problem.
- `LSMR_RESIDUAL`: `‖r‖ ≤ btol ‖b‖`.
- `LSMR_OPTIMAL`: `‖A†r‖ ≤ atol ‖A‖ ‖r‖` or `‖A†r‖ ≤ rtol ‖A†b‖`.
- `LSMR_NOISE`: `‖r‖ ≤ noise`.
- `LSMR_PRECISION`: `‖A†r‖ / (‖A‖ ‖r‖)` or `‖A†r‖ / ‖A†b‖` fell to `eps` before a requested tolerance
  was met.
- `LSMR_CONDITION`: the estimate of `cond(A)` reached `conlim` or `1/eps`.
- `LSMR_MAXITER`: the iteration limit.
"""
@enum LSMRStatus::Int8 begin
    LSMR_RUNNING
    LSMR_ZERO
    LSMR_RESIDUAL
    LSMR_OPTIMAL
    LSMR_NOISE
    LSMR_PRECISION
    LSMR_CONDITION
    LSMR_MAXITER
end

"""
    isconverged(status::LSMRStatus) -> Bool

Whether a column stopped on `x = 0`, `btol`, `atol`, `rtol` or `noise`.
"""
isconverged(s::LSMRStatus) = s in (LSMR_ZERO, LSMR_RESIDUAL, LSMR_OPTIMAL, LSMR_NOISE)

# ── Operator methods ─────────────────────────────────────────────────────────────────────────────

"""
    lsmr_ncolumns(op) -> Int

The number of columns `op` applies to at once.
"""
function lsmr_ncolumns end

"""
    lsmr_allocate_domain(op) -> array

A zeroed stack of `lsmr_ncolumns(op)` columns over the domain of `op`, the space of the unknowns.
"""
function lsmr_allocate_domain end

"""
    lsmr_allocate_range(op) -> array

A zeroed stack of `lsmr_ncolumns(op)` columns over the range of `op`, the space of the data.
"""
function lsmr_allocate_range end

"""
    lsmr_forward!(u, op, v, c, n) -> u

`u[:, k] = A v[:, k] + c[k] u[:, k]` for the columns `k = 1:n`, with `c` on the device of `v`.
"""
function lsmr_forward! end

"""
    lsmr_adjoint!(v, op, u, c, n) -> v

`v[:, k] = A† u[:, k] + c[k] v[:, k]` for the columns `k = 1:n`, or `A† u[:, k]` when `c === nothing`,
with `A†` the adjoint under the inner products of [`lsmr_range_norm2!`](@ref) and
[`lsmr_domain_norm2!`](@ref).
"""
function lsmr_adjoint! end

"""
    lsmr_range_norm2!(out, op, u, n) -> out

`out[k] = ‖u[:, k]‖²` in the inner product of the range of `op`, for the columns `k = 1:n`, into a vector
on the device of `u`; Euclidean unless `op` has a method. An operator whose range is divided among processes sums the
parts here and in [`lsmr_adjoint!`](@ref).
"""
lsmr_range_norm2!(out, op, u, n) = colnorm2!(out, u, n, lsmr_ncolumns(op))

"""
    lsmr_domain_norm2!(out, op, v, n) -> out

`out[k] = ‖v[:, k]‖²` in the inner product of the domain of `op`, for the columns `k = 1:n`, into a vector
on the device of `v`; Euclidean unless `op` has a method.
"""
lsmr_domain_norm2!(out, op, v, n) = colnorm2!(out, v, n, lsmr_ncolumns(op))

"""
    lsmr_write!(X, op, x, k, j) -> X

Column `k` of the iterate `x` into column `j` of the solution `X`; a copy unless `op` has a method.
"""
lsmr_write!(X, op, x, k, j) = colcopy!(X, j, x, k, lsmr_ncolumns(op))

"""
    lsmr_check_solution(X, op, ws)

Throw unless `X` can hold the solutions `ws` produces for `op`; `X` needs the length of the domain
unless `op` has a method.
"""
function lsmr_check_solution(X, op, ws)
    length(X) == length(ws.x) || throw(DimensionMismatch(
        "the solution holds $(length(X)) values; the operator's domain holds $(length(ws.x))"))
    return nothing
end

# ── Column primitives ────────────────────────────────────────────────────────────────────────────

"""
    colnorm2!(out, A, n, B) -> out

`out[k] = ‖A[:, k]‖²` for the first `n` of the `B` columns of `A`, into a vector on the device of `A`.
"""
function colnorm2!(out::AbstractVector, A::AbstractArray, n::Integer, B::Integer)
    len = length(A) ÷ B
    @inbounds for k in 1:n
        out[k] = _sumabs2(A, (k - 1) * len, len)
    end
    return out
end

const _BLOCK = 1024

# `Σ |A[o+1 : o+len]|²` as block sums added with Kahan compensation.
function _sumabs2(A::AbstractArray, o::Int, len::Int)
    T = real(eltype(A))
    s = zero(T)
    c = zero(T)
    i = 0
    @inbounds while i < len
        m = min(_BLOCK, len - i)
        p = zero(T)
        @simd for j in (o + i + 1):(o + i + m)
            p += abs2(A[j])
        end
        y = p - c
        t = s + y
        c = (t - s) - y
        s = t
        i += m
    end
    return s
end

"""
    colscale!(A, c, n, B) -> A

`A[:, k] .*= c[k]` for the first `n` of the `B` columns of `A`.
"""
function colscale!(A::AbstractArray, c::AbstractVector, n::Integer, B::Integer)
    len = length(A) ÷ B
    @inbounds for k in 1:n
        s = c[k]
        @simd for i in ((k - 1) * len + 1):(k * len)
            A[i] *= s
        end
    end
    return A
end

"""
    colaxpy!(y, a, x, n, B) -> y

`y[:, k] .+= a[k] .* x[:, k]` for the first `n` of the `B` columns.
"""
function colaxpy!(y::AbstractArray, a::AbstractVector, x::AbstractArray, n::Integer, B::Integer)
    len = length(y) ÷ B
    @inbounds for k in 1:n
        s = a[k]
        @simd for i in ((k - 1) * len + 1):(k * len)
            y[i] += s * x[i]
        end
    end
    return y
end

"""
    colxpby!(y, x, b, n, B) -> y

`y[:, k] .= x[:, k] .+ b[k] .* y[:, k]` for the first `n` of the `B` columns, or `y[:, k] .= x[:, k]`
when `b === nothing`.
"""
function colxpby!(y::AbstractArray, x::AbstractArray, b::AbstractVector, n::Integer, B::Integer)
    len = length(y) ÷ B
    @inbounds for k in 1:n
        s = b[k]
        @simd for i in ((k - 1) * len + 1):(k * len)
            y[i] = x[i] + s * y[i]
        end
    end
    return y
end

colxpby!(y::AbstractArray, x::AbstractArray, ::Nothing, n::Integer, B::Integer) =
    copyto!(y, 1, x, 1, n * (length(y) ÷ B))

"""
    colcopy!(dst, j, src, k, B) -> dst

Column `k` of the `B` columns of `src` into column `j` of `dst`.
"""
function colcopy!(dst::AbstractArray, j::Integer, src::AbstractArray, k::Integer, B::Integer)
    len = length(src) ÷ B
    return copyto!(dst, (j - 1) * len + 1, src, (k - 1) * len + 1, len)
end

# ── The recurrence ───────────────────────────────────────────────────────────────────────────────

# Givens rotation: `c a + s b = r`, `-s a + c b = 0`, `r = hypot(a, b)`.
@inline function _sym_ortho(a::T, b::T) where {T<:AbstractFloat}
    r = hypot(a, b)
    iszero(r) && return (one(T), zero(T), r)
    return (a / r, b / r, r)
end

struct _LSMRTolerances{T<:AbstractFloat}
    damp::T
    atol::T
    btol::T
    ctol::T
    rtol::T
    noise::T
end

# The scalars of one column, in the notation of Fong & Saunders §§2–5, with this iteration's `α` and the
# coefficients of `h̄ ← h + ch̄ h̄`, `x ← x + cx h̄`, `h ← v + ch h`.
struct _LSMRState{T<:AbstractFloat}
    ᾱ::T
    ρ::T
    ρ̄::T
    c̄::T
    s̄::T
    ζ::T
    ζ̄::T
    β̈::T             # ‖r‖ estimate, §3.3
    β̇::T
    ρ̇old::T
    τ̃old::T
    θ̃::T
    d::T
    normA2::T        # Σ (α² + β²)
    maxρ̄::T
    minρ̄::T
    normb::T
    normar0::T       # ‖A†b‖
    normr::T
    normar::T
    normA::T
    condA::T
    iters::Int
    status::LSMRStatus
    α::T
    ch̄::T
    cx::T
    ch::T
end

@inline _neg_α(st::_LSMRState) = -st.α
@inline _ch̄(st::_LSMRState) = st.ch̄
@inline _cx(st::_LSMRState) = st.cx
@inline _ch(st::_LSMRState) = st.ch

# The state after the first bidiagonalization step, `β₁ = ‖b‖`, `α₁ = ‖A†b‖/β₁`.
function _lsmr_init(α::T, β::T) where {T<:AbstractFloat}
    normar = α * β
    status = iszero(normar) ? LSMR_ZERO : LSMR_RUNNING
    return _LSMRState{T}(α, one(T), one(T), one(T), zero(T), zero(T), normar,
                         β, zero(T), one(T), zero(T), zero(T), zero(T),
                         α * α, zero(T), T(Inf), β, normar,
                         β, normar, α, one(T), 0, status, α, zero(T), zero(T), zero(T))
end

# One iteration on this iteration's bidiagonalization norms `α`, `β`: the new state.
function _lsmr_step(st::_LSMRState{T}, α::T, β::T, tol::_LSMRTolerances{T}) where {T}
    ĉ, ŝ, α̂ = _sym_ortho(st.ᾱ, tol.damp)
    ρold = st.ρ
    c, s, ρ = _sym_ortho(α̂, β)
    θnew = s * α
    ᾱ = c * α
    ρ̄old = st.ρ̄
    ζold = st.ζ
    θ̄ = st.s̄ * ρ
    ρtemp = st.c̄ * ρ
    c̄, s̄, ρ̄ = _sym_ortho(ρtemp, θnew)
    ζ = c̄ * st.ζ̄
    ζ̄ = -s̄ * st.ζ̄
    iters = st.iters + 1

    # The bidiagonalization terminated, so the iterate is exact and the coefficients below divide by
    # zero; `β = 0` means the data lie in the range of `A`.
    if iszero(ρ) || iszero(ρ̄)
        status = iszero(β) ? LSMR_RESIDUAL : LSMR_OPTIMAL
        normr = iszero(β) ? zero(T) : st.normr
        return _LSMRState{T}(ᾱ, ρ, ρ̄, c̄, s̄, ζ, ζ̄, st.β̈, st.β̇, st.ρ̇old, st.τ̃old, st.θ̃, st.d,
                             st.normA2, st.maxρ̄, st.minρ̄, st.normb, st.normar0, normr, abs(ζ̄),
                             st.normA, st.condA, iters, status, α, zero(T), zero(T), zero(T))
    end

    ch̄ = -(θ̄ * ρ / (ρold * ρ̄old))
    cx = ζ / (ρ * ρ̄)
    ch = -(θnew / ρ)

    β́ = ĉ * st.β̈
    β̌ = -ŝ * st.β̈
    β̂ = c * β́
    β̈ = -s * β́
    θ̃old = st.θ̃
    c̃old, s̃old, ρ̃old = _sym_ortho(st.ρ̇old, θ̄)
    θ̃ = s̃old * ρ̄
    ρ̇old = c̃old * ρ̄
    β̇ = -s̃old * st.β̇ + c̃old * β̂
    τ̃old = (ζold - θ̃old * st.τ̃old) / ρ̃old
    τ̇ = (ζ - θ̃ * τ̃old) / ρ̇old
    d = st.d + β̌ * β̌
    normr = sqrt(d + (β̇ - τ̇)^2 + β̈^2)

    normA2 = st.normA2 + β * β
    normA = sqrt(normA2)
    normA2 += α * α
    maxρ̄ = max(st.maxρ̄, ρ̄old)
    minρ̄ = st.iters == 0 ? st.minρ̄ : min(st.minρ̄, ρ̄old)
    condA = max(maxρ̄, ρtemp) / min(minρ̄, ρtemp)
    normar = abs(ζ̄)

    status = _lsmr_status(normr, normar, normA, condA, st.normb, st.normar0, tol)
    return _LSMRState{T}(ᾱ, ρ, ρ̄, c̄, s̄, ζ, ζ̄, β̈, β̇, ρ̇old, τ̃old, θ̃, d, normA2, maxρ̄, minρ̄,
                         st.normb, st.normar0, normr, normar, normA, condA, iters, status, α, ch̄, cx, ch)
end

# The tests of Fong & Saunders §6 in their order of precedence, the later assignment winning, with the
# tests on `‖A†r‖/‖A†b‖` and on `‖r‖` ranked beside `atol` and `btol`.
function _lsmr_status(normr::T, normar::T, normA::T, condA::T, normb::T, normar0::T,
                      tol::_LSMRTolerances{T}) where {T}
    test1 = normr / normb
    test2 = normA * normr > 0 ? normar / (normA * normr) : T(Inf)
    test3 = inv(condA)
    rel = normar / normar0
    status = LSMR_RUNNING
    (1 + test3 <= 1) && (status = LSMR_CONDITION)
    (1 + test2 <= 1 || rel <= eps(T)) && (status = LSMR_PRECISION)
    test3 <= tol.ctol && (status = LSMR_CONDITION)
    normr <= tol.noise && (status = LSMR_NOISE)
    (test2 <= tol.atol || max(rel, eps(T)) <= tol.rtol) && (status = LSMR_OPTIMAL)
    test1 <= tol.btol && (status = LSMR_RESIDUAL)
    return status
end

# ── Workspace and driver ─────────────────────────────────────────────────────────────────────────

"""
    LSMRWorkspace(op)

The arrays [`lsmr!`](@ref) iterates through for `op`, reusable across solves and across operators of the
same shape.

After a solve, the vectors `status`, `iterations`, `residual` (`max(‖A†r‖ / ‖A†b‖, eps)`), `normr`,
`normar`, `normA` (the Frobenius norm of the bidiagonalization, a bound on `‖A‖`) and `condA` (an
estimate of `cond(A)`) hold each column's outcome.
"""
struct LSMRWorkspace{T<:AbstractFloat, D<:AbstractArray, R<:AbstractArray, C<:AbstractVector{T},
                     S<:AbstractVector{_LSMRState{T}}, VT<:AbstractVector{T}, VI<:AbstractVector{<:Integer},
                     VLSMRS<:AbstractVector{<:LSMRStatus}, VLSMRST<:AbstractVector{_LSMRState{T}}}
    x::D
    v::D
    h::D
    h̄::D
    u::R
    # One entry per column on the device of the stacks; `states_host` is the copy the stopping tests read.
    c::C
    norm2::C
    α::C
    β::C
    states::S
    states_host::VLSMRST
    perm::VI
    status::VLSMRS
    iterations::VI
    residual::VT
    normr::VT
    normar::VT
    normA::VT
    condA::VT
end

function LSMRWorkspace(op)
    B = Int(lsmr_ncolumns(op))
    B >= 1 || throw(ArgumentError("an operator applies to at least one column; got $B"))
    x = lsmr_allocate_domain(op)
    u = lsmr_allocate_range(op)
    (length(x) % B == 0 && length(u) % B == 0) || throw(DimensionMismatch(
        "stacks of $(length(x)) and $(length(u)) values do not divide into $B columns"))
    T = real(eltype(x))
    col() = fill!(similar(x, T, B), zero(T))
    host() = zeros(T, B)
    states = fill!(similar(x, _LSMRState{T}, B), _lsmr_init(zero(T), zero(T)))
    states_host = _host_side(states)
    c = col()
    status = fill(LSMR_RUNNING, B)
    return LSMRWorkspace{T, typeof(x), typeof(u), typeof(c), typeof(states), Vector{T}, Vector{Int},
                         typeof(status), typeof(states_host)}(
        x, lsmr_allocate_domain(op), lsmr_allocate_domain(op), lsmr_allocate_domain(op), u,
        c, col(), col(), col(), states, states_host,
        collect(1:B), status, zeros(Int, B), host(), host(), host(), host(), host())
end

# A host vector is its own host side.
_host_side(c::Vector) = c
_host_side(c::AbstractVector{T}) where {T} = Vector{T}(undef, length(c))
_to_host!(h, c, n) = c === h ? h : copyto!(h, 1, c, 1, n)
_to_device!(c, h, n) = c === h ? c : copyto!(c, 1, h, 1, n)
_first(a::AbstractVector, n::Int) = view(a, 1:n)

Base.show(io::IO, ws::LSMRWorkspace{T}) where {T} =
    print(io, "LSMRWorkspace{", T, "}(", length(ws.perm), " columns of ", length(ws.x) ÷ length(ws.perm),
          " unknowns and ", length(ws.u) ÷ length(ws.perm), " data)")

"""
    SolverResult{T}(converged, iterations, residual)

The outcome of an iterative solve or fit: whether it met its tolerance, the iterations it took and its
final relative residual. A solve stopped short of its tolerance returns what it reached with
`converged == false`.
"""
struct SolverResult{T<:AbstractFloat}
    converged::Bool
    iterations::Int
    residual::T
end

"""
    SolverResult(ws::LSMRWorkspace, j) -> SolverResult

The outcome of column `j` of the last [`lsmr!`](@ref) through `ws`.
"""
SolverResult(ws::LSMRWorkspace{T}, j::Integer) where {T} =
    SolverResult{T}(isconverged(ws.status[j]), ws.iterations[j], ws.residual[j])

"""
    lsmr!(X, op, b, ws; maxiter, rtol = √eps, atol = 0, btol = 0, conlim = 1/eps, noise = 0,
          damp = 0) -> SolverResult

Minimize `‖b - A x‖² + damp² ‖x‖²` for each column of `b` by LSMR, writing each solution into the
matching column of `X`, with `A` given by `op` through [`lsmr_forward!`](@ref) and its companions.

The columns advance together, and a column that stops leaves the working set, so `op` is applied to the
first `n` columns of each stack it is handed. A column stops at the first test of
[`LSMRStatus`](@ref) that holds (`conlim = 0` drops the `conlim` test). The [`SolverResult`](@ref) says
whether every column converged, the most iterations any took and the largest `residual`
(`max(‖A†r‖ / ‖A†b‖, eps)`); `ws` holds each column's outcome, read by `SolverResult(ws, j)`.
"""
function lsmr!(X, op, b::AbstractArray, ws::LSMRWorkspace{T}; maxiter::Integer,
               rtol::Real = sqrt(eps(T)), atol::Real = 0, btol::Real = 0,
               conlim::Real = inv(eps(T)), noise::Real = 0, damp::Real = 0) where {T}
    B = length(ws.perm)
    length(b) == length(ws.u) || throw(DimensionMismatch(
        "the right-hand side holds $(length(b)) values; the operator's range holds $(length(ws.u))"))
    lsmr_check_solution(X, op, ws)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative; got $maxiter"))
    all(t -> t >= 0, (rtol, atol, btol, conlim, noise, damp)) ||
        throw(ArgumentError("tolerances, conlim and damp must be nonnegative"))
    tol = _LSMRTolerances{T}(T(damp), T(atol), T(btol), conlim > 0 ? inv(T(conlim)) : zero(T),
                             T(rtol), T(noise))
    x, v, h, h̄, u, c = ws.x, ws.v, ws.h, ws.h̄, ws.u, ws.c

    copyto!(u, b)
    lsmr_range_norm2!(ws.norm2, op, u, B)
    _normalizers!(ws.β, c, ws.norm2, B)
    colscale!(u, c, B, B)
    lsmr_adjoint!(v, op, u, nothing, B)
    lsmr_domain_norm2!(ws.norm2, op, v, B)
    _normalizers!(ws.α, c, ws.norm2, B)
    colscale!(v, c, B, B)
    fill!(x, zero(eltype(x)))
    fill!(h̄, zero(eltype(h̄)))
    copyto!(h, v)
    ws.states .= _lsmr_init.(ws.α, ws.β)
    @inbounds for k in 1:B
        ws.perm[k] = k
    end

    n = _retire!(X, op, ws, B, LSMR_RUNNING)
    iter = 0
    while n > 0 && iter < maxiter
        iter += 1
        st = _first(ws.states, n)
        _first(c, n) .= _neg_α.(st)
        lsmr_forward!(u, op, v, c, n)
        lsmr_range_norm2!(ws.norm2, op, u, n)
        _normalizers!(ws.β, c, ws.norm2, n)
        colscale!(u, c, n, B)

        _first(c, n) .= .-_first(ws.β, n)
        lsmr_adjoint!(v, op, u, c, n)
        lsmr_domain_norm2!(ws.norm2, op, v, n)
        _normalizers!(ws.α, c, ws.norm2, n)
        colscale!(v, c, n, B)

        st .= _lsmr_step.(st, _first(ws.α, n), _first(ws.β, n), (tol,))
        _first(c, n) .= _ch̄.(st)
        colxpby!(h̄, h, c, n, B)
        _first(c, n) .= _cx.(st)
        colaxpy!(x, c, h̄, n, B)
        _first(c, n) .= _ch.(st)
        colxpby!(h, v, c, n, B)
        n = _retire!(X, op, ws, n, LSMR_RUNNING)
    end
    _retire!(X, op, ws, n, LSMR_MAXITER)
    return SolverResult{T}(all(isconverged, ws.status), maximum(ws.iterations), maximum(ws.residual))
end

# `nrm[k] = √norm2[k]` and `c[k] = 1/nrm[k]` (0 for a zero norm) over the first `n` columns.
function _normalizers!(nrm::AbstractVector{T}, c::AbstractVector{T}, norm2::AbstractVector{T}, n::Int) where {T}
    s = _first(nrm, n)
    s .= sqrt.(max.(_first(norm2, n), zero(T)))
    _first(c, n) .= _inv_or_zero.(s)
    return c
end

@inline _inv_or_zero(s) = s > 0 ? inv(s) : zero(s)

# Write out each stopped column among the first `n`, taking `fallback` as the status of a running one,
# and move the rest to the front with their vectors and state; `perm[s]` is the caller's column in slot
# `s`, and swapping keeps `perm` a permutation of `1:B`. The states are read once and written back only
# when a running column moved.
function _retire!(X, op, ws::LSMRWorkspace, n::Int, fallback::LSMRStatus)
    B = length(ws.perm)
    states = _to_host!(ws.states_host, ws.states, n)
    w = 0
    moved = false
    @inbounds for s in 1:n
        st = states[s]
        status = st.status == LSMR_RUNNING ? fallback : st.status
        if status != LSMR_RUNNING
            j = ws.perm[s]
            lsmr_write!(X, op, ws.x, s, j)
            _record!(ws, j, st, status)
            continue
        end
        w += 1
        if w != s
            for A in (ws.x, ws.v, ws.h, ws.h̄)
                colcopy!(A, w, A, s, B)
            end
            colcopy!(ws.u, w, ws.u, s, B)
            states[w] = st
            ws.perm[w], ws.perm[s] = ws.perm[s], ws.perm[w]
            moved = true
        end
    end
    moved && _to_device!(ws.states, states, w)
    return w
end

function _record!(ws::LSMRWorkspace{T}, j::Int, st::_LSMRState{T}, status::LSMRStatus) where {T}
    ws.status[j] = status
    ws.iterations[j] = st.iters
    ws.residual[j] = status == LSMR_ZERO ? zero(T) : max(st.normar / st.normar0, eps(T))
    ws.normr[j] = st.normr
    ws.normar[j] = st.normar
    ws.normA[j] = st.normA
    ws.condA[j] = st.condA
    return nothing
end

# ── An operator from two functions ───────────────────────────────────────────────────────────────

"""
    FunctionOperator(forward!, adjoint!, domain, range)

The operator applied by `forward!(y, x)`, which writes `A x` into `y`, with `adjoint!(x, y)` writing
`A† y` into `x`, over stacks shaped like `domain` and `range` with the columns along their last axes;
both spaces take the Euclidean inner product.
"""
struct FunctionOperator{F, G, D<:AbstractArray, R<:AbstractArray}
    forward!::F
    adjoint!::G
    w::D
    t::R
    function FunctionOperator(forward!::F, adjoint!::G, domain::AbstractArray,
                              range::AbstractArray) where {F, G}
        B = size(domain, ndims(domain))
        size(range, ndims(range)) == B || throw(DimensionMismatch(
            "the domain has $B columns and the range $(size(range, ndims(range)))"))
        w, t = _zeroed(domain), _zeroed(range)
        return new{F, G, typeof(w), typeof(t)}(forward!, adjoint!, w, t)
    end
end

_zeroed(A::AbstractArray) = fill!(similar(A), zero(eltype(A)))

Base.show(io::IO, op::FunctionOperator) =
    print(io, "FunctionOperator(", size(op.w), " → ", size(op.t), ")")

lsmr_ncolumns(op::FunctionOperator) = size(op.w, ndims(op.w))
lsmr_allocate_domain(op::FunctionOperator) = _zeroed(op.w)
lsmr_allocate_range(op::FunctionOperator) = _zeroed(op.t)

function lsmr_forward!(u, op::FunctionOperator, v, c, n)
    op.forward!(op.t, v)
    return colxpby!(u, op.t, c, n, lsmr_ncolumns(op))
end

function lsmr_adjoint!(v, op::FunctionOperator, u, c, n)
    op.adjoint!(op.w, u)
    return colxpby!(v, op.w, c, n, lsmr_ncolumns(op))
end

# ── Right preconditioning ────────────────────────────────────────────────────────────────────────

"""
    lsmr_precondition!(z, N, v, ks) -> z

`z[:, k] = N v[:, k]` for the columns `k in ks`.
"""
function lsmr_precondition! end

"""
    lsmr_precondition_adjoint!(v, N, z, c, n) -> v

`v[:, k] = N† z[:, k] + c[k] v[:, k]` for the columns `k = 1:n`, or `N† z[:, k]` when `c === nothing`.
"""
function lsmr_precondition_adjoint! end

"""
    RightPreconditioned(op, N)

The operator `A N` of `op`, for a solve through `x = N y`: [`lsmr!`](@ref) runs on `y` and writes `x`.
`N` supplies [`lsmr_precondition!`](@ref) and [`lsmr_precondition_adjoint!`](@ref), its adjoint taken in
the domain inner product of `op`.
"""
struct RightPreconditioned{O, P, D<:AbstractArray}
    op::O
    N::P
    z::D
end

function RightPreconditioned(op, N)
    z = lsmr_allocate_domain(op)
    _check_preconditioner(N, z, lsmr_ncolumns(op))
    return RightPreconditioned(op, N, z)
end

_check_preconditioner(N, z, B) = nothing

Base.show(io::IO, p::RightPreconditioned) = print(io, "RightPreconditioned(", p.op, ")")

lsmr_ncolumns(p::RightPreconditioned) = lsmr_ncolumns(p.op)
lsmr_allocate_domain(p::RightPreconditioned) = lsmr_allocate_domain(p.op)
lsmr_allocate_range(p::RightPreconditioned) = lsmr_allocate_range(p.op)
lsmr_range_norm2!(out, p::RightPreconditioned, u, n) = lsmr_range_norm2!(out, p.op, u, n)
lsmr_domain_norm2!(out, p::RightPreconditioned, v, n) = lsmr_domain_norm2!(out, p.op, v, n)
lsmr_check_solution(X, p::RightPreconditioned, ws) = lsmr_check_solution(X, p.op, ws)

function lsmr_forward!(u, p::RightPreconditioned, v, c, n)
    lsmr_precondition!(p.z, p.N, v, 1:n)
    return lsmr_forward!(u, p.op, p.z, c, n)
end

function lsmr_adjoint!(v, p::RightPreconditioned, u, c, n)
    lsmr_adjoint!(p.z, p.op, u, nothing, n)
    return lsmr_precondition_adjoint!(v, p.N, p.z, c, n)
end

function lsmr_write!(X, p::RightPreconditioned, y, k, j)
    lsmr_precondition!(p.z, p.N, y, k:k)
    return lsmr_write!(X, p.op, p.z, k, j)
end

"""
    RangeWeighted(op, w)

`op` with the range inner product `⟨u, u′⟩ = Σⱼ wⱼ conj(uⱼ) u′ⱼ` on each column, `w` nonnegative and
shaped like one column of the range: [`lsmr!`](@ref) then minimizes `Σⱼ wⱼ |bⱼ − (A x)ⱼ|²`, the least
squares of a quadrature with weights `w`, and the adjoint it applies is `A^H W`. A zero weight removes its
point from the fit, whatever `b` holds there (a masked value, `NaN` or `Inf`). The norm and the adjoint
go through `op`'s own, on `√w ∘ u` and `w ∘ u`, so a range divided among processes sums its parts as
before.

Weights that approximate a quadrature of the points, as their Voronoi areas do, bring `A^H W A` nearer a
multiple of the identity than `A^H A`, and the fit takes fewer iterations. At random points the
conditioning is set mostly by the number of points per unknown, which no weighting changes.
"""
struct RangeWeighted{O, W<:AbstractArray, R<:AbstractArray}
    op::O
    sqrtw::W
    w::W
    t::R
end

function RangeWeighted(op, w::AbstractArray)
    t = lsmr_allocate_range(op)
    B = lsmr_ncolumns(op)
    length(w) * B == length(t) || throw(DimensionMismatch(
        "the weights hold $(length(w)) values; a column of the range holds $(length(t) ÷ B)"))
    all(x -> x >= 0 && isfinite(x), w) || throw(ArgumentError("range weights must be nonnegative and finite"))
    s = sqrt.(w)
    return RangeWeighted(op, s, copyto!(similar(s), w), t)
end

"""
    RangeWeighted(op, p::RangeWeighted)

`op` with the weights of `p`, sharing `p`'s arrays: `op` acts on the range `p.op` acts on, as a
process's share of a range divided among processes does.
"""
function RangeWeighted(op, p::RangeWeighted)
    lsmr_ncolumns(op) == lsmr_ncolumns(p.op) || throw(DimensionMismatch(
        "the operator has $(lsmr_ncolumns(op)) columns; the weighted one $(lsmr_ncolumns(p.op))"))
    return RangeWeighted(op, p.sqrtw, p.w, p.t)
end

Base.show(io::IO, p::RangeWeighted) = print(io, "RangeWeighted(", p.op, ")")

lsmr_ncolumns(p::RangeWeighted) = lsmr_ncolumns(p.op)
lsmr_allocate_domain(p::RangeWeighted) = lsmr_allocate_domain(p.op)
lsmr_allocate_range(p::RangeWeighted) = lsmr_allocate_range(p.op)
lsmr_domain_norm2!(out, p::RangeWeighted, v, n) = lsmr_domain_norm2!(out, p.op, v, n)
lsmr_check_solution(X, p::RangeWeighted, ws) = lsmr_check_solution(X, p.op, ws)
lsmr_write!(X, p::RangeWeighted, x, k, j) = lsmr_write!(X, p.op, x, k, j)
lsmr_forward!(u, p::RangeWeighted, v, c, n) = lsmr_forward!(u, p.op, v, c, n)

function lsmr_range_norm2!(out, p::RangeWeighted, u, n)
    _diagscale!(p.t, p.sqrtw, u, 1:n)
    return lsmr_range_norm2!(out, p.op, p.t, n)
end

function lsmr_adjoint!(v, p::RangeWeighted, u, c, n)
    _diagscale!(p.t, p.w, u, 1:n)
    return lsmr_adjoint!(v, p.op, p.t, c, n)
end

"""
    DiagonalPreconditioner(d)

`N = Diagonal(d)` on each column of a domain stack, with `d` shaped like one column.
"""
struct DiagonalPreconditioner{A<:AbstractArray}
    d::A
end

Base.show(io::IO, N::DiagonalPreconditioner) = print(io, "DiagonalPreconditioner(", size(N.d), ")")

function _check_preconditioner(N::DiagonalPreconditioner, z, B)
    length(N.d) * B == length(z) || throw(DimensionMismatch(
        "the diagonal holds $(length(N.d)) values; a column of the domain holds $(length(z) ÷ B)"))
    return nothing
end

lsmr_precondition!(z, N::DiagonalPreconditioner, v, ks::UnitRange{Int}) = _diagscale!(z, N.d, v, ks)
lsmr_precondition_adjoint!(v, N::DiagonalPreconditioner, z, c, n) = _diagscale_adjoint!(v, N.d, z, c, n)

# `d v`, and zero where `d` is zero whatever `v` holds there, `NaN` and `Inf` included.
@inline _weighted(d, v) = (p = d * v; ifelse(iszero(d), zero(p), p))

function _diagscale!(z::AbstractArray, d::AbstractArray, v::AbstractArray, ks::UnitRange{Int})
    len = length(d)
    @inbounds for k in ks
        o = (k - 1) * len
        @simd for i in 1:len
            z[o + i] = _weighted(d[i], v[o + i])
        end
    end
    return z
end

function _diagscale_adjoint!(v::AbstractArray, d::AbstractArray, z::AbstractArray, c::AbstractVector,
                             n::Integer)
    len = length(d)
    @inbounds for k in 1:n
        o = (k - 1) * len
        s = c[k]
        @simd for i in 1:len
            v[o + i] = conj(d[i]) * z[o + i] + s * v[o + i]
        end
    end
    return v
end

function _diagscale_adjoint!(v::AbstractArray, d::AbstractArray, z::AbstractArray, ::Nothing,
                             n::Integer)
    len = length(d)
    @inbounds for k in 1:n
        o = (k - 1) * len
        @simd for i in 1:len
            v[o + i] = conj(d[i]) * z[o + i]
        end
    end
    return v
end
