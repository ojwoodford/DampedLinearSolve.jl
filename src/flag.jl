# A flag held in an immutable state that is passed and returned by value (the static system, the loop's state, an
# iterator's data): a `Bool` stored in a full word. A `Bool` field leaves 7 bytes of padding after it, and Julia 1.13
# copies that padding through memory each time the state is rebuilt (a batch of small static problems ran a
# third slower for it, measured 2026-11-30); a word has none. Written from a `Bool` (the constructors convert), read
# with `isset`.
struct WordFlag
    on::UInt64
end
Base.convert(::Type{WordFlag}, b::Bool) = WordFlag(b)
@inline isset(f::WordFlag) = f.on != 0
