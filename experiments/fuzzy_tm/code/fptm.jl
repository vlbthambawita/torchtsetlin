# Adapter: trains Tsetlin.jl on the arrays the Python harness exports and writes one JSON record.
# Started by code/run.py. Arguments are key=value pairs.
#
#   tsetlin   path of the Tsetlin.jl checkout
#   dir       folder with x_train.bin, y_train.bin, x_test.bin, y_test.bin (UInt64 words, Int32 labels)
#   out       JSON file to write; the predictions of the last epoch go to dir/pred.bin (Int32)
#   n_train n_test features, clauses T S L LF states limit, epochs seed shuffle index reps
#   preds     optional: file that receives the predictions of every epoch (epochs x n_test Int32)

const A = Dict(String(split(a, "=", limit=2)[1]) => String(split(a, "=", limit=2)[2]) for a in ARGS)
geti(k) = parse(Int, A[k])

include(joinpath(A["tsetlin"], "src", "Tsetlin.jl"))
using .Tsetlin: TMClassifier, InputBatch, train!, predict, accuracy
using Random
using Base.Threads

function readx(path, nwords, n)
    X = InputBatch(undef, nwords, n)
    read!(path, X)
    return X
end

function ready(path, n)
    y = Vector{Int32}(undef, n)
    read!(path, y)
    return y
end

jlist(v) = "[" * join(v, ", ") * "]"

function main()
    F, ntr, nte = geti("features"), geti("n_train"), geti("n_test")
    nwords = cld(F, 64)
    dir = A["dir"]
    Xtr, ytr = readx(joinpath(dir, "x_train.bin"), nwords, ntr), ready(joinpath(dir, "y_train.bin"), ntr)
    Xte, yte = readx(joinpath(dir, "x_test.bin"), nwords, nte), ready(joinpath(dir, "y_test.bin"), nte)
    epochs, reps = geti("epochs"), geti("reps")
    shuffle, index = geti("shuffle") == 1, geti("index") == 1
    Random.seed!(geti("seed"))
    mk() = TMClassifier(F, ytr, geti("clauses"), geti("T"), geti("S"), geti("L"), geti("LF"),
                        states_num=geti("states"), include_limit=geti("limit"))

    # Warm-up on a model of the same type (clause count and LF are type parameters): the
    # compilation happens here and is timed apart.
    m, mt = min(256, ntr), min(256, nte)
    compile_s = @elapsed begin
        tm0 = mk()
        train!(tm0, Xtr[:, 1:m], ytr[1:m], shuffle=shuffle, index=index)
        accuracy(predict(tm0, Xte[:, 1:mt], index=index), yte[1:mt])
        predict(Tsetlin.compile(tm0), Xte[:, 1:mt], index=index)
        Tsetlin.literals_sum(tm0)
    end

    tm = mk()
    train_s, test_s, acc = Float64[], Float64[], Float64[]
    pred = Vector{Int32}(undef, nte)
    preds_io = haskey(A, "preds") ? open(A["preds"], "w") : nothing
    for e in 1:epochs
        push!(train_s, @elapsed train!(tm, Xtr, ytr, shuffle=shuffle, index=index))
        push!(test_s, @elapsed (pred = predict(tm, Xte, index=index)))
        push!(acc, accuracy(pred, yte))
        preds_io === nothing || write(preds_io, Vector{Int32}(pred))
    end
    preds_io === nothing || close(preds_io)
    tmc = Tsetlin.compile(tm)
    plain_s = [@elapsed(predict(tm, Xte, index=index)) for _ in 1:reps]
    compiled_s = [@elapsed(predict(tmc, Xte, index=index)) for _ in 1:reps]
    same = predict(tmc, Xte, index=index) == pred
    write(joinpath(dir, "pred.bin"), pred)

    n_clause_rows = tm.classes_num * 2 * floor(Int, tm.clauses_num / 2)
    open(A["out"], "w") do io
        println(io, "{")
        println(io, "\"threads\": $(nthreads()),")
        println(io, "\"compile_s\": $(compile_s),")
        println(io, "\"train_s\": $(jlist(train_s)),")
        println(io, "\"test_s\": $(jlist(test_s)),")
        println(io, "\"acc\": $(jlist(acc)),")
        println(io, "\"predict_plain_s\": $(jlist(plain_s)),")
        println(io, "\"predict_compiled_s\": $(jlist(compiled_s)),")
        println(io, "\"compiled_same_predictions\": $(same),")
        println(io, "\"n_clauses_total\": $(n_clause_rows),")
        println(io, "\"literals_per_clause\": $(Tsetlin.literals_sum(tm) / n_clause_rows)")
        println(io, "}")
    end
end

main()
