using HealthLLM
using HealthLLM.Database: validate_embeddings_inputs

@testset "Database" begin
    @testset "_vector_to_pgarray" begin
        @test HealthLLM.Database._vector_to_pgarray([1.0, 2.0, 3.0]) == "[1.0,2.0,3.0]"
        @test HealthLLM.Database._vector_to_pgarray([1, 2, 3]) == "[1,2,3]"
        @test HealthLLM.Database._vector_to_pgarray(Float64[]) == "[]"
        @test HealthLLM.Database._vector_to_pgarray(Float32[0.1, 0.2]) == "[0.1,0.2]"
    end

    @testset "validate_embeddings_inputs" begin
        embeddings = rand(384, 10)
        chunks = ["chunk $i" for i in 1:10]

        @test validate_embeddings_inputs(embeddings, chunks, 384) === nothing

        @test_throws DimensionMismatch validate_embeddings_inputs(
            rand(128, 10), chunks, 384
        )
        @test_throws DimensionMismatch validate_embeddings_inputs(
            embeddings, chunks[1:5], 384
        )
    end
end

# A stand-in connection that records every statement, so the transaction logic
# runs without a PostgreSQL server.
struct _RecordingConn
    log::Vector{Any}
    fail_on::Union{Nothing,String}
end
_RecordingConn(; fail_on=nothing) = _RecordingConn(Any[], fail_on)

function HealthLLM.Database._pg_execute(conn::_RecordingConn, sql::AbstractString, params=())
    push!(conn.log, (strip(sql), params))
    conn.fail_on !== nothing && occursin(conn.fail_on, sql) && error("simulated failure")
    return occursin("SELECT", sql) ? [(; id=1, chunk="c1", distance=0.25)] : nothing
end

@testset "pgvector via _pg_execute" begin
    using HealthLLM: store_embeddings_pgvector, search_embeddings_pgvector

    conn = _RecordingConn()
    @test store_embeddings_pgvector(conn, Float32[1 0; 0 1], ["a", "b"], 2; table="t") === nothing
    stmts = first.(conn.log)
    @test startswith(stmts[1], "CREATE TABLE IF NOT EXISTS t")
    @test stmts[2] == "BEGIN"
    @test count(startswith("INSERT INTO t"), stmts) == 2
    @test conn.log[3][2] == ("a", "[1.0,0.0]")
    @test stmts[end] == "COMMIT"

    failing = _RecordingConn(; fail_on="INSERT")
    @test_throws ErrorException store_embeddings_pgvector(failing, Float32[1 0; 0 1], ["a", "b"], 2)
    @test first(failing.log[end]) == "ROLLBACK"

    hits = search_embeddings_pgvector(conn, [1.0, 0.0], 1; table="t", metric=:l2)
    @test hits == [(; id=1, chunk="c1", distance=0.25)]
    @test occursin("<->", first(conn.log[end]))
    @test conn.log[end][2] == ("[1.0,0.0]", 1)

    # Without a LibPQ connection the error says what to do.
    err = try
        store_embeddings_pgvector("not a connection", Float32[1 0; 0 1], ["a", "b"], 2)
    catch e
        e
    end
    @test err isa ArgumentError && occursin("using LibPQ", err.msg)
end

@testset "LibPQ extension" begin
    @test Base.get_extension(HealthLLM, :HealthLLMLibPQExt) === nothing
    @eval using LibPQ
    ext = Base.get_extension(HealthLLM, :HealthLLMLibPQExt)
    @test ext !== nothing
    @test hasmethod(HealthLLM.Database._pg_execute, Tuple{LibPQ.Connection,String,Tuple})
end
