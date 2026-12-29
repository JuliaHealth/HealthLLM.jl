using HealthLLM
using HealthLLM.Database: validate_embeddings_inputs, store_embeddings_pgvector,
    search_embeddings_pgvector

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
    # Load LibPQ by package id rather than `using`, so no new global binding is
    # needed in this world (Julia 1.12 partitions bindings by world age).
    libpq = Base.require(Base.PkgId(Base.UUID("194296ae-ab2e-5f79-8cd4-7183a0a5a0d1"), "LibPQ"))
    @test Base.get_extension(HealthLLM, :HealthLLMLibPQExt) !== nothing
    @test Base.invokelatest() do
        hasmethod(HealthLLM.Database._pg_execute, Tuple{getglobal(libpq, :Connection),String,Tuple})
    end
end
