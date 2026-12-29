module HealthLLMLibPQExt

using HealthLLM
using LibPQ

# The only LibPQ-specific code: route the Database module's queries through
# LibPQ. Loaded automatically when a session has both HealthLLM and LibPQ.
function HealthLLM.Database._pg_execute(conn::LibPQ.Connection, sql::AbstractString, params=())
    return isempty(params) ? LibPQ.execute(conn, sql) : LibPQ.execute(conn, sql, params)
end

end
