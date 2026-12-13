$base = "http://localhost:8090"
$ct = "application/json"
Write-Host "== load: 24 embed requests, concurrency 4, 3 waves =="
$texts = 1..24 | ForEach-Object { "load test document number $_ about distributed systems and vector databases" }
$results = $texts | ForEach-Object -Parallel {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $b = @{ input = $_ } | ConvertTo-Json -Compress
        $r = Invoke-RestMethod -Method Post "http://localhost:8090/v1/embeddings" -Headers @{ Authorization = "Bearer local" } -ContentType "application/json" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300
        [pscustomobject]@{ ok = ($r.data[0].embedding.Count -eq 32); ms = $sw.Elapsed.TotalMilliseconds }
    } catch {
        [pscustomobject]@{ ok = $false; ms = $sw.Elapsed.TotalMilliseconds }
    }
} -ThrottleLimit 4
$okN = ($results | Where-Object ok).Count
$sorted = $results.ms | Sort-Object
$p50 = $sorted[[int]($sorted.Count * 0.5)]
$p95 = $sorted[[int][Math]::Ceiling($sorted.Count * 0.95) - 1]
$avg = ($sorted | Measure-Object -Average).Average
Write-Host ("embed: ok=" + $okN + "/" + $results.Count + " avg={0:N0}ms p50={1:N0}ms p95={2:N0}ms max={3:N0}ms" -f $avg, $p50, $p95, $sorted[-1])

Write-Host "`n== load: 2 parallel chat requests (RAG path), small max_tokens =="
$chats = 1..2 | ForEach-Object -Parallel {
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $b = @{ messages = @(@{ role = "user"; content = "Capital of France, one word. Run $_" }); max_tokens = 200 } | ConvertTo-Json -Depth 5
        $r = Invoke-RestMethod -Method Post "http://localhost:8090/v1/chat/completions" -Headers @{ Authorization = "Bearer local" } -ContentType "application/json" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 600
        [pscustomobject]@{ ok = ($r.choices.Count -ge 1); ms = $sw.Elapsed.TotalMilliseconds; tok = $r.usage.completion_tokens }
    } catch {
        [pscustomobject]@{ ok = $false; ms = $sw.Elapsed.TotalMilliseconds; tok = 0 }
    }
} -ThrottleLimit 2
$chats | ForEach-Object { "chat ok={0} ms={1:N0} completion_tokens={2}" -f $_.ok, $_.ms, $_.tok }
