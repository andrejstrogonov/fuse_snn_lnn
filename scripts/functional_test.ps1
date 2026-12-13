$ErrorActionPreference = "Stop"
$base = "http://localhost:8090"
$hdr = @{ Authorization = "Bearer local" }
$ct = "application/json; charset=utf-8"
$ok = 0; $fail = 0
function Check($name, $cond) { if ($cond) { Write-Host "PASS: $name" -ForegroundColor Green; $script:ok++ } else { Write-Host "FAIL: $name" -ForegroundColor Red; $script:fail++ } }

# 1. health
$h = Invoke-RestMethod "$base/healthz" -TimeoutSec 10
Check "healthz ok" ($h.status -eq "ok" -and $h.fused_dim -eq 32)

# 2. models
$m = Invoke-RestMethod "$base/v1/models" -TimeoutSec 10
Check "models lists 2" ($m.data.Count -ge 2)

# 3. store several memories via embeddings (populates Qdrant)
$docs = @(
  "Paris is the capital of France.",
  "The Eiffel Tower is in Paris and is 330 meters tall.",
  "Meristems are plant tissues responsible for growth.",
  "Rust is a systems programming language with ownership.",
  "The RTX 4070 Ti Super has 16GB of VRAM."
)
foreach ($d in $docs) {
  $b = @{ input = $d } | ConvertTo-Json -Compress
  $r = Invoke-RestMethod -Method Post "$base/v1/embeddings" -Headers $hdr -ContentType $ct -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 120
  $dim = $r.data[0].embedding.Count
  Check "embed fused dim=32 for: '$($d.Substring(0,[Math]::Min(25,$d.Length)))'" ($dim -eq 32)
}

# 4. memory search: top hit for a Paris query should be a Paris doc
$sb = @{ query = "capital of France"; top_k = 2 } | ConvertTo-Json -Compress
$s = Invoke-RestMethod -Method Post "$base/memory/search" -Headers $hdr -ContentType $ct -Body ([Text.Encoding]::UTF8.GetBytes($sb)) -TimeoutSec 60
$topText = $s.results[0].payload.text
Check "memory search top hit mentions Paris" ($topText -match "Paris")
Write-Host "   top hit: $topText (score $($s.results[0].score))"

# 5. chat completions (RAG) - non-streaming
$cb = @{ messages = @(@{ role = "user"; content = "What is the capital of France? Answer in one word." }) } | ConvertTo-Json -Depth 5
$c = Invoke-RestMethod -Method Post "$base/v1/chat/completions" -Headers $hdr -ContentType $ct -Body ([Text.Encoding]::UTF8.GetBytes($cb)) -TimeoutSec 300
$choice = $c.choices[0].message
$answer = if ($choice.content) { $choice.content } else { "(reasoning-only, no content)" }
Check "chat returns choices" ($c.choices.Count -ge 1)
Write-Host "   chat content: $answer"
Write-Host "   usage: $($c.usage | ConvertTo-Json -Compress)"

# 6. streaming passthrough
$st = @{ stream = $true; messages = @(@{ role = "user"; content = "Say OK." }) } | ConvertTo-Json -Depth 5
$stFile = Join-Path ([IO.Path]::GetTempPath()) "fuse_stream_req.json"
[IO.File]::WriteAllText($stFile, $st, [Text.UTF8Encoding]::new($false))
$raw = curl.exe -s -N -D - -o - -m 300 -X POST "$base/v1/chat/completions" -H "Content-Type: $ct" -H "Authorization: Bearer local" --data-binary "@$stFile"
$hasSSE = ($raw -match "text/event-stream") -and ($raw -join "`n" | Select-String -Pattern "data:")
Check "stream returns event-stream chunks" ($hasSSE -ne $null)

Write-Host "`n==== functional: $ok passed, $fail failed ====" -ForegroundColor ($(if ($fail -eq 0) {"Green"} else {"Yellow"}))
exit $fail
