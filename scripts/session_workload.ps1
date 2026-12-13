$base = "http://127.0.0.1:8090"
$hdr = @{ Authorization = "Bearer local" }
function Counter($name) { [double]((curl.exe -s "$base/metrics" | Select-String "^$name ").ToString().Split(" ")[-1]) }

Write-Host "== phase 1: load OpenFPGA context once (20 docs, store=true) =="
$corpus = @(
  "openfpga_arch.xml defines the FPGA architecture: pb_type blocks, SB switch block and connection blocks",
  "pb_type in openfpga XML has inputs, outputs and clock ports with blif_model for leaf cells",
  "SB mux in openfpga_arch.xml connects routing tracks from adjacent CHAN tracks with Fc fan-in",
  "openfpga pb_type graph XML encodes mode bits and interconnect between subblocks",
  "connection block CB maps logic block pins to routing tracks using mux tree in XML",
  "openfpga task netlist runs VPR to place and route the circuit for the rr_graph",
  "rr_graph rr_node types include INPUT OUTPUT IPIN OPIN CHANX CHANY in openfpga",
  "openfpga src/arch_util/arch_reader.cpp parses pb_type XML with pugi::xml_load_string",
  "C++ class openfpga::Arch extends vtr::Arch and exposes pb_type lookup helpers",
  "PowerBuilder in openfpga builds power graphs from transistor netlists of SPICE models",
  "openfpga mux_graph models mux trees as directed graphs with pass transistors and drivers",
  "SB fast sweep in openfpga trades W-sweep runtime against accuracy for large Fc",
  "openfpga proto export writes rr_graph.xml and pb_type.pb_type protobuf files",
  "Memory memory_block XML in openfpga ports has width write_port read_port and address inputs",
  "openfpga io_loopback and io_instantiate generate top-level testbench wrappers",
  "VPR place_qor and route_qor files feed openfpga statistics reports",
  "openfpga tileable routing architecture XML uses relative constraints for CHANX segments",
  "flexible E-tree in openfpga power analysis groups identical instances to speed up traversal",
  "openfpga C++ util string_utils and time_utils provide split_join and timers",
  "openfpga regression scripts run_arch_experiment loops XML variants through VPR"
)
$corpus | ForEach-Object -Parallel {
  $b = @{ input = $_; store = $true } | ConvertTo-Json -Compress
  $null = Invoke-RestMethod -Method Post "http://127.0.0.1:8090/v1/embeddings" -Headers @{ Authorization = "Bearer local" } -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300 -NoProxy
} -ThrottleLimit 4

$u0 = Counter "fuse_memory_upserts_total"; $s0 = Counter "fuse_memory_searches_total"
Write-Host "after load: upserts=$u0 searches=$s0"

Write-Host "`n== phase 2: query storm - 60 memory/search (concurrency 4) =="
$queries = @(
  "how are routing tracks connected in the switch block",
  "pb_type ports in openfpga architecture XML",
  "which C++ file parses architecture XML",
  "rr_node types list",
  "power analysis of mux trees",
  "connection block pin mapping",
  "VPR place and route output files",
  "memory block ports XML format",
  "protobuf export of architecture",
  "how to speed up SB sweep",
  "tileable routing XML constraints",
  "openfpga utility classes for strings",
  "regression script for arch experiments",
  "transistor netlist power builder",
  "top-level testbench generation"
)
$q = 1..60 | ForEach-Object { $queries[$_ % 15] + " variant $_" }
$found = $q | ForEach-Object -Parallel {
  $b = @{ query = $_; top_k = 3 } | ConvertTo-Json -Compress
  try {
    $r = Invoke-RestMethod -Method Post "http://127.0.0.1:8090/memory/search" -Headers @{ Authorization = "Bearer local" } -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300 -NoProxy
    if ($r.results.Count -gt 0) { 1 } else { 0 }
  } catch { 0 }
} -ThrottleLimit 4
Write-Host ("searches returned hits: " + (($found | Measure-Object -Sum).Sum) + "/60")

Write-Host "`n== phase 3: query-embeddings with store=false (20) =="
1..20 | ForEach-Object -Parallel {
  $b = @{ input = "temporary query embedding $_ not persisted"; store = $false } | ConvertTo-Json -Compress
  $null = Invoke-RestMethod -Method Post "http://127.0.0.1:8090/v1/embeddings" -Headers @{ Authorization = "Bearer local" } -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300 -NoProxy
} -ThrottleLimit 4

Write-Host "`n== phase 4: 4 RAG chats (each does retrieve + inject) =="
1..4 | ForEach-Object {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $b = @{ messages = @(@{ role = "user"; content = "Which C++ file parses openfpga architecture XML? One short answer." }); max_tokens = 120 } | ConvertTo-Json -Depth 5
  try {
    $r = Invoke-RestMethod -Method Post "$base/v1/chat/completions" -Headers $hdr -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($b)) -TimeoutSec 300 -NoProxy
    "chat ok {0:N0}s content='{1}'" -f $sw.Elapsed.TotalSeconds, ($r.choices[0].message.content -replace "`n", " ")
  } catch { "chat ERR $($_.Exception.Message)" }
}

$u1 = Counter "fuse_memory_upserts_total"; $s1 = Counter "fuse_memory_searches_total"; $q1 = Counter "fuse_embeddings_queries_total"
Write-Host ("`nRESULT: upserts +{0}, searches +{1}, query-embeds +{2}, ratio searches/upserts in session = {3:N1}" -f ($u1 - $u0), ($s1 - $s0), ($q1 - 1), (($s1 - $s0) / [Math]::Max(1, $u1 - $u0)))
