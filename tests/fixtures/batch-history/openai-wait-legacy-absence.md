# OpenAI Batch omitted-output replay

The protected `cc39d8c1dda5de0d84fefeca87f9a434689428a9` source tree
`eb5f24ff624843a3bbdd109b640b9701db5ab257` produced this cut offline with
CPython 3.11.18, OpenAI 3.42.1, httpx2 2.16.0, and the stock synthetic OpenAI
Batch service. Public `prepare_batch` and `submit_batch` created one
full-capture Responses member. The fixture omitted `output_file_id` from the
real terminal GET response during `poll_batch`. Ordinary `collect_batch`
recorded the legacy output absence and exhausted the empty error File. The
service ledger retained the original job, output File, and unread row.

The producer checkpointed and integrity-checked both SQLite databases. Its tar
contains 39 regular files under `store/` or at `service.sqlite`. Original
inputs, executor locks, and SQLite sidecars are outside the cut. The fixture is
the exact producer tar encoded as gzip with zero mtime and no stored filename,
then base64. The companion JSON pins the source and lock, producer proof, gzip,
uncompressed tar, member inventory, original row file, and legacy evidence.
[Provenance and SHA-256 digests](openai-wait-legacy-absence.json).

The sealed input and output paths are single components `responses.jsonl` and
`store`. The manifest retains `/case/responses.jsonl` as the producer's original
location. Replay extracts into a disposable directory. The original POSIX path
must be absent where native and is treated as foreign on Windows.
Public `collect_batch(wait=True, use_frozen_snapshot=True)` opens
the sealed specification from the restored store. The stock synthetic service
returns its original File on the terminal GET. The test verifies one import
through a fresh zero-request wait before appending the contradictory absence.
The frozen fixture stays unchanged during replay.
