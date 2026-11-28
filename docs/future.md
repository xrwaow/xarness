# Future work

Deliberately left out of the backend/client split; hooks are in place.

- **REPL interface, v2**: the interrupt path has landed (a cell past its
  deadline gets SIGINT and keeps its namespace; only a cell that will not
  yield is killed and restarted) and so has durability: the namespace is
  pickled with `dill` under a per-variable and an aggregate cap, restored on
  resume, and copied before a prune (`TODO.md` §1.5). What is left is
  narrower: snapshots are taken at cell granularity only, so a *mount
  change* still starts an empty kernel — replaying one would need a cell
  log, which is deliberately not planned. A skills directory
  (importable Python helpers the model can add to and reuse across sessions)
  is deliberately not planned either: capability documentation lives in the
  system prompt and the tool schemas (`TODO.md` §1.2).
- **Nested `subagent()` in the context accounting**: `asyncio.gather()` of
  several `subagent()` calls inside one cell spawns children correctly, but
  their token spend is not folded onto the parent's `repl` row, because the
  nested path skips `Session._execute_call` (where `_report_usage` lives).

- **Web UI**: another pure client of the same API (`clientlib` is the
  reference). It needs a TCP listener on the host (the unix socket only is
  served today) plus Host/Origin checks and an auth token before that.
- **`notify_command`**: run a user command on turn completion (hook would
  live in `Session._run_turn`'s finally block).
- **Private snapshot store per repo**: a session in a git repo writes its
  checkpoint trees/blobs into *that repo's* object store, as objects no ref
  points at. Nothing in xarness can protect them: the user's own `git gc
  --prune=now` (or `git repack -ad`, or any aggressive prune) discards
  them, and a live session then loses `/diff` and `/undo` until it
  re-baselines. Phase two is to always snapshot into the private store
  (`_managed_store_dir`, today used only for gitless workspaces) with
  `GIT_WORK_TREE` at the repo, so the lifetimes are separate — that needs a
  per-session ref in that store (so a `git gc` there cannot drop a live
  session), an `xarness prune --older-than`, and a migration path for
  sessions whose checkpoints stay behind in the user's repo. Documented as
  current behavior in the README ("Where snapshots live").
- **Auth / Tailscale / TLS**: the API is protected by unix-socket
  permissions only.
