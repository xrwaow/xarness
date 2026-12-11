"""Per-workspace change tracking: the state every agent in a repo shares.

A session is an agent; a workspace is a repo root. Any number of agents can
work in one workspace — they share one container and one filesystem — so the
tracked state is per workspace, not per session:

  - ``baseline_tree``: the tree /diff measures against, moved by accept
  - ``head_tree``: the last state a turn ended on, and the incremental base
    the next snapshot is built on
  - ``auto``: the collapsed ignored-path listing as of the baseline
  - ``oversized``: paths over the size limit, which never enter a tree
  - ``binary``: content-detected binaries (path -> size, mtime_ns), which
    never enter a tree either and are not re-probed while unchanged

The trees are columns of the row; the exclusion sets are rows of
``workspace_excludes``, synced only when they change (the binary set is a
stat cache with one row per binary file, not a JSON blob rewritten per
snapshot).

The same row carries the workspace's own choices: its ``refs`` (``/refs``)
and ``settings`` (servers kept on only here).

It also owns the one persistent snapshot index and the lock that serializes
snapshots, accept, reject and undo (a second ``git add`` on the same index
would fail on ``index.lock``).

Rows live in the session store's sqlite database (schema and connection in
:mod:`xarness.session_store`). A ``--no-session`` run keeps its state in
memory and never opens the database; if a saved session later joins it,
persistence switches on and state + events are flushed in one transaction.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sqlite3
from bisect import bisect_left
from collections.abc import Awaitable, Callable, Collection, Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .gitwork import TurnCheckpoint
    from .sandbox import SandboxConfig

from . import gitwork, session_store
from .errors import SessionError
from .protocol.views import (
    DiffFileInfo,
    DiffGroup,
    DiffInfo,
    DiffScope,
    WorkspaceRebaselineResult,
)
from .util import utcnow_iso

# Tools whose successful call is recorded as a workspace event.
_EXPLICIT_WRITES = frozenset({"edit_file", "write_file"})


@dataclass(slots=True)
class Event:
    """One recorded tool call: what it changed, and for which turn.

    ``auto`` are the collapsed ignored paths the call created; ``changed`` the
    tracked paths it changed for the calls known only from a before/after
    snapshot (``run_bash``). There is intentionally no timestamp and no stored
    label — labels are derived per viewer, and :attr:`paths` is the one answer
    to "which paths did this touch".

    ``writes`` is the provenance behind per-agent attribution: for an explicit
    ``write_file``/``edit_file``, ``(path, before blob sha, after blob sha)``
    per path (``None`` where it did not exist). Content-addressed, so the
    delta between the shas is that call's own patch — the baseline→worktree
    diff would credit it with earlier agents' hunks in the same file. A
    ``run_bash`` event records none: its changes are never one agent's."""

    session: str
    tool: str
    turn: str | None
    changed: tuple[str, ...]
    auto: tuple[str, ...]
    writes: tuple[tuple[str, str | None, str | None], ...] = ()

    @property
    def paths(self) -> tuple[str, ...]:
        """Every path the call touched. A write's own provenance names its
        path, so ``changed`` stays empty for it: one fact, one field."""
        return tuple(path for path, _, _ in self.writes) or self.changed


@dataclass
class WorkspaceState:
    """The tracked state of one repo root, shared by every agent in it."""

    root: Path
    git_dir: Path
    external: bool = False
    # False for a --no-session run: nothing is read from or written to the
    # database.
    persist: bool = True
    baseline_tree: str = ""
    head_tree: str = ""
    auto: tuple[str, ...] = ()
    oversized: tuple[str, ...] = ()
    # Content-detected binaries: path -> (size, mtime_ns), a stat cache so an
    # unchanged binary is never probed again. Persisted with the rest of the
    # workspace state (an excluded binary stays untracked forever).
    binary: dict[str, tuple[int, int]] = field(default_factory=dict)
    # Append-only per-workspace event log (pending until accept/reject).
    events: list[Event] = field(default_factory=list)
    # One lock per workspace: snapshots, accept, reject and undo must never
    # run ``git add -A`` on the same index file at once.
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    @property
    def index_path(self) -> Path:
        return gitwork.index_path(self.root)

    def git_env(self) -> dict[str, str]:
        """Env for a git subprocess: external mode addresses the store via
        GIT_DIR/GIT_WORK_TREE; otherwise cwd picks up the worktree's .git."""
        return gitwork.git_env(self.root, self.git_dir, self.external)

    # -- snapshots ------------------------------------------------------

    async def refresh(self) -> str:
        """Observe the worktree now and make that the head tree."""
        async with self.lock:
            self.head_tree = await self.observe(locked=True)
            self.save()
            return self.head_tree

    async def observe(self, *, locked: bool = False) -> str:
        """Snapshot the worktree now without moving the head tree. /diff is
        always computed against the live worktree, not the head.

        A changed file that has grown past the size limit is dropped from the
        snapshot AND added to the exclusion set, or the next ``git add -A``
        would re-hash the same huge blob every time.

        ``locked=True`` is for a caller that already holds :attr:`lock`
        (``asyncio.Lock`` is not reentrant); everyone else lets this method
        take it."""
        if not locked:
            async with self.lock:
                return await self.observe(locked=True)
        grown: list[str] = []
        tree = await gitwork.snapshot_tree(
            self.root, exclude=self.oversized, env_base=self.git_env(),
            index=self.index_path, oversized_out=grown,
            binary_cache=self.binary,
        )
        if grown:
            known = set(self.oversized)
            self.oversized = (*self.oversized,
                              *(p for p in grown if p not in known))
        return tree

    async def ignored(self) -> tuple[str, ...]:
        """The workspace's ignored paths right now, collapsed per directory:
        git's pattern rules plus the binaries content sniffing found."""
        listing = await gitwork.ignored_listing(self.root, self.git_env())
        return _collapse_ignored((*listing, *self.binary))

    # -- event log ------------------------------------------------------

    def record(
        self, *, session: str, tool: str, turn: str | None,
        auto: tuple[str, ...], paths: tuple[str, ...] = (),
        writes: tuple[tuple[str, str | None, str | None], ...] = (),
    ) -> None:
        """Append one event (a no-op row for an unchanged call).

        ``paths`` are the paths the call touched; when ``writes`` carries
        provenance it already names them, so they are not stored twice (a
        write that changed nothing has none and keeps its path here)."""
        if not (paths or auto or writes):
            return
        if writes:
            paths = ()
        event = Event(
            session=session, tool=tool, turn=turn,
            changed=paths, auto=auto, writes=writes,
        )
        if self.persist:
            with session_store.connection() as db:
                _write_event(db, self.root, event)
        self.events.append(event)

    async def observe_tool_call(
        self,
        *,
        session: str,
        turn: str | None,
        tool: str,
        arguments_json: str,
        workspace: Path,
        sandbox: SandboxConfig | None = None,
    ) -> Callable[[], Awaitable[None]] | None:
        """Capture the "before" state for a mutating tool call and return an
        async recorder to invoke once the tool finishes.

        Returns None for read-only tools or targets outside this repo."""
        if tool in _EXPLICIT_WRITES:
            target = _write_target(self.root, workspace, sandbox, arguments_json)
            if target is None:
                return None
            return partial(self._record_write, session, turn, tool, *target)
        if tool != "run_bash":
            return None
        before = await self.observe()
        ignored_before = await self.ignored()
        return partial(self._record_bash, session, turn, tool, before, ignored_before)

    async def _record_write(
        self, session: str, turn: str | None, tool: str,
        path: str, before: bytes | None,
    ) -> None:
        """Log one explicit write with the blob shas of its own delta.

        Runs under the workspace lock so an event lands entirely before or
        entirely after an ``/accept`` or ``/reject``."""
        async with self.lock:
            try:
                after: bytes | None = (self.root / path).read_bytes()
            except OSError:
                after = None
            try:
                writes = () if before == after else ((
                    path,
                    None if before is None else await gitwork.write_blob(self, before),
                    None if after is None else await gitwork.write_blob(self, after),
                ),)
            except gitwork.GitWorktreeError:
                writes = ()
            self.record(
                session=session, tool=tool, turn=turn,
                paths=(path,), auto=(), writes=writes,
            )

    async def _record_bash(
        self, session: str, turn: str | None, tool: str,
        before: str, ignored_before: tuple[str, ...],
    ) -> None:
        """Log what one shell command changed from the snapshots around it."""
        async with self.lock:
            try:
                after = await self.observe(locked=True)
                ignored_after = await self.ignored()
            except gitwork.GitWorktreeError:
                return
            files = await gitwork.tree_diff_stat(self, before, after)
            self.record(
                session=session, tool=tool, turn=turn,
                paths=tuple(f.path for f in files),
                auto=tuple(sorted(set(ignored_after) - set(ignored_before))),
            )

    def _sync_events(self) -> None:
        """Re-read the persisted log before using it: it belongs to the
        workspace, not to this process, so a second window (or a ``xarness
        -p`` run) appends to the same table and a stale copy would report an
        older author's delta. A ``--no-session`` run has no table to read."""
        if not self.persist:
            return
        events = _read_events(self.root)
        if events is None:
            return
        self.events = events

    def clear_events(self) -> None:
        """Accept/reject acknowledged every pending event."""
        self.events = []
        if self.persist:
            with session_store.connection() as db:
                _delete_events(db, self.root)

    def drop_events(self, session: str, turns: set[str]) -> None:
        """Forget one session's events for the turns an undo removed."""
        kept = [
            event for event in self.events
            if not (event.session == session and event.turn in turns)
        ]
        if len(kept) == len(self.events):
            return
        self.events = kept
        if self.persist:
            with session_store.connection() as db:
                _delete_events(db, self.root, session=session, turns=turns)

    # -- diff, labelled per viewer --------------------------------------

    def provenance(
        self,
    ) -> tuple[
        dict[str, dict[str, tuple[str | None, str | None]]],
        dict[str, str],
    ]:
        """``path -> {session: (before sha, after sha)}``, in event order, and
        ``path -> the session that wrote it last``.

        Each session's entry spans its own writes to the path — the blob it
        found before its first write and the blob it left after its last — so
        its diff is that session's delta. A session that writes twice with
        another agent in between absorbs the interleaved change."""
        chains: dict[str, dict[str, tuple[str | None, str | None]]] = {}
        last_writer: dict[str, str] = {}
        for event in self.events:
            for path, before, after in event.writes:
                by_session = chains.setdefault(path, {})
                first = by_session.get(event.session)
                by_session[event.session] = (
                    first[0] if first is not None else before, after,
                )
                last_writer[path] = event.session
        return chains, last_writer

    def _event_index(
        self,
    ) -> tuple[dict[str, list[str]], set[str], set[str]]:
        """Partition pending events into (explicit writers per path, bash paths,
        event-created auto groups)."""
        explicit: dict[str, list[str]] = {}
        bash: set[str] = set()
        event_auto: set[str] = set()
        for event in self.events:
            event_auto.update(event.auto)
            if event.tool in _EXPLICIT_WRITES:
                for written in event.paths:
                    names = explicit.setdefault(written, [])
                    if event.session not in names:
                        names.append(event.session)
            else:
                bash.update(event.paths)
        return explicit, bash, event_auto

    async def _ignored_groups(
        self,
        current_ignored: tuple[str, ...],
        explicit: dict[str, list[str]],
        event_auto: set[str],
        viewer_names: tuple[str, ...],
    ) -> list[DiffGroup]:
        """Pending ignored-path directory groups not already in ``self.auto``."""
        fresh = [group for group in current_ignored if group not in set(self.auto)]
        if not fresh:
            return []
        uncollapsed = await gitwork.ignored_listing(
            self.root, self.git_env(), collapsed=False,
        )
        buckets: dict[str, list[str]] = {}
        for candidate in uncollapsed:
            buckets.setdefault(candidate.split("/", 1)[0], []).append(candidate)
        groups: list[DiffGroup] = []
        for group in fresh:
            under = [
                p for p in buckets.get(group.split("/", 1)[0], ())
                if p == group or p.startswith(group + "/")
            ]
            editors = [explicit[p] for p in under if p in explicit]
            if editors:
                kind = (
                    "mine" if any(n in e for e in editors for n in viewer_names)
                    else "agent"
                )
            else:
                kind = "auto" if group in event_auto else "drift"
            prefix = group + "/" if (self.root / group).is_dir() else group
            groups.append(DiffGroup(prefix=prefix, files=max(len(under), 1), kind=kind))
        return groups

    async def diff(
        self,
        viewer: str | Collection[str] | None = None,
        current: str | None = None,
        path: str | None = None,
        scope: DiffScope = "all",
    ) -> DiffInfo:
        """Every pending change since the baseline, labelled for ``viewer``.

        ``scope`` picks the granularity for shared files: ``"all"`` is one row
        per path counting its whole pending change; ``"mine"`` is one row per
        author. With ``path``, only that path's rows are built and no groups
        are listed."""
        current = current or await self.observe()
        self._sync_events()
        stat = await gitwork.tree_diff_stat(self, self.baseline_tree, current)
        explicit, bash, event_auto = self._event_index()
        chains, last_writer = self.provenance()
        viewer_names = (
            () if viewer is None else
            (viewer,) if isinstance(viewer, str) else tuple(viewer)
        )

        def is_mine(editors: Collection[str]) -> bool:
            return any(name in editors for name in viewer_names)

        def kind_of(editors: Collection[str] | None, bash_touched: bool) -> str:
            if editors:
                return "mine" if is_mine(editors) else "agent"
            return "agent" if bash_touched else "drift"

        async def path_rows(
            p: str, is_new: bool, pending: tuple[int, int] | None,
        ) -> list[DiffFileInfo]:
            by_session = chains.get(p)
            if by_session:
                names = tuple(by_session)
                if scope == "all":
                    adds, dels = pending or await gitwork.blob_diff_stat(
                        self, p, *_whole_span(by_session),
                    )
                    return [DiffFileInfo(
                        path=p, additions=adds, deletions=dels, is_new=is_new,
                        kind=kind_of((last_writer[p],), p in bash),
                        authors=names,
                    )]
                return [
                    DiffFileInfo(
                        path=p, additions=adds, deletions=dels,
                        is_new=before is None,
                        kind="mine" if is_mine((name,)) else "agent",
                        author=name, authors=names,
                    )
                    for name, (before, after), (adds, dels) in zip(
                        names,
                        (by_session[n] for n in names),
                        await asyncio.gather(*(
                            gitwork.blob_diff_stat(self, p, *by_session[n])
                            for n in names
                        )),
                    )
                ]
            editors = explicit.get(p)
            adds, dels = pending or (0, 0)
            return [DiffFileInfo(
                path=p, additions=adds, deletions=dels, is_new=is_new,
                kind=kind_of(editors, p in bash), authors=tuple(editors or ()),
            )]

        built = await asyncio.gather(*(
            path_rows(f.path, f.is_new, (f.additions, f.deletions))
            for f in stat if path is None or f.path == path
        ))
        files = [row for rows in built for row in rows]
        current_ignored = await self.ignored()
        tracked = {f.path for f in files}
        for candidate in explicit:
            if candidate not in tracked and (path is None or candidate == path) \
                    and _is_ignored(candidate, current_ignored):
                files.extend(await path_rows(candidate, True, None))
        groups = (
            await self._ignored_groups(
                current_ignored, explicit, event_auto, viewer_names,
            )
            if path is None else []
        )
        return DiffInfo(files=files, groups=groups)

    async def diff_info(
        self, viewer: str | Collection[str] | None = None, *,
        path: str | None = None, author: str | None = None,
        scope: DiffScope = "all",
    ) -> DiffInfo:
        """The /diff payload: this snapshot buys both the rows and, for a
        row click-through, that row's unified diff text.

        ``viewer`` is the session (or session family) whose own writes read
        ``mine``; None labels every row for an anonymous viewer — a draft
        chat has written nothing."""
        current = await self.observe()
        info = await self.diff(viewer, current=current, path=path, scope=scope)
        if path is not None:
            info.text = await self.file_diff(
                path, current=current, author=author,
            )
        info.tracking = True
        return info

    async def file_diff(
        self,
        path: str,
        current: str | None = None,
        author: str | None = None,
    ) -> str:
        """One file's unified diff: the patch one row counts.

        ``author`` names the session whose own delta the row shows (the blob
        pair of its first-to-last write), so a shared file never displays an
        earlier agent's lines as this one's. None means the path's whole
        pending change; an ignored path has no baseline copy, so it reads as
        added."""
        self._sync_events()
        by_session = self.provenance()[0].get(path) or {}
        span = by_session.get(author) if author is not None else None
        if span is not None:
            return await gitwork.blob_diff_text(self, path, *span)
        if _is_ignored(path.rstrip("/"), await self.ignored()):
            if by_session and author is None:
                # An ignored path has no baseline copy, so its whole pending
                # change is the log's own span (what its combined row counts)
                # rather than "everything, added from nothing".
                return await gitwork.blob_diff_text(
                    self, path, *_whole_span(by_session),
                )
            return await gitwork.ignored_diff(self, path)
        return await gitwork.git_diff(self, path, current=current)

    # -- rebaselining ---------------------------------------------------

    async def accept(self) -> str:
        """Lock in the worktree as it stands: every pending change, drift
        included, becomes the new baseline. Returns the new baseline tree."""
        async with self.lock:
            current = await self.observe(locked=True)
            self.auto = await self.ignored()
            self.reset_to(current, current)
            self.clear_events()
            self.save()
            return current

    async def reject(self) -> tuple[str, ...]:
        """Discard every change since the baseline (drift included), remove
        the ignored groups events created, and reset. Returns the ignored
        files agents edited, which cannot be restored."""
        async with self.lock:
            self._sync_events()
            ignored = await self.ignored()
            unrestorable = sorted({
                path for event in self.events
                if event.tool in _EXPLICIT_WRITES
                for path in event.paths if _is_ignored(path, ignored)
            })
            current = await self.observe(locked=True)
            await gitwork.revert_to_tree(self, self.baseline_tree, current)
            known = set(self.auto)
            for group in sorted(
                {g for event in self.events for g in event.auto} - known
            ):
                target = self.root / group
                _remove_path(target)
                _prune_empty_parents(self.root, target)
            self.reset_to(self.baseline_tree, self.baseline_tree)
            self.clear_events()
            self.save()
            return tuple(unrestorable)

    async def undo(
        self, session: str, turns: list[tuple[str, TurnCheckpoint]],
    ) -> list[str]:
        """Path-scoped undo of one session's turns (newest first).

        A turn is reversed by merging its *own* change out of the live file:
        three-way merge with the turn's after state as the base, the worktree
        as ours and the turn's before state as theirs. A file another agent
        later edited elsewhere merges cleanly and keeps their hunks; only
        overlapping hunks (or a path the turn created/deleted, which has no
        content to merge into) conflict. Returns the conflicting paths, and
        touches nothing when any path conflicts."""
        async with self.lock:
            self._sync_events()
            # path -> ("bytes", content) | ("absent", None) | ("tree", sha).
            # A tree is the untouched-file fast path: restoring it through
            # git keeps the mode (the exec bit) without reading it back.
            desired: dict[str, tuple[str, Any]] = {}
            conflicts: list[str] = []
            for turn_id, turn in reversed(turns):
                paths = {
                    path for event in self.events
                    if event.session == session and event.turn == turn_id
                    for path in event.paths
                }
                for path in sorted(paths):
                    base = await _tree_content(self, turn.after_tree, path)
                    if path in desired:
                        kind, value = desired[path]
                        if kind == "absent":
                            current = None
                        elif kind == "tree":
                            current = await _tree_content(self, value, path)
                        else:
                            current = value
                    else:
                        current = _read_path(self.root, path)
                    before = await _tree_content(self, turn.before_tree, path)
                    if current == base:
                        # Untouched since the turn: reverse it whole.
                        desired[path] = (
                            ("absent", None) if before is None
                            else ("tree", turn.before_tree)
                        )
                        continue
                    if base is None or before is None or current is None:
                        # The turn created, deleted or would delete the whole
                        # path and it changed since: nothing to merge into.
                        conflicts.append(path)
                        continue
                    if (self.root / path).is_symlink():
                        # A later change to a link is never merged: writing
                        # through it would hit whatever it points at.
                        conflicts.append(path)
                        continue
                    merged = await gitwork.merge_texts(
                        self, base=base, ours=current, theirs=before,
                    )
                    if merged is None:
                        conflicts.append(path)
                    else:
                        desired[path] = ("bytes", merged)
            if conflicts:
                return sorted(set(conflicts))
            by_tree: dict[str, list[str]] = {}
            for path, (kind, value) in desired.items():
                if kind == "tree":
                    by_tree.setdefault(value, []).append(path)
                    continue
                target_path = self.root / path
                if kind == "bytes":
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_bytes(value)
                    continue
                _remove_path(target_path)
                _prune_empty_parents(self.root, target_path)
            for tree, paths in by_tree.items():
                await gitwork.restore_paths(self, tree, paths)
            self.drop_events(session, {turn_id for turn_id, _ in turns})
            return []

    def reset_to(self, baseline_tree: str, head_tree: str) -> None:
        """Rebaseline after accept/reject: set both trees. An accept moves
        the baseline, so checkpoints taken against the old one stop being
        revertible; a reject restores to the same baseline and keeps them."""
        self.baseline_tree = baseline_tree
        self.head_tree = head_tree

    # -- persistence ----------------------------------------------------

    def _flush(self, *, include_events: bool = False) -> None:
        with session_store.connection() as db:
            _write(db, self.root, baseline_tree=self.baseline_tree,
                   head_tree=self.head_tree)
            _sync_excludes(db, self.root, self.auto, self.oversized,
                           self.binary)
            if include_events:
                for event in self.events:
                    _write_event(db, self.root, event)

    def save(self) -> None:
        """Write this workspace's row: the trees as columns, and only the
        exclusion rows that changed."""
        if self.persist:
            self._flush()

    def enable_persistence(self) -> None:
        """A saved session joined a workspace a --no-session run created: turn
        persistence on and flush state + events in one transaction (never a
        row without its events)."""
        if self.persist:
            return
        self._flush(include_events=True)
        # Only once the row is there: a failed flush stays in-memory-only (and
        # is retried by the next saved session that joins this workspace).
        self.persist = True


def _whole_span(
    by_session: dict[str, tuple[str | None, str | None]],
) -> tuple[str | None, str | None]:
    """The (first before, last after) blob span across all authors of a path."""
    spans = tuple(by_session.values())
    return spans[0][0], spans[-1][1]


def _write_target(
    repo_root: Path, workspace: Path, sandbox: SandboxConfig | None,
    arguments_json: str,
) -> tuple[str, bytes | None] | None:
    """``(repo path, before bytes)`` of an edit_file/write_file target, read
    before the tool runs. None when the arguments do not name a file inside
    the repo."""
    try:
        args = json.loads(arguments_json)
    except (TypeError, ValueError):
        return None
    path = args.get("path") if isinstance(args, dict) else None
    if not isinstance(path, str) or not path:
        return None
    if sandbox is not None:
        rel_path, error = sandbox.normalize_tool_path(path, write=True)
        if error is None and rel_path is not None:
            path = rel_path
    try:
        rel = (workspace / path).resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return None
    try:
        return rel, (repo_root / rel).read_bytes()
    except OSError:
        return rel, None


async def rebaseline(
    state: WorkspaceState, *, accept: bool, viewer: str | None = None,
) -> WorkspaceRebaselineResult:
    """Lock in or discard a workspace's pending changes — the ONE
    implementation behind a session's /accept and /reject and a draft's
    workspace-level endpoints.

    ``viewer`` names the session issuing the command (it only changes the
    wording: the attribution breakdown is meaningless for a draft). Raises
    :class:`xarness.gitwork.GitWorktreeError`/``OSError`` on a failed
    snapshot; callers own the verb-specific error text."""
    summary = await state.diff(viewer)
    if accept:
        await state.accept()
        if not summary.files:
            return WorkspaceRebaselineResult(
                notice="accepted: no pending changes — baseline reset; /diff now "
                "measures from here"
            )
        detail = ""
        if viewer is not None:
            foreign = [row for row in summary.files if row.kind != "mine"]
            shared = [row for row in summary.files if len(row.authors) > 1]
            if foreign:
                detail = (
                    f"; {len(foreign)} of {len(summary.files)} pending "
                    "files weren't made by this agent"
                )
            if shared:
                detail += (
                    f"; {len(shared)} of the pending files were written by "
                    "more than one agent, so the totals count each author's "
                    "own delta"
                )
        adds, dels = summary.totals()
        notice = (
            f"accepted: {len(summary.files)} file(s) +{adds} -{dels} "
            f"locked in{detail}; /diff is reset"
        )
        if viewer is not None:
            notice += " and /undo can no longer revert them"
        return WorkspaceRebaselineResult(notice=notice)
    unrestorable = tuple(await state.reject())
    if not summary.files and not summary.groups:
        return WorkspaceRebaselineResult(notice="rejected: nothing to discard")
    drift = sum(1 for row in summary.files if row.kind == "drift")
    detail = f" (including {drift} drift file(s))" if drift else ""
    adds, dels = summary.totals()
    notice = (
        f"rejected: {len(summary.files)} file(s) "
        f"+{adds} -{dels} since the last accept were reverted{detail}"
    )
    if unrestorable:
        return WorkspaceRebaselineResult(
            notice=notice + (
                f"; {len(unrestorable)} ignored file(s) edited by agents "
                "were not restored: " + ", ".join(unrestorable[:5])
            ),
            level="warn",
        )
    return WorkspaceRebaselineResult(notice=notice)


def _parse_writes(
    raw: Any,
) -> tuple[tuple[str, str | None, str | None], ...]:
    """The ``(path, before, after)`` provenance of a persisted event.

    Rows written before provenance existed have none, and an unreadable row is
    dropped rather than turning every /diff into an error — its path still
    shows, counted as the whole file's pending diff."""
    writes = []
    for entry in raw if isinstance(raw, list) else ():
        if isinstance(entry, (list, tuple)) and len(entry) == 3:
            path, before, after = entry
            if isinstance(path, str) and path:
                writes.append((path, before or None, after or None))
    return tuple(writes)


def _collapse_ignored(paths: Iterable[str]) -> tuple[str, ...]:
    """Drop entries already covered by a parent entry. Walks each path's
    ancestors against the kept set: a sibling (``a/b!x``) can sort between a
    parent (``a/b``) and its child (``a/b/c``), so sorting is not enough."""
    kept: set[str] = set()
    out: list[str] = []
    for path in sorted(set(paths)):
        parts = path.split("/")
        if not any("/".join(parts[:i]) in kept for i in range(1, len(parts))):
            kept.add(path)
            out.append(path)
    return tuple(out)


def _write(
    db: sqlite3.Connection, root: Path, *,
    baseline_tree: str | None = None, head_tree: str | None = None,
    refs: str | None = None, settings: str | None = None,
) -> None:
    """Upsert one row's columns on ``db``. Trees, refs and settings share
    a row but are written independently, so none can clobber another."""
    # COALESCE keeps the column this call does not set (the INSERT's own
    # value only matters for the row it creates).
    db.execute(
        "INSERT INTO workspaces "
        "(root, baseline_tree, head_tree, refs, settings, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(root) DO UPDATE SET "
        "baseline_tree = COALESCE(?, baseline_tree), "
        "head_tree = COALESCE(?, head_tree), refs = COALESCE(?, refs), "
        "settings = COALESCE(?, settings), updated_at = excluded.updated_at",
        (str(root), baseline_tree or "", head_tree or "", refs or "",
         settings or "", utcnow_iso(),
         baseline_tree, head_tree, refs, settings),
    )


def _sync_excludes(
    db: sqlite3.Connection, root: Path, auto: Collection[str],
    oversized: Collection[str], binary: dict[str, tuple[int, int]],
) -> None:
    """Make ``workspace_excludes`` match the in-memory sets: insert or update
    only the rows that changed, delete only the ones that went away. The
    binary stat cache is one row per file here, not a blob rewritten on every
    snapshot."""
    desired = {(path, "auto"): (0, 0) for path in auto}
    desired.update({(path, "oversized"): (0, 0) for path in oversized})
    desired.update({(path, "binary"): key for path, key in binary.items()})
    stored = {(path, kind): (size, mtime) for path, kind, size, mtime in
              db.execute(
                  "SELECT path, kind, size, mtime_ns FROM workspace_excludes "
                  "WHERE root = ?", (str(root),),
              )}
    db.executemany(
        "INSERT INTO workspace_excludes (root, path, kind, size, mtime_ns) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT(root, path, kind) DO UPDATE SET "
        "size = excluded.size, mtime_ns = excluded.mtime_ns",
        [(str(root), path, kind, *values)
         for (path, kind), values in desired.items()
         if stored.get((path, kind)) != values],
    )
    db.executemany(
        "DELETE FROM workspace_excludes "
        "WHERE root = ? AND path = ? AND kind = ?",
        [(str(root), *key) for key in stored.keys() - desired.keys()],
    )


def _load_excludes(
    root: Path,
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[int, int]]]:
    """A workspace's exclusion sets from the table (empty when no row)."""
    with session_store.read_connection() as db:
        rows = [] if db is None else db.execute(
            "SELECT path, kind, size, mtime_ns FROM workspace_excludes "
            "WHERE root = ?", (str(root),),
        ).fetchall()
    return (
        tuple(sorted(path for path, kind, _, _ in rows if kind == "auto")),
        tuple(sorted(
            path for path, kind, _, _ in rows if kind == "oversized")),
        {path: (size, mtime) for path, kind, size, mtime in rows
         if kind == "binary"},
    )


async def _tree_content(
    store: gitwork.RepoStore, tree: str, path: str,
) -> bytes | None:
    """One path's bytes in a snapshot tree (None when absent there)."""
    entry = await gitwork.tree_entry(store, tree, path)
    if entry is None:
        return None
    return await gitwork.read_blob(store, entry[1])


def _read_path(root: Path, path: str) -> bytes | None:
    """One worktree path's bytes (None when it does not exist). A symlink
    reads as its target path, exactly what git stores as its blob, so undo's
    content comparison sees a link the way the tree does."""
    target = root / path
    try:
        if target.is_symlink():
            return os.readlink(target).encode()
        return target.read_bytes()
    except OSError:
        return None


def _is_ignored(path: str, listing: tuple[str, ...]) -> bool:
    """Whether ``path`` is covered by the collapsed ignored-path listing (a
    directory entry covers everything beneath it; a file inside a mixed
    directory appears verbatim).

    ``listing`` is sorted (see :func:`_collapse_ignored`), so each ancestor
    of ``path`` is one binary search instead of a linear scan per candidate."""
    if not listing:
        return False
    parts = path.split("/")
    for end in range(1, len(parts) + 1):
        prefix = "/".join(parts[:end])
        index = bisect_left(listing, prefix)
        if index < len(listing) and listing[index] == prefix:
            return True
    return False


def _row(root: Path) -> tuple[str, str, str, str] | None:
    """The (baseline_tree, head_tree, refs, settings) columns for ``root``,
    or None — also when there is no database yet, since reading must not
    create one."""
    try:
        with session_store.read_connection() as db:
            if db is None:
                return None
            return db.execute(
                "SELECT baseline_tree, head_tree, refs, settings "
                "FROM workspaces WHERE root = ?",
                (str(root),),
            ).fetchone()
    except sqlite3.Error:
        return None


def _read_events(root: Path) -> list[Event] | None:
    """The workspace's persisted event log, oldest first (None when the
    database cannot be read, so a transient failure never looks like an empty
    log). An unreadable row is dropped, not fatal: its path still shows,
    counted as the file's whole pending change."""
    try:
        with session_store.read_connection() as db:
            rows = [] if db is None else db.execute(
                "SELECT session, tool, turn, paths, auto, writes "
                "FROM workspace_events WHERE root = ? ORDER BY seq",
                (str(root),),
            ).fetchall()
    except sqlite3.Error:
        return None
    events = []
    for session, tool, turn, paths, auto, writes in rows:
        try:
            events.append(Event(
                session=session, tool=tool, turn=turn,
                changed=tuple(json.loads(paths)),
                auto=tuple(json.loads(auto)),
                writes=_parse_writes(json.loads(writes)),
            ))
        except (json.JSONDecodeError, TypeError):
            continue
    return events


def _write_event(db: sqlite3.Connection, root: Path, event: Event) -> None:
    """Append one event row. ``seq`` comes from the table, not from this
    process: two hosts would both claim ``seq=1`` and the primary key would
    let the second write replace the first."""
    db.execute(
        "INSERT INTO workspace_events "
        "(root, session, tool, turn, paths, auto, writes) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (str(root), event.session, event.tool, event.turn,
         json.dumps(list(event.changed), separators=(",", ":")),
         json.dumps(list(event.auto), separators=(",", ":")),
         json.dumps([list(write) for write in event.writes],
                    separators=(",", ":"))),
    )


def _delete_events(
    db: sqlite3.Connection, root: Path, *,
    session: str | None = None, turns: set[str] | None = None,
) -> None:
    """Clear a workspace's events, or one session's events for ``turns``.
    Session and turn are columns, so the match is plain SQL."""
    sql = "DELETE FROM workspace_events WHERE root = ?"
    params: list[Any] = [str(root)]
    if session is not None:
        keys = sorted(turns or ())
        sql += (
            f" AND session = ? AND turn IN ({', '.join('?' * len(keys))})"
        )
        params += [session, *keys]
    db.execute(sql, params)


def _remove_path(target: Path) -> None:
    """Delete a file or a whole directory, ignoring absence."""
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target, ignore_errors=True)
        return
    try:
        target.unlink()
    except OSError:
        pass


def _prune_empty_parents(root: Path, target: Path) -> None:
    """Drop the directories a deletion left empty, up to the workspace root."""
    for parent in target.parents:
        if parent == root or root not in parent.parents:
            break
        try:
            parent.rmdir()
        except OSError:
            break


async def open_workspace(
    root: Path, *, persist: bool = True, allow_init: bool = True,
) -> WorkspaceState | None:
    """Open the tracked state for ``root``'s repo (detecting, or when allowed
    initializing one). None when the directory cannot be tracked.

    An existing row is used as-is: the baseline belongs to the workspace, so
    reopening an agent must never re-baseline it (everything saved would look
    like drift and every turn checkpoint would lose its trees). A missing row
    (first run, or an upgrade) is created from a fresh snapshot."""
    root = Path(root).resolve()
    repo = await gitwork.detect_repo(root)
    if repo is None:
        if not allow_init:
            return None
        repo = await gitwork.init_external_repo(root)
    state = WorkspaceState(
        root=repo.root, git_dir=repo.git_common_dir,
        external=repo.external, persist=persist,
    )
    if persist:
        # Reads are side-effect free, so migrate before the first one.
        session_store.migrate()
    row = _row(state.root) if persist else None
    if persist:
        state._sync_events()
    if row is not None and row[0]:
        state.baseline_tree, state.head_tree = row[0], row[1] or row[0]
        state.auto, state.oversized, state.binary = _load_excludes(state.root)
        return state
    async with state.lock:
        # The first snapshot also discovers oversized/binary paths (its
        # one-pass scan over changed files); no separate tree walk.
        state.baseline_tree = state.head_tree = await state.observe(locked=True)
    state.auto = await state.ignored()
    state.save()
    return state


# ----------------------------------------------------------------------
# workspace refs (/refs): per workspace, in the same row as its state


def has_workspace_state(workspace: Path | str) -> bool:
    """Whether this directory's repo already has a tracked state row.

    A read-only probe: a workspace that was never tracked has no baseline,
    so a saved session of it has no pending diff to report. Asking for one
    (a listing hover, a status fetch) must not create tracking as a side
    effect — that is why the caller checks first."""
    try:
        return _row(Path(workspace).expanduser().resolve()) is not None
    except OSError:
        return False


def _read_json_col(workspace: Path | str, index: int, expected: type) -> Any:
    """Decode one JSON column (2=refs, 3=settings) from ``workspaces``."""
    row = _row(Path(workspace).expanduser().resolve())
    if row is None or not row[index]:
        return expected()
    try:
        value = json.loads(row[index])
    except json.JSONDecodeError:
        return expected()
    return value if isinstance(value, expected) else expected()


def load_workspace_refs(workspace: Path | str) -> list[str]:
    """Reference paths saved for this workspace (shared by its sessions)."""
    return [
        ref for ref in _read_json_col(workspace, 2, list)
        if isinstance(ref, str) and ref.strip()
    ]


def save_workspace_refs(workspace: Path | str, refs: list[str]) -> None:
    """Persist the workspace's refs (an empty list clears the column)."""
    specs = [ref for ref in refs if isinstance(ref, str) and ref.strip()]
    root = Path(workspace).expanduser().resolve()
    with session_store.connection() as db:
        _write(db, root, refs=json.dumps(specs))


# ----------------------------------------------------------------------
# workspace settings: MCP servers kept on only here ("on (workspace)")


def load_workspace_mcp_servers(workspace: Path | str) -> set[str]:
    """Servers whose global setting is off but which are on here."""
    servers = _read_json_col(workspace, 3, dict).get("mcp")
    return (
        {name for name in servers if isinstance(name, str) and name}
        if isinstance(servers, list) else set()
    )


def save_workspace_mcp_servers(
    workspace: Path | str, servers: Iterable[str],
) -> None:
    """Persist the servers kept on only here; an empty set clears the key."""
    names = sorted({name for name in servers if name})
    root = Path(workspace).expanduser().resolve()
    settings = _read_json_col(root, 3, dict)
    if names:
        settings["mcp"] = names
    else:
        settings.pop("mcp", None)
    with session_store.connection() as db:
        _write(db, root, settings=json.dumps(settings))


def change_workspace_ref(
    workspace: Path, raw: str, add: bool, *, save: bool = True,
) -> tuple[list[str], Path]:
    """Add/remove one workspace reference path — the ONE implementation, used
    by the session's /ref command and the host's workspace endpoint.

    Returns the canonical (saved) list and the resolved host path. With
    ``save=False`` the caller persists the returned list itself (the session
    tolerates a read-only data dir; the host does not). Raises
    :class:`SessionError` when the path does not exist (a typo must never
    mkdir a reference) or is not a known reference."""
    workspace = Path(workspace).expanduser().resolve()
    raw = raw.strip()
    if not raw:
        raise SessionError("references need a path")
    path = Path(raw).expanduser()
    host = (path if path.is_absolute() else workspace / path).resolve()
    specs = load_workspace_refs(workspace)
    if add:
        if not host.exists():
            raise SessionError(f"no such path: {raw}")
        if str(host) not in specs:
            specs.append(str(host))
    else:
        kept = [ref for ref in specs if Path(ref).expanduser().resolve() != host]
        if len(kept) == len(specs):
            raise SessionError(f"no such reference: {raw}")
        specs = kept
    if save:
        save_workspace_refs(workspace, specs)
    return specs, host
