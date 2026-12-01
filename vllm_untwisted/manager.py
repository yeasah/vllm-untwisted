"""Start a stored configuration, and keep what the start reported.

The join the project exists for. The supervisor knows how to run an engine and nothing
about where configurations come from; the store knows about configurations and nothing
about running them. Keeping them apart matters because the supervisor is the process
boundary and should not acquire a database.

What this adds is the recording. An engine start costs a whole process launch and cannot
be amortized, so anything it measured is worth keeping -- and a measurement is only worth
keeping if it says what it was taken on, which is why every run carries a fingerprint.
"""

from __future__ import annotations

from dataclasses import dataclass

from vllm_untwisted import fingerprint as fp
from vllm_untwisted.engine import EngineState, Supervisor, orphans
from vllm_untwisted.engine.state import EngineRecord
from vllm_untwisted.store import ConfigEntry, Store

#: A start that never became healthy.
FAILED = "failed"
#: Became healthy.
READY = "ready"
#: Became healthy and then the engine went away on its own.
DIED = "died"
#: Became healthy and was stopped deliberately.
STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class Started:
    entry: ConfigEntry
    record: EngineRecord
    run_id: str

    @property
    def ok(self) -> bool:
        return self.record.state is EngineState.READY


class Manager:
    def __init__(
        self,
        store: Store,
        supervisor: Supervisor | None = None,
        fingerprint: dict[str, str] | None = None,
        owner: str | None = None,
        reap_orphans: bool = True,
    ) -> None:
        self.store = store
        self.supervisor = supervisor or Supervisor()
        #: A fixed fingerprint, used verbatim in place of collecting one.
        self._fixed_fingerprint = fingerprint
        #: The box half, collected once: it does not change between starts, and shelling
        #: out to nvidia-smi on every launch would be noise. The software half is probed
        #: per start (see `start`).
        self.box = fp.box() if fingerprint is None else {}

        # Engines carry the store they belong to, so an engine left behind by a manager
        # that died can be recognised later without a record of it surviving anywhere.
        self.owner = owner or str(store.path)
        runtime = self.supervisor.runtime
        if getattr(runtime, "owner", None) is None:
            runtime.owner = self.owner

        # Reclaim before anything else. A previous manager that was killed rather than
        # stopped left its engine running and holding the GPU, and the next start would
        # otherwise fail in a way that reads as a memory regression.
        self.reclaimed_orphans = [] if not reap_orphans else [
            *orphans.reap(self.owner),
            *orphans.reap_recorded(store.sessions(), forget=store.forget_session)]

        # Every engine's session goes into the store as it is spawned, and comes out when
        # it is gone -- so a manager that dies in between leaves the next one a record.
        self._session = None
        self.supervisor.on_spawn = self._spawned

        self._run_id: str | None = None
        self._entry: ConfigEntry | None = None

    def _spawned(self, handle) -> None:
        self._session = handle.session
        if self._session is not None:
            self.store.record_session(self._session)

    def _forget_session(self) -> None:
        if self._session is not None:
            self.store.forget_session(self._session)
            self._session = None

    async def start(self, ref: str) -> Started:
        entry = self.store.get(ref)
        if entry is None:
            raise KeyError(f"no configuration {ref!r}")

        # Asked before the start, of the interpreter this config will launch under, and
        # every time: the forks are editable in development and move under a manager
        # that is still running, without their versions changing.
        fingerprint = self._fixed_fingerprint
        if fingerprint is None:
            fingerprint = self.box | await fp.software(entry.config.launcher)

        record = await self.supervisor.start(entry.config)
        failure = record.failure
        run_id = self.store.record_run(
            entry.id,
            outcome=READY if record.state is EngineState.READY else FAILED,
            # A snapshot: the scanner's dict keeps filling, and this is what was true
            # when the start resolved.
            facts=dict(record.facts),
            fingerprint=fingerprint,
            failure_kind=None if failure is None else str(failure.kind),
            failure_summary=None if failure is None else failure.summary,
            startup_seconds=record.startup_seconds,
            compile_state=self.supervisor.compile_state,
        )
        self._run_id, self._entry = run_id, entry
        if record.state is not EngineState.READY:
            self._forget_session()  # a failed start is reaped before it returns
        return Started(entry=entry, record=record, run_id=run_id)

    async def stop(self) -> None:
        """Stop the engine and settle the run's outcome.

        A start that succeeded and an engine that later died are one run: recording the
        death as a second run would double-count every start and make "has this ever
        worked" wrong.
        """
        state_before = self.supervisor.state
        record = self.supervisor.record
        failure = record.failure if record else None
        served = record is not None and record.ready_at is not None
        await self.supervisor.stop()

        if self._run_id is not None:
            if state_before is EngineState.READY:
                self.store.close_run(self._run_id, outcome=STOPPED)
            elif state_before is EngineState.FAILED and failure is not None and served:
                # Only for an engine that served and then died. A start that never came
                # up already recorded why, and is not a death.
                self.store.close_run(
                    self._run_id, outcome=DIED, failure_kind=str(failure.kind),
                    failure_summary=failure.summary)
        self._run_id, self._entry = None, None
        self._forget_session()

    @property
    def running(self) -> ConfigEntry | None:
        return self._entry if self.supervisor.state is EngineState.READY else None
