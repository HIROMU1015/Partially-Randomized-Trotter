"""Independent PBS report snapshots. No queue, executor or scientific work here.

Linux fork takes a copy-on-write snapshot of the completed wave without
serializing it in the controller. The child closes ALL inherited descriptors
(including the controller's ownership locks and SQLite/socket descriptors),
does only in-memory projection and file I/O, and exits with os._exit.
Only the owning controller can promote a wave to ROUND_RESULT; detached stop
snapshots are generation-specific and cannot overwrite a successor.
"""
import json
import os
from pathlib import Path
import shutil
import signal
import uuid

from trottertracks.rpe_saved_report import (resume_checkpoint, write_resume_checkpoint,
                                             write_methods_sidecar)


def method_state(results, *, previous=None, execution_holds=None, prior_holds=(), handoff=False):
    """Only resume/hold evidence, not the duplicated exact result arrays."""
    from trottertracks.rpe_method_optimizer import jsonable
    methods = {name: dict(row) for name, row in (previous or {}).items()}
    for name, row in results.items():
        state = dict(stop_reason=row.get('stop_reason'),
                     execution_holds=row.get('execution_holds', []))
        if handoff and state['stop_reason'] == 'USER_REQUESTED_STOP':
            # Automatic handoff is not a new operator STOP on Resume.
            state['handoff_stop_reason'] = state['stop_reason']
            old = (previous or {}).get(name, {}).get('stop_reason')
            state['stop_reason'] = old if old not in (None, 'USER_REQUESTED_STOP') else 'WORK_SLICE_YIELDED'
        for key in ('hchain_search_stop', 'prior_q3_holds', 'input_requests', 'unresolved'):
            if key in row:
                state[key] = list(row[key]) if key == 'prior_q3_holds' else row[key]
        technical = row.get('scaled_shots', {}).get('technical_recovery')
        if technical:
            state['scaled_shots'] = dict(technical_recovery=technical)
        # Keep unresolved identifiers and ownership details, not the
        # evaluated allocations or giant MSE bounds.
        unresolved = []
        for group in row.get('by_configuration') or ():
            holds = [{k: alloc[k] for k in ('status', 'reason', 'job', 'vector', 'N_X', 'N_Y',
                                           'recovery_job_id') if k in alloc}
                     for alloc in group.get('allocations', ())
                     if alloc.get('status') in ('TECHNICAL_HOLD', 'UNKNOWN')]
            if holds or group.get('unresolved_competitors'):
                unresolved.append(dict(configuration_id=group.get('configuration_id'),
                                       unresolved_competitors=group.get('unresolved_competitors', 0),
                                       allocations=holds))
        if unresolved:
            state['unresolved'] = unresolved
        methods[name] = state
    if execution_holds is not None:
        for name in methods.keys() | execution_holds.keys():
            methods.setdefault(name, dict(stop_reason='WAITING_FOR_INPUTS'))
            methods[name] = dict(methods[name], execution_holds=list(execution_holds.get(name, {}).values()))
    # Merge live prior holds without repeatedly copying or scanning the
    # existing list. These are small ownership records, not Q3 bound arrays.
    seen = {}
    def hold_key(hold):
        return json.dumps(jsonable(hold, hex_integers=True), sort_keys=True, separators=(',', ':'))
    for hold in prior_holds:
        name = hold['method']
        state = methods.setdefault(name, dict(stop_reason='WAITING_FOR_INPUTS', execution_holds=[]))
        if name not in seen:
            state['prior_q3_holds'] = list(state.get('prior_q3_holds', ()))
            seen[name] = {hold_key(row) for row in state['prior_q3_holds']}
        key = hold_key(hold)
        if key not in seen[name]:
            state['prior_q3_holds'].append(hold)
            seen[name].add(key)
    return jsonable(methods, hex_integers=True)


class AsyncReport:
    """One current wave writer; superseded optional writers are retired.

    Stop snapshots are not promoted, even after the old controller exits.
    A durable checkpoint describes pending work if the optional writer fails
    or the allocation ends. Full final reporting remains synchronous.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.root = self.path.parent / 'ROUND_REPORT_GENERATIONS'
        self.active = None
        self.retired = []

    def _start(self, generation, render):
        directory = self.root / generation
        directory.mkdir(parents=True, exist_ok=False)
        target = directory / self.path.name
        pid = os.fork()
        if pid == 0:
            try:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                # No inherited lock fd may keep the old session alive.
                for fd in os.listdir('/proc/self/fd'):
                    if int(fd) > 2:
                        try:
                            os.close(int(fd))
                        except OSError:
                            pass
                null = os.open(os.devnull, os.O_RDWR)
                for fd in (0, 1, 2):
                    os.dup2(null, fd)
                if null > 2:
                    os.close(null)
                os.nice(10)
                render(target)
                os._exit(0)
            except BaseException as error:
                try:
                    (directory / 'ERROR.txt').write_text(type(error).__name__ + ': ' + str(error)[:1000])
                finally:
                    os._exit(1)
        self.active = (generation, pid, directory)

    def submit(self, methods, render, *, stop=False, stop_kind=None, ledger_sequence=None):
        generation = uuid.uuid4().hex
        write_resume_checkpoint(self.path, generation, methods,
                                phase='STOPPED' if stop else 'INTERMEDIATE', pending=stop or render is not None, stop_kind=stop_kind,
                                ledger_sequence=ledger_sequence)
        if stop:
            # Drop older optional work, not scientific jobs. Never wait for a
            # serializer during drain. This child owns no session locks.
            self.cancel()
            if render is not None:
                try:
                    self._start(generation, render)
                except OSError as error:
                    self._start_failed(generation, error)
                self.active = None  # stop snapshot stays in its own generation
            return generation
        self.cancel()
        if render is not None:
            try:
                self._start(generation, render)
            except OSError as error:
                self._start_failed(generation, error)
        return generation

    def _start_failed(self, generation, error):
        # A full report is optional. The checkpoint remains authoritative.
        try:
            (self.root/generation/'ERROR.txt').write_text(str(error))
        except OSError:
            pass

    def poll(self):
        retired = []
        for pid, directory in self.retired:
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                done = True
            if done:
                shutil.rmtree(directory, ignore_errors=True)
            else:
                retired.append((pid, directory))
        self.retired = retired
        if self.active is not None:
            generation, pid, directory = self.active
            done, status = os.waitpid(pid, os.WNOHANG)
            if not done:
                return
            self.active = None
            checkpoint = resume_checkpoint(self.path)
            try:
                if (status == 0 and checkpoint is not None and
                        checkpoint['generation'] == generation and
                        checkpoint['phase'] == 'INTERMEDIATE'):
                    target = directory / self.path.name
                    os.replace(target, self.path)
                    stat = self.path.stat()
                    write_methods_sidecar(self.path, checkpoint['methods'], stat=stat)
                    write_resume_checkpoint(self.path, generation, checkpoint['methods'],
                                            phase='INTERMEDIATE', pending=False,
                                            ledger_sequence=checkpoint.get('ledger_sequence'))
                    summary = directory / 'SEARCH_MAP_SUMMARY.json'
                    if summary.is_file():
                        os.replace(summary, self.path.parent / summary.name)
            except OSError as error:
                self._start_failed(generation, error)
                raise
            else:
                if status == 0:
                    shutil.rmtree(directory, ignore_errors=True)
                # Keep a failed generation's small ERROR.txt for diagnosis.

    def cancel(self):
        if self.active is not None:
            _, pid, directory = self.active
            # Kill only the report child created by this instance, never a
            # PID read from disk. No join on the drain path.
            try:
                done, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                done = True
            if not done:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                self.retired.append((pid, directory))
            self.active = None
            # Do not wait for a writer or remove a multi-GB file in drain.
            # A following poll can remove a retired wave's own directory.
            if done:
                shutil.rmtree(directory, ignore_errors=True)
