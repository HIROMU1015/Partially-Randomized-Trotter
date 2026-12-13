"""A change in replay interpretation requires a deliberate answer version bump."""
import ast
import hashlib
import inspect
import textwrap

from trottertracks import rpe_method_optimizer as O
from trottertracks import rpe_q3_evaluation as E
from trottertracks import rpe_selector_replay_index as R
from trottertracks.rpe_optimizer_concurrent import DistributedExecutor as C


def interpretation_digest():
    # Skip comments and locations, so operational edits do not invalidate
    # every persisted index. This guard runs in tests only, never at startup.
    functions = (
        O.Executor.ingest, O.Executor.scope_unknown, O.Executor.route,
        O.Executor._allocation_job_dir, O.Executor.expected_for,
        O.Executor.prior_route_fields, O.Executor.same_route,
        O.job_outcome, O.load_json, O.frac, O._outcome_int,
        C._transfer_validation_key, C._replay_identity, C._replay_route_key,
        C._index_adopted_replay, C._index_replay_hit, C._audit_indexed_replay,
        C._resume_index_audit, C._numeric_replay_context, C._remember_replay, C._remembered_replay, R.encode_answer, R.decode_answer,
        E.within_roundoff, E.same_q3_bounds, E.request_policy, E.policy,
    )
    data = '\n'.join(ast.dump(ast.parse(textwrap.dedent(inspect.getsource(f)))) for f in functions)
    return hashlib.sha256(data.encode()).hexdigest()


# In-process route rebinding only. V1 disk fields, decode and audit are unchanged.
# Preserve previous version entries when intentionally changing interpretation.
KNOWN = {1: 'e8e2a477a2ddaacc6240fb9750dfd69e9924a7c19b26da08b65b110be613ac59'}


def test_selector_answer_version_tracks_interpretation():
    assert KNOWN.get(R.ANSWER_VERSION) == interpretation_digest(), (
        'Replay answer semantics changed: inspect the change and advance ANSWER_VERSION '
        'before reusing persisted results.')
