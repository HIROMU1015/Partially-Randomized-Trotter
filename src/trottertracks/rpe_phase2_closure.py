"""Independent corrected/raw vector closure on the fixed H-chain operators."""
import math
import numpy as np

from .rpe_df_closure_screening import closure_observation
from .rpe_hchain_signal import raw_signal_normalizer
from .rpe_hchain_signal_primitives import signal_stages


def strict_vectors(raw, corrected, log_normalizer):
    if (raw.ndim!=1 or raw.shape!=corrected.shape or not np.isfinite(raw).all()
            or not np.isfinite(corrected).all() or not math.isfinite(log_normalizer) or log_normalizer<0):
        raise ValueError('Invalid independently propagated vectors')
    attenuation=math.exp(-log_normalizer)
    if attenuation==0:
        raise ValueError('Unrepresentable raw/corrected normalization for strict closure')
    residual=float(np.linalg.norm(raw-attenuation*corrected))
    return dict(raw_corrected_independent_propagation=True,
                numerical=dict(closure=residual),
                signal=dict(allowance_evidence=dict(raw_corrected_vector_closure=residual)),
                strict=closure_observation(residual))


def evaluate(state, cell, head_blocks, scalar, *, raw_expected, tolerance, taylor=None):
    deterministic=cell['method'] in ('FULL','B0I')
    if ((not deterministic and cell['method']!='PR')
            or (deterministic and cell['R_outer'] is not None)
            or cell['q']<=0 or not math.isfinite(tolerance) or tolerance<0):
        raise ValueError('Expected a fixed H-chain cell and signal tolerance')
    if not deterministic and taylor is None:
        from trotterlib.rte import finite_taylor_operator as taylor
    prefix,q,T=cell['prefix'],cell['q'],float(cell['T'])
    psi=np.asarray(state.state)
    corrected=np.eye(len(psi),dtype=complex)
    raw=corrected.copy()
    log_factor=0.
    for weight,count in signal_stages(state,cell):
        interval=T*weight/q
        forward,reverse=head_blocks(prefix,interval)
        if count is None:
            cpart=rpart=forward
        else:
            lam=state.lambdas[prefix]
            scaled=lam*(interval/count)
            polynomial=taylor(state.tail[prefix]/lam,scaled,cell['K'])
            norm=raw_signal_normalizer(scaled,cell['K'])
            cpart=np.linalg.matrix_power(polynomial,count)@forward
            rpart=np.linalg.matrix_power(polynomial/norm,count)@forward
            log_factor+=count*math.log(norm)
        raw=(reverse@rpart)@raw
        corrected=(reverse@cpart)@corrected
    phase=np.exp(-1j*T*scalar(cell))
    raw=phase*(np.linalg.matrix_power(raw,q)@psi)
    if deterministic:
        # PF normalization is one. Compare the saved matrix-power route with
        # sequential application to the same state.
        vector=psi.copy()
        for _ in range(q):
            vector=corrected@vector
        corrected=phase*vector
    else:
        corrected=phase*(np.linalg.matrix_power(corrected,q)@psi)
    result=strict_vectors(raw,corrected,q*log_factor)
    mean=complex(np.vdot(psi,raw))
    if abs(mean-raw_expected)>tolerance:
        raise ValueError('Strict closure raw mean differs from the fixed Q3 input')
    return dict(result,physical_id=cell['id'],raw=dict(real=mean.real,imag=mean.imag))
