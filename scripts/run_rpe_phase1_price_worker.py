"""Single-artifact phase-one P4 transport for providers with native RTE events."""
import base64
import hashlib
import io
import json
import lzma
import os
from pathlib import Path
import sys


def pack_events(receipt):
    """Preserve every batch in order, without materializing a Python dict per occurrence."""
    events = receipt.get('events')
    if not events or isinstance(events, dict):
        return
    buffer = io.BytesIO()
    encoded = {}
    with lzma.LZMAFile(buffer, 'wb', preset=1) as stream:
        stream.write(b'[')
        for i, batch in enumerate(events):
            stream.write(b',[' if i else b'[')
            for j, event in enumerate(batch):
                key = id(event)
                if key not in encoded:
                    if len(encoded) >= 256:
                        encoded.clear()
                    item = event if isinstance(event, dict) else event.to_dict()
                    encoded[key] = json.dumps(item, allow_nan=False, separators=(',', ':')).encode()
                if j:
                    stream.write(b',')
                stream.write(encoded[key])
            stream.write(b']')
        stream.write(b']')
    data = buffer.getvalue()
    receipt['events'] = dict(inline_json_xz=base64.b64encode(data).decode('ascii'),
                             sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data))


def main(packet, provider, assets, view, output):
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                      NUMBA_NUM_THREADS='1', QISKIT_PARALLEL='FALSE', RAYON_NUM_THREADS='1')
    if hasattr(sys, 'set_int_max_str_digits'):
        sys.set_int_max_str_digits(0)
    from run_rpe_phase1_screen_worker import execute
    inputs = json.loads(packet.read_bytes())
    if inputs['action']['kind'] != 'PRICE':
        raise ValueError('Only phase-one P4 receipts use this transport')
    result = execute(inputs, provider, assets, view, output)
    for receipt in result['receipts']:
        pack_events(receipt)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'DECISION_RESULT.json').open('w') as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
