#!/usr/bin/env python3
"""Serve H-chain result summaries on loopback for a browser or SSH forwarding."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trottertracks.rpe_local0_search import write  # noqa: E402
from trottertracks.rpe_search_view import (  # noqa: E402
    RESULT, SUMMARY, project_search_view, read_report, report_revision,
)

PAGE = Path(__file__).with_name('rpe_search_map.html')
DETAIL_ROUTE = re.compile(r'/api/detail/([0-9]{1,6})/([0-9]{1,4})/([0-9])')
LOOPBACK_HOST = re.compile(r'(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?')


def snapshot(result, output):
    before = result.stat()
    view = project_search_view(result.parent, result, before, read_report(result))
    if view is None:
        raise ValueError('No saved H-chain scope')
    after = result.stat()
    if report_revision(after) != report_revision(before):
        raise ValueError('Result changed while reading. Retry from a stable snapshot.')
    write(output, view, compact=True)


def load_view(path, live_run):
    view = read_report(path)
    if live_run:
        changed = report_revision((live_run / RESULT).stat()) != view['revision']
        matches = view['run'] == live_run.name
        if not matches:
            # A normal RUN may have a logical identity different from its
            # storage directory. Check its small saved scope, not the result.
            applied = read_report(live_run/'APPLIED_SCOPE.json')
            scope = applied.get('applied', {}).get('requested', {}).get('hchain_scope') or {}
            matches = (view['run'] == applied.get('run_id') and view['system'] == scope.get('system'))
        if not matches or view['result_file'] != RESULT:
            raise ValueError('View does not match the selected run')
    else:
        changed = False
    return view, changed


def handler(sources, page):
    class SearchMapHandler(BaseHTTPRequestHandler):
        timeout = 5

        def send_bytes(self, status, content_type, body):
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200):
            self.send_bytes(status, 'application/json; charset=utf-8',
                            json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())

        def do_GET(self):
            if not LOOPBACK_HOST.fullmatch(self.headers.get('Host', '')):
                self.send_json({'error': 'Local connection required'}, 403)
                return
            url = urlsplit(self.path)
            if url.path == '/':
                self.send_bytes(200, 'text/html; charset=utf-8', page)
            elif url.path == '/api/summary':
                entries = []
                for index, (path, run) in enumerate(sources):
                    try:
                        view, changed = load_view(path, run)
                    except (OSError, TypeError, ValueError, KeyError):
                        entries.append(dict(run=run.name if run else path.stem, available=False))
                        continue
                    view.pop('details', None)
                    entries.append(dict(view, available=True, index=index, live=run is not None, stale=changed))
                self.send_json(entries)
            elif match := DETAIL_ROUTE.fullmatch(url.path):
                index, method, candidate = map(int, match.groups())
                try:
                    view, _ = load_view(*sources[index])
                    if url.query != 'revision=' + view['revision']:
                        self.send_json({'error': 'Result updated. Refresh the page.'}, 409)
                        return
                    detail = view['details'][method][candidate]
                except (IndexError, OSError, TypeError, ValueError, KeyError):
                    self.send_json({'error': 'Candidate unavailable'}, 404)
                else:
                    self.send_json(detail)
            else:
                self.send_json({'error': 'Page not found'}, 404)

    return SearchMapHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='append', default=[],
                        help='RomuTail run directory with a live search-map summary; repeat for multiple runs')
    parser.add_argument('--saved-summary', type=Path, action='append', default=[],
                        help='Previously exported view of a stopped or completed run')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--snapshot', type=Path, help='Export a view from a stopped run for one-time use')
    parser.add_argument('--output', type=Path, help='Snapshot output outside the original run directory')
    args = parser.parse_args()
    if args.snapshot:
        result = args.snapshot.resolve(strict=True)
        if args.run or args.saved_summary or not args.output or args.output.resolve().is_relative_to(result.parent):
            parser.error('--snapshot requires --output outside the run and is used on its own')
        snapshot(result, args.output.resolve())
        return
    if args.output or not (args.run or args.saved_summary):
        parser.error('Specify one or more --run or --saved-summary paths')
    runs = list(dict.fromkeys(path.resolve(strict=True) for path in args.run))
    if any(not run.is_dir() for run in runs):
        parser.error('--run must be a directory')
    saved = list(dict.fromkeys(path.resolve(strict=True) for path in args.saved_summary))
    sources = [(run / SUMMARY, run) for run in runs] + [(path, None) for path in saved]
    with HTTPServer(('127.0.0.1', args.port), handler(sources, PAGE.read_bytes())) as server:
        print(f'http://127.0.0.1:{server.server_port}/', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
