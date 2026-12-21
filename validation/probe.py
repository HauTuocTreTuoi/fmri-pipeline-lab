"""Test official ADHD download endpoints without exposing individual records."""
import json
import requests

endpoints = {
    "nilearn_metadata": "https://www.nitrc.org/frs/download.php/7781/adhd40_metadata.tgz",
    "original_bundle": "https://www.nitrc.org/fcon_1000/htdocs/indi/adhd200/sites/ADHD200_40sub_preprocessed.tgz",
}
for label, url in endpoints.items():
    try:
        with requests.get(url, stream=True, headers={"Range":"bytes=0-511"}, timeout=(15, 30)) as r:
            head = next(r.iter_content(chunk_size=512), b"")
            print("ENDPOINT", label, json.dumps(dict(status=r.status_code,
                content_type=r.headers.get("Content-Type"), length=r.headers.get("Content-Length"),
                gzip=head.startswith(b"\x1f\x8b"), html=b"<html" in head.lower() or b"<!doctype html" in head.lower(),
                host=requests.utils.urlparse(r.url).hostname)), flush=True)
    except requests.RequestException as e:
        print("ENDPOINT", label, type(e).__name__, flush=True)
