"""Offline in-memory smoke tests for the correlation-only checkpoint gate."""
import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from lab import paper_correlation_gate as gate


class ReadOnly:
    def __init__(self, blob):
        self.blob = blob

    def open(self, mode):
        if mode != "rb":
            raise AssertionError("input opened for writing")
        if self.blob is None:
            raise FileNotFoundError
        return io.BytesIO(self.blob)


def array_blob(x, y, lengths):
    blob = io.BytesIO()
    np.savez_compressed(blob, cbc=x, y=y, lengths=lengths)
    return blob.getvalue()


class GateTest(unittest.TestCase):
    def setUp(self):
        self.y = np.tile(np.arange(2), 20)
        self.x = np.tile(np.linspace(-0.5, 0.5, 210), (40, 1))
        self.x[:, :20] += self.y[:, None] * 0.3
        self.lengths = np.arange(150, 190, dtype=int)
        self.raw = array_blob(self.x, self.y, self.lengths)
        self.fp = {"checkpoint_sha256": gate.sha(self.raw)}
        self.path = ReadOnly(self.raw)

    def trusted(self, contents=None):
        return patch.dict(gate.config.HASHES, {"paper_40.npz": gate.sha(
            self.raw if contents is None else contents)})

    def create_manifest(self):
        five, loo, _ = gate.build_splits(self.y, self.fp)
        return {"schema_version": 1, **self.fp, "fivefold": five, "leave_one_out": loo}

    def split(self, manifest):
        payload = json.dumps(manifest).encode()
        return gate.build_splits(self.y, self.fp, ReadOnly(payload))

    def test_missing_checkpoint_cli_fails_closed(self):
        stdout = io.StringIO()
        with patch.object(gate.Path, "open", side_effect=FileNotFoundError), contextlib.redirect_stdout(stdout):
            status = gate.main(["--check-only", "--checkpoint", "/private/missing.npz"])
        self.assertEqual(status, 2)
        decoded = json.loads(stdout.getvalue())
        self.assertEqual(decoded["code"], "checkpoint_missing_or_unreadable")
        self.assertNotIn("/private/", stdout.getvalue())

    def test_checksum_verification_precedes_parsing(self):
        with self.assertRaisesRegex(gate.InvalidInput, "checksum_mismatch"):
            gate.checkpoint(ReadOnly(b"unverified bytes"))

    def test_malformed_checkpoint(self):
        malformed = b"PK\x03\x04not an NPZ"
        with self.trusted(malformed), self.assertRaisesRegex(gate.InvalidInput, "malformed_arrays"):
            gate.checkpoint(ReadOnly(malformed))

    def test_shape_and_finite_guards(self):
        for features in (self.x[:, :-1], np.full(self.x.shape, np.inf)):
            with self.subTest(shape=features.shape):
                raw = array_blob(features, self.y, self.lengths)
                with self.trusted(raw), self.assertRaisesRegex(gate.InvalidInput, "40_by_210"):
                    gate.checkpoint(ReadOnly(raw))

    def test_bad_labels_and_lengths(self):
        for y in (np.zeros(40), self.y + 0.25, self.y.reshape(10, 4)):
            with self.subTest(shape=y.shape):
                raw = array_blob(self.x, y, self.lengths)
                with self.trusted(raw), self.assertRaisesRegex(gate.InvalidInput, "label"):
                    gate.checkpoint(ReadOnly(raw))
        raw = array_blob(self.x, self.y, self.lengths / 2)
        with self.trusted(raw), self.assertRaisesRegex(gate.InvalidInput, "scan_lengths"):
            gate.checkpoint(ReadOnly(raw))

    def test_manifest_rejects_wrong_checkpoint_and_keys(self):
        manifest = self.create_manifest()
        manifest["checkpoint_sha256"] = "0" * 64
        with self.assertRaisesRegex(gate.InvalidInput, "row_identity_mismatch"):
            self.split(manifest)
        with self.assertRaisesRegex(gate.InvalidInput, "duplicate_key"):
            gate.build_splits(self.y, self.fp, ReadOnly(b'{"schema_version":1,"schema_version":1}'))

    def test_manifest_rejects_overlap_and_bad_coverage(self):
        manifest = self.create_manifest()
        bad = copy.deepcopy(manifest)
        bad["fivefold"][0][0]["train"][0] = bad["fivefold"][0][0]["test"][0]
        with self.assertRaisesRegex(gate.InvalidInput, "train_test_overlap"):
            self.split(bad)
        bad = copy.deepcopy(manifest)
        bad["fivefold"][0][0] = bad["fivefold"][0][1]
        with self.assertRaisesRegex(gate.InvalidInput, "coverage_not_once"):
            self.split(bad)
        bad = copy.deepcopy(manifest)
        bad["leave_one_out"][0]["test"][0] = 40
        with self.assertRaisesRegex(gate.InvalidInput, "invalid_or_duplicate"):
            self.split(bad)

    def test_manifest_checks_stratification_and_strict_integers(self):
        m = self.create_manifest()
        cases = np.flatnonzero(self.y == 1).tolist()[:8]
        m["fivefold"][0][0] = {"train": [i for i in range(40) if i not in cases], "test": cases}
        with self.assertRaisesRegex(gate.InvalidInput, "class_balance"):
            self.split(m)
        m = self.create_manifest()
        m["fivefold"][0][0]["test"][0] = True
        with self.assertRaisesRegex(gate.InvalidInput, "invalid_or_duplicate"):
            self.split(m)

    def test_supplied_train_order_kept_and_provenance_not_authenticated(self):
        manifest = self.create_manifest()
        _, _, initial = self.split(manifest)
        manifest["fivefold"][0][0]["train"].reverse()
        five, loo, revised = self.split(manifest)
        self.assertEqual(five[0][0]["train"], manifest["fivefold"][0][0]["train"])
        self.assertEqual(len(loo), 40)
        self.assertNotEqual(initial["ordered_split_sha256"], revised["ordered_split_sha256"])
        self.assertEqual(revised["matches_published_split_manifest"], "not_independently_authenticated")

    def test_normal_cli_preflight_and_repeated_fit(self):
        with self.trusted(), patch.object(gate.Path, "open", lambda *args: self.path.open("rb")):
            preflight = io.StringIO()
            with contextlib.redirect_stdout(preflight):
                self.assertEqual(gate.main(["--check-only"]), 0)
            self.assertEqual(json.loads(preflight.getvalue())["status"], "validated_no_fit")
            self.assertNotIn("metrics", json.loads(preflight.getvalue()))
            scores = io.StringIO()
            with contextlib.redirect_stdout(scores):
                self.assertEqual(gate.main([]), 0)
            first = json.loads(scores.getvalue())
            second = gate.audit(self.path)
        self.assertEqual(first, second)
        for mode in ("fivefold", "leave_one_out"):
            self.assertEqual(first["metrics"][mode]["test_appearances"], 40)
            self.assertEqual(first["metrics"][mode]["accuracy"], 1.0)
        self.assertFalse(first["validation"]["matches_published_split_manifest"])
        self.assertNotIn("predictions", scores.getvalue())
        self.assertNotIn('"train"', scores.getvalue())


if __name__ == "__main__":
    unittest.main()
