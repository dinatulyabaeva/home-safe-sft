import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trial_recovery import FILES, recover_trial


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.directory = self.run / "trials/b020_lr1e5"
        self.directory.mkdir(parents=True)
        self.signature = "e" * 64
        self.row = dict(trial=self.directory.name, beta=.2, learning_rate=1e-5, epochs=2,
                        train_pairs=10, dev_pairs=6, selected_epoch=1., step=3,
                        eval_accuracy=.5, eval_loss=.69, eval_margin=-.01)
        self.receipt = {"row": self.row, "signature": self.signature}
        for rel, key in FILES.items():
            dest = self.directory / rel
            dest.parent.mkdir(exist_ok=True)
            payload = f"fixture contents for {rel}".encode()
            dest.write_bytes(payload)
            self.receipt[key] = hashlib.sha256(payload).hexdigest()
        self.done = self.directory / "complete.json"
        self.done.write_text(json.dumps(self.receipt))
        self.weights = self.directory / "adapter/adapter_model.safetensors"
        self.backups = self.run / "trial_recovery_backups"

    def recover(self):
        return recover_trial(self.run, self.directory, self.signature)

    def test_valid_receipt_untouched(self):
        self.assertEqual(self.recover(), self.receipt)
        self.assertFalse(self.backups.exists())

    def test_restore_final_weights_nested_config_and_backup_history(self):
        sources = {}
        for rel, folder in zip(FILES, ("dpo_adapter", "trials/other/adapter/default", "elsewhere")):
            target = self.directory / rel
            source = self.run / folder / target.name
            source.parent.mkdir(parents=True)
            target.rename(source)
            sources[target] = source
        self.weights.write_bytes(b"invalid truncated weights")
        self.assertEqual(self.recover(), self.receipt)
        for dest, source in sources.items():
            self.assertEqual(dest.read_bytes(), source.read_bytes())
        self.assertEqual(self.recover(), self.receipt)
        self.assertFalse(self.backups.exists())

    def test_unverifiable_missing_weights_archive_once_preserving_everything(self):
        self.weights.unlink()
        wrong = self.run / "dpo_adapter" / self.weights.name
        wrong.parent.mkdir()
        wrong.write_bytes(b"selected adapter was the first trial")
        self.assertIsNone(self.recover())
        archive, = self.backups.iterdir()
        self.assertEqual(json.loads((archive / "complete.json").read_text()), self.receipt)
        self.assertTrue((archive / "history.jsonl").is_file())
        self.assertTrue((archive / "adapter/adapter_config.json").is_file())
        self.assertEqual(list(self.directory.iterdir()), [])
        self.assertIsNone(self.recover())
        self.assertEqual(list(self.backups.iterdir()), [archive])

    def test_partial_or_corrupt_receipt_preserved_before_retry(self):
        for half_finished in ("invalid-json", None):
            with self.subTest(half_finished=half_finished):
                self.done.write_text(half_finished or "partial")
                if half_finished is None:
                    self.done.unlink()
                (self.directory / "history.jsonl").write_text("old progress")
                self.assertIsNone(self.recover())
                self.assertEqual(list(self.directory.iterdir()), [])
        archives = list(self.backups.iterdir())
        self.assertEqual(len(archives), 2)
        self.assertTrue(all((d / "history.jsonl").read_text() == "old progress" for d in archives))

    def test_mismatched_signature_fails_even_with_missing_file(self):
        self.weights.unlink()
        self.signature = "a" * 64
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            self.recover()
        self.assertTrue(self.done.exists())
        self.assertFalse(self.backups.exists())

    def test_io_error_does_not_archive_or_retrain(self):
        with patch("trial_recovery._digest", side_effect=OSError("drive offline")):
            with self.assertRaisesRegex(OSError, "drive offline"):
                self.recover()
        self.assertTrue(self.weights.exists())
        self.assertFalse(self.backups.exists())


if __name__ == "__main__":
    unittest.main()
