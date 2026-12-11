import pytest

from src.train import vietocr_setup as vs


def base_config():
    return {
        "cnn": {"pretrained": True},
        "dataset": {"image_height": 32},
        "trainer": {"metrics": 100},
        "dataloader": {"num_workers": 3, "pin_memory": True},
    }


def settings():
    return {
        "name": "vintext",
        "data_root": "/data",
        "train_annotation": "train.txt",
        "batch_size": 32,
        "iters": 40,
        "print_every": 10,
        "valid_every": 80,
        "export": "e.pth",
        "checkpoint": "c.pth",
        "log": "t.log",
    }


def test_filter_keeps_only_encodable_labels(tmp_path):
    source = tmp_path / "in.txt"
    target = tmp_path / "out.txt"
    source.write_text("a.jpg\tCHỮ\nb.jpg\tA₫\nc.jpg\tLÀM,\nd.jpg\t€₫\n", encoding="utf-8")
    result = vs.filter_annotation(source, target, "ACHLMÀỮ,")
    assert result == {"kept": 2, "dropped": 2, "unknown_chars": 2}
    assert target.read_text(encoding="utf-8") == "a.jpg\tCHỮ\nc.jpg\tLÀM,\n"


def test_settings_are_windows_safe_and_keep_other_values():
    config = vs.apply_training_settings(base_config(), settings())
    assert config["device"] == "cpu"
    assert config["cnn"]["pretrained"] is False
    assert config["dataloader"] == {"num_workers": 0, "pin_memory": False}
    assert config["dataset"]["image_height"] == 32
    assert config["dataset"]["valid_annotation"] is None
    assert config["trainer"]["metrics"] == 100
    assert config["trainer"]["iters"] == 40


class FakeLmdb:
    def __init__(self):
        self.calls = []
        self.open = self._open

    def _open(self, path, **kwargs):
        self.calls.append((path, kwargs))
        return "env"


def test_lmdb_map_size_is_capped():
    module = FakeLmdb()
    vs.cap_lmdb_map_size(module)
    assert module.open("db", map_size=1099511627776) == "env"
    assert module.calls[0] == ("db", {"map_size": vs.LMDB_MAP_LIMIT})


def test_lmdb_readonly_open_is_unchanged():
    module = FakeLmdb()
    vs.cap_lmdb_map_size(module)
    module.open("db", readonly=True, lock=False)
    assert module.calls[0] == ("db", {"readonly": True, "lock": False})


def test_eta_hours():
    assert vs.eta_hours(2.0, 900, 2) == pytest.approx(1.0)


class FakeModelPart:
    def __init__(self, value=0):
        self.value = value

    def state_dict(self):
        return {"value": self.value}

    def load_state_dict(self, state):
        self.value = state["value"]


class FakeTrainer:
    """Follows the loop in VietOCR's Trainer.train: best_acc starts at 0 on every call."""

    def __init__(self, total, accuracies):
        self.model = FakeModelPart()
        self.optimizer = FakeModelPart()
        self.scheduler = FakeModelPart()
        self.iter = 0
        self.num_iters = total
        self.train_losses = []
        self.accuracies = accuracies
        self.saved = []

    def step(self, batch):
        self.scheduler.value += 1
        return 0.5

    def precision(self, sample=None):
        return self.accuracies[self.iter], 0.9

    def save_weights(self, filename):
        self.saved.append(self.iter)

    def train(self, stop_at=None):
        best = 0
        for _ in range(self.num_iters):
            self.iter += 1
            if self.iter == stop_at:
                raise KeyboardInterrupt
            self.step(None)
            if self.iter in self.accuracies:
                accuracy, _ = self.precision()
                if accuracy > best:
                    self.save_weights("w.pth")
                    best = accuracy


def memory_store():
    store = {}

    def save(state, path):
        store["state"] = state
        with open(path, "w", encoding="utf-8") as file:
            file.write("x")

    return save, lambda path: store["state"]


def test_resume_restores_schedule_and_runs_only_the_remaining_iterations(tmp_path):
    save, load = memory_store()
    path = tmp_path / "c.pth"
    first = FakeTrainer(10, {})
    hooks = vs.ResumeHooks(first, path, save, load, every=4)
    with pytest.raises(KeyboardInterrupt):
        first.train(stop_at=7)
    assert path.is_file()

    second = FakeTrainer(10, {})
    assert vs.ResumeHooks(second, path, save, load, every=4).resume()
    assert second.iter == 4
    assert second.num_iters == 6
    assert second.scheduler.value == 4
    second.train()
    assert second.iter == 10
    assert second.scheduler.value == 10
    assert hooks.every == 4


def test_resume_without_checkpoint_starts_fresh(tmp_path):
    save, load = memory_store()
    trainer = FakeTrainer(10, {})
    assert not vs.ResumeHooks(trainer, tmp_path / "none.pth", save, load).resume()
    assert trainer.iter == 0


def test_best_accuracy_survives_resume(tmp_path):
    save, load = memory_store()
    path = tmp_path / "c.pth"
    first = FakeTrainer(4, {2: 0.8})
    vs.ResumeHooks(first, path, save, load, every=4).step(None)
    hooks = vs.ResumeHooks(first, path, save, load, every=2)
    first.train()
    assert first.saved == [2]

    second = FakeTrainer(8, {6: 0.5, 8: 0.9})
    resumed = vs.ResumeHooks(second, path, save, load, every=100)
    assert resumed.resume()
    assert resumed.best == hooks.best == 0.8
    second.train()
    assert second.saved == [8]  # 0.5 beats the restarted best_acc but not the real best
