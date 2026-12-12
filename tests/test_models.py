"""Gradient equivalence and reconstruction."""
import pytest

torch = pytest.importorskip("torch")

from reversecross.models import ReversibleNet, Trainer, gradients  # noqa: E402
from shared.memory_accounting import MLPSpec, RevSpec  # noqa: E402

torch.set_num_threads(1)


@pytest.mark.parametrize("policy", ["selective", "block", "segment", "quadratic"])
def test_recomputation_gradients_are_identical_to_store(policy):
    s = MLPSpec(32, 16, 5)
    ref = gradients(Trainer("mlp", s, "store", 3))
    got = gradients(Trainer("mlp", s, policy, 3))
    assert all(torch.equal(a, b) for a, b in zip(ref, got))


def test_reversible_checkpoint_gradients_identical_and_reconstruction_close():
    s = RevSpec(32, 16, 4)
    ref = gradients(Trainer("rev", s, "store", 1))
    blk = gradients(Trainer("rev", s, "block", 1))
    rec = gradients(Trainer("rev", s, "reconstruct", 1))
    assert all(torch.equal(a, b) for a, b in zip(ref, blk))
    scale = max(float(a.abs().max()) for a in ref)
    assert max(float((a - b).abs().max()) for a, b in zip(ref, rec)) <= 1e-5 * scale


def test_float64_reconstructs_more_accurately_than_float32():
    errs = {}
    for dt in (torch.float32, torch.float64):
        net = ReversibleNet(RevSpec(64, 32, 16), 0).to(dt)
        x = torch.randn(32, 64, generator=torch.Generator().manual_seed(0)).to(dt)
        with torch.no_grad():
            errs[dt] = float((net.reconstruct_input(net.trunk(x, "store")) - x).abs().max())
    assert errs[torch.float64] < errs[torch.float32]
    assert errs[torch.float32] < 1e-3


def test_training_with_reconstruction_tracks_store():
    s = RevSpec(32, 32, 3)
    a, b = Trainer("rev", s, "store", 0), Trainer("rev", s, "reconstruct", 0)
    for _ in range(5):
        a.step()
        b.step()
    assert abs(a.last_loss - b.last_loss) < 1e-4
