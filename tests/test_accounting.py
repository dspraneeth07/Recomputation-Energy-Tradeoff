"""Analytic accounting: signs, units and the counts of every policy."""
import pytest

from shared.memory_accounting import MLPSpec, RevSpec, crossover_ratio, delta, mlp_costs, rev_costs

LLC = 36 * 2 ** 20


def test_store_saves_input_hidden_and_activation_of_every_block():
    s = MLPSpec(256, 64, 8)
    c = mlp_costs(s, "store", LLC)
    assert c.saved_activation_bytes == 8 * 4 * 64 * (256 + 1024 + 1024)
    assert c.dropped_activation_bytes == 0


@pytest.mark.parametrize("policy, extra_forwards", [("block", 8), ("segment", 8), ("quadratic", 8 * 9 / 2)])
def test_recomputation_adds_whole_block_forwards(policy, extra_forwards):
    s = MLPSpec(128, 32, 8)
    d = delta(mlp_costs(s, policy, LLC), mlp_costs(s, "store", LLC))
    per_block_mm = 2 * (2 * 32 * 128 * 512)
    assert d["f_mm"] == pytest.approx(extra_forwards * per_block_mm)


def test_selective_adds_only_elementwise_work():
    s = MLPSpec(128, 32, 4)
    d = delta(mlp_costs(s, "selective", LLC), mlp_costs(s, "store", LLC))
    assert d["f_mm"] == 0
    assert d["f_ew"] == 4 * 32 * 512
    assert d["dropped_activation_bytes"] == 4 * 4 * 32 * 512


def test_crossover_ratio_is_bytes_per_flop_and_sign_rule_holds():
    s = MLPSpec(256, 1024, 8)
    d = delta(mlp_costs(s, "block", LLC), mlp_costs(s, "store", LLC))
    rho = crossover_ratio(d)
    assert rho == d["saved_traffic_bytes"] / d["flops"]
    a, b = 2e-10, 5e-10                     # J/FLOP, J/byte
    de = a * d["flops"] + b * (-d["saved_traffic_bytes"])
    assert (de < 0) == (rho > a / b)        # recompute cheaper exactly when S/dF exceeds rho* = a/b


def test_dram_estimate_only_beyond_last_level_cache():
    small, big = MLPSpec(256, 64, 8), MLPSpec(256, 1024, 8)
    assert mlp_costs(small, "store", LLC).b_dram == 0
    assert mlp_costs(big, "store", LLC).b_dram == 2 * mlp_costs(big, "store", LLC).saved_activation_bytes


def test_reconstruct_keeps_only_the_output():
    s = RevSpec(256, 64, 4)
    c = rev_costs(s, "reconstruct", LLC)
    assert c.saved_activation_bytes == 4 * 64 * 256
    assert c.dropped_activation_bytes > 0


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        mlp_costs(MLPSpec(8, 8, 2), "reconstruct", LLC)


def test_profiler_matmul_flops_match_analytic_counts():
    torch = pytest.importorskip("torch")
    from torch.profiler import ProfilerActivity, profile
    from reversecross.models import Trainer

    torch.set_num_threads(1)
    cases = [("mlp", MLPSpec(48, 16, 4), p, mlp_costs) for p in ("store", "selective", "block", "segment", "quadratic")]
    cases += [("rev", RevSpec(64, 32, 3), p, rev_costs) for p in ("store", "block", "reconstruct")]
    for family, s, policy, count in cases:
        t = Trainer(family, s, policy, 0)
        t.step()
        with profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
            t.step()
        prof_mm = sum(e.flops for e in prof.events() if e.flops and e.name in ("aten::mm", "aten::addmm"))
        assert prof_mm == pytest.approx(count(s, policy, LLC).f_mm, rel=1e-12), (family, policy)
