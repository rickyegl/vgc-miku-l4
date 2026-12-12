"""LR and entropy schedules that start where a run resumes."""
import math

from vgc_ai.ppo_league import PPOConfig, Trainer


class _Sched:
    frac = Trainer.frac
    lr_now = Trainer.lr_now
    ent_coef = Trainer.ent_coef

    def __init__(self, cfg, steps):
        self.cfg, self.env_steps = cfg, steps


def test_constant_lr_without_lr_final():
    cfg = PPOConfig(lr=3e-4)
    assert _Sched(cfg, 0).lr_now() == 3e-4
    assert _Sched(cfg, 10**12).lr_now() == 3e-4


def test_cosine_lr_and_entropy_start_at_sched_start():
    cfg = PPOConfig(lr=1.5e-4, lr_final=3e-5, ent_start=0.02, ent_end=0.006,
                    sched_start=100, total_steps=300)
    before, start, mid, end, after = (_Sched(cfg, s) for s in (50, 100, 200, 300, 400))
    assert before.lr_now() == start.lr_now() == 1.5e-4
    assert math.isclose(mid.lr_now(), (1.5e-4 + 3e-5) / 2)
    assert math.isclose(end.lr_now(), 3e-5) and math.isclose(after.lr_now(), 3e-5)
    assert start.ent_coef() == 0.02 and math.isclose(mid.ent_coef(), 0.013)
    assert math.isclose(end.ent_coef(), 0.006)
