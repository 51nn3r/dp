import dataclasses

import pytest

from dreamer.env import Env, State


class TestState:
    def test_fields_set_via_constructor(self):
        s = State(query="q", cells=("a", "b"), step_idx=3, done=False)
        assert s.query == "q"
        assert s.cells == ("a", "b")
        assert s.step_idx == 3
        assert s.done is False

    def test_is_frozen(self):
        s = State(query="q", cells=("",), step_idx=0, done=False)
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.step_idx = 5

    def test_equality_by_value(self):
        a = State(query="q", cells=("x",), step_idx=1, done=False)
        b = State(query="q", cells=("x",), step_idx=1, done=False)
        assert a == b
        assert hash(a) == hash(b)

    def test_replace_returns_new_with_changes(self):
        s = State(query="q", cells=("a", "b"), step_idx=0, done=False)
        s2 = s.replace(step_idx=1, done=True)

        assert s2 is not s
        assert s2.query == "q"
        assert s2.cells == ("a", "b")
        assert s2.step_idx == 1
        assert s2.done is True

    def test_replace_leaves_original_unchanged(self):
        s = State(query="q", cells=("a",), step_idx=0, done=False)
        s.replace(step_idx=99)
        assert s.step_idx == 0


class TestEnvInit:
    def test_rejects_zero_cells(self):
        with pytest.raises(ValueError):
            Env(n_cells=0, max_steps=1)

    def test_rejects_zero_max_steps(self):
        with pytest.raises(ValueError):
            Env(n_cells=1, max_steps=0)

    def test_state_before_reset_raises(self):
        env = Env(n_cells=2, max_steps=3)
        with pytest.raises(RuntimeError):
            _ = env.state

    def test_step_before_reset_raises(self):
        env = Env(n_cells=2, max_steps=3)
        with pytest.raises(RuntimeError):
            env.step(0, "x")


class TestReset:
    def test_initial_state_fields(self):
        env = Env(n_cells=3, max_steps=5)
        s = env.reset("hello")
        assert s.query == "hello"
        assert s.cells == ("", "", "")
        assert s.step_idx == 0
        assert s.done is False

    def test_state_property_returns_reset_state(self):
        env = Env(n_cells=2, max_steps=2)
        s = env.reset("q")
        assert env.state == s

    def test_reset_mid_episode_starts_fresh(self):
        env = Env(n_cells=2, max_steps=4)
        env.reset("first")
        env.step(0, "x")
        env.step(1, "y")
        s = env.reset("second")
        assert s.query == "second"
        assert s.cells == ("", "")
        assert s.step_idx == 0
        assert s.done is False


class TestStep:
    def test_writes_to_chosen_cell(self):
        env = Env(n_cells=3, max_steps=5)
        env.reset("q")
        s = env.step(1, "hello")
        assert s.cells == ("", "hello", "")

    def test_other_cells_unchanged(self):
        env = Env(n_cells=3, max_steps=5)
        env.reset("q")
        env.step(0, "a")
        s = env.step(2, "c")
        assert s.cells == ("a", "", "c")

    def test_replace_overwrites_cell(self):
        env = Env(n_cells=2, max_steps=5)
        env.reset("q")
        env.step(0, "first")
        s = env.step(0, "second")
        assert s.cells == ("second", "")

    def test_step_idx_increments(self):
        env = Env(n_cells=1, max_steps=3)
        env.reset("q")
        assert env.step(0, "a").step_idx == 1
        assert env.step(0, "b").step_idx == 2

    def test_done_flips_at_max_steps(self):
        env = Env(n_cells=1, max_steps=2)
        env.reset("q")
        assert env.step(0, "a").done is False
        assert env.step(0, "b").done is True

    def test_max_steps_one(self):
        env = Env(n_cells=1, max_steps=1)
        env.reset("q")
        s = env.step(0, "a")
        assert s.done is True
        assert s.step_idx == 1

    def test_state_property_reflects_step(self):
        env = Env(n_cells=2, max_steps=5)
        env.reset("q")
        s = env.step(1, "x")
        assert env.state == s

    def test_cell_idx_out_of_range_raises(self):
        env = Env(n_cells=2, max_steps=5)
        env.reset("q")
        with pytest.raises(ValueError):
            env.step(2, "x")

    def test_cell_idx_negative_raises(self):
        env = Env(n_cells=2, max_steps=5)
        env.reset("q")
        with pytest.raises(ValueError):
            env.step(-1, "x")

    def test_step_after_done_raises(self):
        env = Env(n_cells=1, max_steps=1)
        env.reset("q")
        env.step(0, "a")
        with pytest.raises(RuntimeError):
            env.step(0, "b")