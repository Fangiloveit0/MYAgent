# -*- coding: utf-8 -*-
"""線LD255 進攻性獎勵（Nai 2026-12-15 明示：模型要有
進攻性獎勵，不然互拖時間）。

逐動作 credit 夾 [-0.10, +0.15]：主戰者傷害/斬殺接近/
場面壓制/費用利用/主動攻擊正獎勵，有牌空過/滿PP閒置/
拖回合負獎勵。總量不壓過勝負 ±1、和局 -1 基礎不變；
沙盒（shared_model）/一般（module_4）/針對性（parallel
worker 與 module_4 共用蒐集）三路同一公式。
"""
import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2"))
import reward_system as r


def _snap(**kw):
    base = {"my_hp": 20.0, "opp_hp": 20.0, "my_atk": 0.0,
            "opp_atk": 0.0, "cur_pp": 10.0, "max_pp": 10.0,
            "turn": 8.0}
    base.update(kw)
    return base


class TestAggressionReward(unittest.TestCase):
    def test_face_damage_and_attack_bonus(self):
        b = _snap(my_atk=5)
        a = _snap(my_atk=5, opp_hp=15)
        bd = r.aggression_breakdown(b, a, 130)
        self.assertAlmostEqual(bd["face_damage"], 0.10)  # 線ME255 0.02/點封頂
        self.assertAlmostEqual(bd["attack"], 0.02)
        self.assertAlmostEqual(bd["total"], 0.12)

    def test_lethal_and_low_hp(self):
        # 斬殺：打到 0
        bd = r.aggression_breakdown(
            _snap(opp_hp=5, my_atk=5), _snap(opp_hp=0, my_atk=5), 130)
        self.assertAlmostEqual(bd["lethal"], r.AGGRESSION_LETHAL_BONUS)
        # 場攻達斬殺線（造成傷害後敵血 <= 場攻）
        bd = r.aggression_breakdown(
            _snap(opp_hp=10, my_atk=8), _snap(opp_hp=6, my_atk=8), 131)
        self.assertAlmostEqual(bd["lethal"], r.AGGRESSION_LETHAL_BONUS)
        # 打進低血但未達斬殺線
        bd = r.aggression_breakdown(
            _snap(opp_hp=8, my_atk=3), _snap(opp_hp=5, my_atk=3), 131)
        self.assertAlmostEqual(bd["lethal"], r.LOW_HP_BONUS)
        # 無傷害無場攻增加不刷斬殺接近分
        bd = r.aggression_breakdown(
            _snap(opp_hp=5, my_atk=8), _snap(opp_hp=5, my_atk=8), 0)
        self.assertEqual(bd["lethal"], 0.0)

    def test_board_pressure_and_pp_spend(self):
        b = _snap(cur_pp=10)
        a = _snap(my_atk=6, cur_pp=4)  # 打出 6 攻、費 6PP
        bd = r.aggression_breakdown(b, a, 10)
        self.assertAlmostEqual(bd["board_pressure"], 0.036)  # 線ME255
        self.assertAlmostEqual(bd["pp_spend"], 0.012)
        self.assertGreater(bd["total"], 0)
        # 場面被清壓制轉負
        bd = r.aggression_breakdown(
            _snap(my_atk=8, opp_atk=0), _snap(my_atk=0, opp_atk=4), 0)
        self.assertLess(bd["board_pressure"], 0)

    def test_pass_penalties(self):
        # 滿 PP 有牌空過：-(0.04+0.05) = -0.09（線ME255）
        bd = r.aggression_breakdown(_snap(), _snap(), 158,
                                    meaningful=True)
        self.assertAlmostEqual(bd["pass_penalty"], -0.09)
        self.assertAlmostEqual(bd["total"], -0.09)
        # PP 已用完空過只扣基礎
        bd = r.aggression_breakdown(
            _snap(cur_pp=0), _snap(cur_pp=0), 158, meaningful=True)
        self.assertAlmostEqual(bd["pass_penalty"], -0.04)
        # 無有意義動作空過不扣（真沒牌打）
        bd = r.aggression_breakdown(_snap(), _snap(), 158,
                                    meaningful=False)
        self.assertEqual(bd["total"], 0.0)
        # 開局（第4回合前）減半護留牌
        bd = r.aggression_breakdown(
            _snap(turn=2), _snap(turn=2), 158, meaningful=True)
        self.assertAlmostEqual(bd["pass_penalty"], -0.045)
        # 後期拖回合額外扣（第15回合 -0.01）
        bd = r.aggression_breakdown(
            _snap(turn=15, cur_pp=0), _snap(turn=15, cur_pp=0),
            158, meaningful=False)
        self.assertAlmostEqual(bd["turn_drag"], -0.01)

    def test_caps_and_bad_input(self):
        bd = r.aggression_breakdown(
            _snap(opp_hp=20, my_atk=20),
            _snap(opp_hp=0, my_atk=20, cur_pp=0), 130)
        self.assertLessEqual(bd["total"], r.AGGRESSION_CAP)
        bd = r.aggression_breakdown(
            _snap(turn=30), _snap(turn=30), 158, meaningful=True)
        self.assertGreaterEqual(bd["total"], r.AGGRESSION_FLOOR)
        for bad in (None, {}, "x", 5):
            self.assertEqual(
                r.aggression_reward(bad, _snap(), 130), 0.0)
        self.assertEqual(
            r.aggression_reward(_snap(), _snap(), "130"), 0.0)
        self.assertEqual(
            r.aggression_reward(_snap(), _snap(), True), 0.0)

    def test_value_target_not_flip_outcome(self):
        # 勝局最差（shaping -0.25、空過懲罰、進攻 -0.10）
        win_worst = r.value_target(0, 0, -0.25, 30,
                                   pass_penalty=r.PASS_PENALTY,
                                   aggression=r.AGGRESSION_FLOOR)
        # 敗局最好（shaping +0.25、進攻 +0.15）
        loss_best = r.value_target(0, 1, 0.25, 30,
                                   aggression=r.AGGRESSION_CAP)
        self.assertGreater(win_worst, 0.6)
        self.assertLessEqual(loss_best, -0.6)
        self.assertGreater(win_worst, loss_best)
        # 和局基礎 -1 不變，進攻獎勵不使和局優於勝局
        draw_best = r.value_target(-1, 0, 0.25, 10,
                                   aggression=r.AGGRESSION_CAP)
        self.assertLess(draw_best, win_worst)
        self.assertEqual(r.DRAW_REWARD, -1.0)
        # 進攻獎勵單調：同局面進攻動作 target 較高
        self.assertGreater(
            r.value_target(0, 0, 0.0, 10, aggression=0.07),
            r.value_target(0, 0, 0.0, 10, aggression=-0.06))
        # 壞值不捏造
        self.assertEqual(
            r.value_target(0, 0, 0.0, 10, aggression="0.15"),
            r.value_target(0, 0, 0.0, 10))

    def test_snapshot_from_env_like(self):
        class F:
            def __init__(self, atk, hp):
                self.atk, self.hp = atk, hp
        class Env:
            hp = [18, 12]
            boards = [[F(5, 5), F(3, 0)], [F(4, 4)]]
            cur_pp = [3, 10]
            max_pp = [10, 10]
            turn = 9
        snap = r.aggression_snapshot(Env(), 0)
        self.assertEqual(snap["opp_hp"], 12.0)
        self.assertEqual(snap["my_atk"], 5.0)  # 死亡 3/0 不計
        self.assertEqual(snap["opp_atk"], 4.0)
        self.assertEqual(r.aggression_snapshot(Env(), 2), {})

    def test_stats_include_aggression(self):
        stats = r.empty_reward_stats()
        bd = r.reward_breakdown(0, 0, [20, 0], [10, 0], 10,
                                aggression=0.1)
        self.assertAlmostEqual(bd["aggression"], 0.1)
        r.update_reward_stats(stats, {
            "reward": {"0": bd,
                       "1": r.reward_breakdown(0, 1, [20, 0],
                                               [10, 0], 10)},
            "main_is_first": True, "turn": 10})
        summ = r.reward_stats_summary(stats)
        self.assertAlmostEqual(summ["main"]["avg_aggression"], 0.1)
        self.assertIn("進攻獎勵", r.format_reward_summary(stats))
        self.assertIn("進攻性", r.REWARD_MECHANISM_HINT)

    def test_three_paths_wired(self):
        root = os.path.join(os.path.dirname(__file__), "..", "sv_ai_v2")
        for name in ("shared_model.py", "module_4_brain.py",
                     "parallel_training.py"):
            src = open(os.path.join(root, name),
                       encoding="utf-8").read()
            self.assertIn("aggression_reward", src, name)
            self.assertIn("aggression=_agg", src, name)
        # Step130 針對性代碼本體未動
        src = open(os.path.join(root, "targeted_training.py"),
                   encoding="utf-8").read()
        self.assertNotIn("aggression", src)


if __name__ == "__main__":
    unittest.main()
