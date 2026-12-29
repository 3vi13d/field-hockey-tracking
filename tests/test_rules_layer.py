import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import rules_layer as rl
import rules_features as rf


def H_for(n):
    # Image coordinates map to pitch yards at one tenth scale.
    H = np.array([[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1.0]])
    return np.repeat(H[None], n, 0), np.ones(n, bool)


def box(x, y, h=60, w=25):
    return [x * 10 - w / 2, y * 10 - h, x * 10 + w / 2, y * 10]


def frame(fi, *items):
    return dict(win_frame=fi, tracks=[dict(track_id=i, team=t, conf=0.8, bbox=box(x, y)) for i, t, x, y in items])


KA = np.array([[120, 12, -14], [120, 11, -3], [120, 5, -10]], float)
KB = np.array([[220, 2, 1], [170, 5, 10], [160, 18, 10]], float)
KG = np.array([[90, -9, -20], [50, -6, -25], [60, -8, -30]], float)
KO = np.array([[160, 46, 18], [90, 2, 5], [160, 2, 14]], float)
SCALE = np.array([[50, 6, 12]] * 3, float)


def scene(extra, n=40):
    """Ten outfield players plus extra (tid, team, x, y, kit, hip, leg) in every frame."""
    people = [(1 + k, 'A', 40 + 2 * k, 15 + 3 * k, KA + (k % 3 - 1), .28, .24) for k in range(10)]
    people += [(20 + k, 'B', 60 + 2 * k, 15 + 3 * k, KB + (k % 3 - 1), .28, .24) for k in range(10)]
    people += extra
    frames, rows = [], []
    for f in range(n):
        frames.append(frame(f, *[(p[0], p[1], p[2], p[3]) for p in people]))
        for tid, _, _, _, kit, hip, leg in people:
            r = np.full(rf.ROW_LEN, np.nan)
            r[0], r[1] = f, tid
            r[2:11] = kit.ravel()
            r[rf.HIP], r[rf.LEG] = hip + (tid % 4) * .01, leg + (tid % 4) * .01
            r[rf.HEAD] = [140, 3, 10]
            rows.append(r)
    H, V = H_for(n)
    return frames, np.array(rows), H, V


def run(extra, **kw):
    frames, rows, H, V = scene(extra)
    drawn = kw.pop('drawn', {})
    L = rl.decide_roles(frames, drawn, H, V, 10.0, rows, [[KA, KB]] * 2, SCALE, **kw)
    return frames, H, V, L


class RulesTest(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(rl.position_prior(3, rl.GOAL_Y), 1.0)
        self.assertEqual(rl.position_prior(97, rl.GOAL_Y), 1.0)
        mid = rl.position_prior(20.5, rl.GOAL_Y)
        self.assertAlmostEqual(mid, 0.5)
        self.assertEqual(rl.position_prior(25, rl.GOAL_Y), 0.0)
        self.assertEqual(rl.position_prior(60, rl.GOAL_Y), 0.0)

    def test_kit_match_uses_visible_parts(self):
        tol = [1.5, 1.5, 1.5]
        self.assertTrue(rl.matches_kit(np.array([1.0, np.nan, 1.2]), tol))
        self.assertFalse(rl.matches_kit(np.array([1.0, 1.0, 2.5]), tol))
        self.assertFalse(rl.matches_kit(np.full(3, np.nan), tol))
        X = np.repeat(KB[None], 4, 0).copy()
        X[:, 1] = np.nan
        col = rl.track_kit(X)
        self.assertTrue(np.isnan(col[1]).all())
        cut = rl.track_kit(np.repeat(KB[None], 4, 0), cut_bottom=True)
        np.testing.assert_allclose(cut[1], KB[2])
        self.assertTrue(np.isnan(cut[2]).all())

    def test_shadow_compensation(self):
        dark = KA * [0.5, 0.5 ** 0.5, 0.5 ** 0.5]
        plain = rl.kit_distances(dark, KA, SCALE).mean()
        comp = rl.kit_distances(dark, KA, SCALE, shadowed=True).mean()
        self.assertLess(comp, plain)

    def test_off_pitch_and_static(self):
        self.assertTrue(rl.off_pitch([0.5] * 20))
        self.assertFalse(rl.off_pitch([0.5] * 5))
        self.assertFalse(rl.off_pitch([0.5] * 10 + [-2] * 3 + [0.5] * 7))
        self.assertTrue(rl.is_static([(10, 5 + .01 * i) for i in range(30)]))
        self.assertFalse(rl.is_static([(10 + i, 5) for i in range(30)]))

    def test_pick_keepers(self):
        kept, hidden, _ = rl.pick_keepers([(1, 0, .9, range(10)), (2, 0, .8, range(9, 20)), (3, 0, .7, range(5)), (4, 1, .5, range(3))])
        self.assertEqual(kept, {1, 2, 4})
        self.assertEqual(hidden, {(9, 2)})

    def test_outfield_kit_never_keeper(self):
        _, _, _, L = run([(50, 'gk', 4, rl.GOAL_Y, KA, .7, .5)])
        self.assertEqual(L['roles'][50], 'A')
        self.assertEqual(L['why'][50], 'outfield kit')

    def test_keeper_promoted_and_far_keeper_dropped(self):
        _, _, _, L = run([(51, 'B', 4, rl.GOAL_Y, KG, .7, .5), (52, 'gk', 50, 45, KG + 40, .7, .5)])
        self.assertEqual(L['roles'].get(51), 'gk')
        self.assertIn(L['roles'][52], 'AB')
        self.assertEqual(L['gk_side'][51], 'A')

    def test_umpire_label_consumed(self):
        lab = rl.load_kit_labels({'53': {'kit': 'umpire', 'umpire_label': 'U1', 'score': 2}, '54': 'B'})
        self.assertEqual(lab[54]['kit'], 'B')
        _, _, _, L = run([(53, 'B', 50, 30, KO, .28, .24)], kit_labels=lab)
        self.assertEqual(L['roles'][53], 'umpire')
        self.assertEqual(L['umpire_label'][53], 'U1')
        _, _, _, L2 = run([], kit_labels={1: {'kit': 'umpire'}})
        self.assertNotIn(1, L2['roles'])
        rep = rl.load_kit_labels({'changes': [{'tid': 1, 'new': 'umpire'}, {'tid': 2, 'new': 'B'}]})
        self.assertEqual(list(rep), [2])

    def test_venue(self):
        lab = {3: {'kit': 'B'}}
        frames, H, V, L = run([], kit_labels=lab, venue='home', drawn={(0, 3): ('7', 'piece_confirmed')})
        self.assertEqual(L['roles'][3], 'B')
        D = {'drawn': {(0, 3): ('7', 'piece_confirmed')}}
        before = rl.rules_constraints({'frames': frames}, D['drawn'], H, V, venue='home', opposition_kit=[3])
        self.assertEqual(before['violations']['home_kit'], 40)
        self.assertEqual(before['status'], 'FAIL')
        D2, T2 = rl.apply_rules(D, {'frames': frames}, L)
        self.assertIsNone(D2['drawn'][(0, 3)])
        after = rl.rules_constraints(T2, D2['drawn'], H, V, venue='home', opposition_kit=[3])
        self.assertEqual(after['violations']['home_kit'], 0)
        _, _, _, A = run([], kit_labels=lab, venue='away')
        self.assertNotIn(3, A['roles'])
        self.assertEqual(rl.count_violations(frames, D['drawn'], H, V, venue='away', opposition_kit=[4])['home_kit'], 0)
        with self.assertRaises(ValueError):
            run([], venue='neutral')

    def test_off_pitch_named_needs_second_signal(self):
        frames, rows, H, V = scene([(60, 'B', 45, 10, KB, .28, .24), (61, 'B', 30, 10, KO, .28, .24)])
        lines = {f: [0.0, 0.0] for f in range(40)}
        checks = {f: [100, 1, 1000] for f in range(40)}
        drawn = {(0, 60): ('5', 'piece_confirmed')}
        # Move 60 along the pitch so it is not static.
        for f in frames:
            for t in f['tracks']:
                if t['track_id'] == 60:
                    t['bbox'] = box(40 + f['win_frame'] * .3, 10)
        L = rl.decide_roles(frames, drawn, H, V, 10.0, rows, [[KA, KB]] * 2, SCALE, lines, checks)
        self.assertIn(60, L['report']['protected_named'])
        self.assertEqual(L['roles'][61], 'off_pitch')

    def test_qa_counts_and_missing(self):
        H, V = H_for(1)
        f = frame(0, (1, 'gk', 4, 26), (2, 'gk', 6, 26), (3, 'A', 40, 20), (4, 'A', 50, 20))
        D = {(0, 3): ('9', 'piece_confirmed'), (0, 4): ('9', 'carry_forward')}
        r = rl.rules_constraints({'frames': [f]}, D, H, V, off_tracks=[4])
        self.assertEqual(r['status'], 'FAIL')
        self.assertEqual(r['violations']['gk_per_end'], 1)
        self.assertEqual(r['violations']['unique_numbers'], 1)
        self.assertEqual(r['violations']['off_pitch_players'], 1)
        self.assertEqual(rl.rules_constraints({'frames': [f]}, D, None, None)['reason'], 'homography missing')
        self.assertEqual(rl.rules_constraints(None, D, H, V)['reason'], 'tracks missing')
        self.assertEqual(rl.rules_constraints({'frames': [f]}, None, H, V)['reason'], 'drawn names missing')
        g = frame(0, (1, None, 4, 26))
        self.assertEqual(rl.rules_constraints({'frames': [g]}, D, H, V)['reason'], 'team labels missing')
        out, _ = rl.apply_rules({'drawn': D}, {'frames': [f]}, dict(roles={}, why={}, gk_side={}))
        self.assertEqual(out['drawn'][(0, 3)][0], '9')
        self.assertIsNone(out['drawn'][(0, 4)])

    def test_excess_is_warning(self):
        H, V = H_for(1)
        f = frame(0, *[(i, 'A', 10 + 5 * i, 20) for i in range(12)])
        r = rl.rules_constraints({'frames': [f]}, {}, H, V)
        self.assertEqual(r['status'], 'PASS')
        self.assertEqual(r['violations']['players_per_team'], 1)

    def test_hidden_off_pitch(self):
        f = frame(0, (1, 'B', 10, 20))
        f['tracks'][0].update(roster_confirmed=True, confirmed_jersey='3')
        _, T = rl.apply_rules({'drawn': {}}, {'frames': [f]}, dict(roles={1: 'off_pitch'}, why={1: 'off pitch'}, gk_side={}))
        t = T['frames'][0]['tracks'][0]
        self.assertFalse(rl.visible(t))
        self.assertFalse(t['roster_confirmed'])

    def test_umpire_halves(self):
        H, V = H_for(1)
        f = frame(0, (1, 'umpire', 20, 20), (2, 'umpire', 30, 20))
        f['tracks'][0]['umpire_label'], f['tracks'][1]['umpire_label'] = 'U1', 'U2'
        self.assertEqual(rl.umpire_half_report([f], H, V)['wrong_half'], ['U1', 'U2'])

    def test_runtime_drops_match(self):
        T = dict(frames=[frame(0, (1, 'A', 20, 20), (2, 'A', 30, 20))])
        D = dict(drawn={(0, 1): ('5', 'x'), (0, 2): ('5', 'x')})
        out, _ = rl.apply_rules(D, T, dict(roles={}, why={}, gk_side={}))
        drops = [k for k, v in D['drawn'].items() if v is not None and out['drawn'][k] is None]
        self.assertEqual(len(drops), 1)
        self.assertEqual(rl.apply_drawn(D, drops)['drawn'], out['drawn'])

    def test_keeper_piece_one_per_goal(self):
        def track(kits, role='B'):
            n = len(kits)
            X = np.stack(kits)
            return dict(kit=True, off=False, end=0, role=role, all_roles={role}, pads=.8, X=X, xf=np.arange(n),
                        col=rl.track_kit(X), C=np.stack([KA, KB]), frames=list(range(n)), pt_frames=list(range(n)),
                        pts=[(5.0, rl.GOAL_Y)] * n, prior=1.0)
        tr = {1: track([KG] * 10, 'gk'), 2: track([KB] * 10 + [KG] * 10), 3: track([KB] * 10 + [KG + 2] * 10)}
        from collections import defaultdict
        free = rl.keeper_pieces(tr, {1}, SCALE, 3, {}, ('A', 'B'), defaultdict(set, {0: set(range(10))}))
        self.assertEqual([p['tid'] for p in free], [2])
        self.assertEqual((free[0]['start'], free[0]['end']), (10, 19))
        self.assertEqual(len(rl._kit_pieces(['O', 'K', 'K', 'K'], range(4), 3)), 1)
        taken = rl.keeper_pieces(tr, {1}, SCALE, 3, {}, ('A', 'B'), defaultdict(set, {0: set(range(20))}))
        self.assertEqual(taken, [])
        T = dict(frames=[frame(5, (2, 'B', 5, 26)), frame(12, (2, 'B', 5, 26))])
        _, T = rl.apply_rules({'drawn': {}}, T, dict(roles={}, why={}, gk_side={}, piece_gk=free))
        a, b = T['frames'][0]['tracks'][0], T['frames'][1]['tracks'][0]
        self.assertEqual(a['team'], 'B')
        self.assertNotIn('gk_side', a)
        self.assertEqual((b['team'], b['gk_side']), ('gk', 'A'))

    def test_silhouette(self):
        img = np.zeros((200, 200, 3), np.uint8)
        img[:] = (40, 140, 40)
        img[50:150, 90:110] = (200, 50, 50)
        s = rf.silhouette(img, [85, 50, 115, 150])
        self.assertAlmostEqual(s[2], 0.2, places=2)
        self.assertTrue(np.isnan(rf.silhouette(img, [0, 0, 4, 10])).all())


if __name__ == '__main__':
    unittest.main()
