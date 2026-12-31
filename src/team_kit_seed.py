"""Seed the two team kits for one game from the fixture, then confirm or override from the opening.

The fixture names the home and away sides and their kits (shirt, and socks when known). Team A is
team A, so the seed says which fixture kit team A wears in this game. Nothing assumes team A is always blue.

The opening seconds of this game give two learned kit clusters (team model). The seed is kept when
team A's seeded shirt is closer to team A's learned cluster than the other side's seeded shirt is;
otherwise the opening footage overrides the seed, as when the sides wear clash kits.

When the fixture does not say which side is home, the seed does not guess. The opening seconds
decide which learned cluster is team A, and the report records the source as unconfirmed, from footage.

This module only reports. It does not change team labels.

Also checks the rule that a white shirt with pink socks is never team A.
"""
import json
import os

import numpy as np

PINK_A_MIN = 8.0      # Lab a* at or above this is a pink sock
WHITE_CHROMA_MAX = 12.0
ROYAL_BLUE_RGB = (20, 60, 170)


def _lab(colour):
    import seeded_team_assignment as tm
    if isinstance(colour, dict):
        colour = colour.get('shirt')
    if isinstance(colour, str) and colour.strip().lower() == 'royal blue':
        import cv2
        lab = cv2.cvtColor(np.array([[ROYAL_BLUE_RGB]], np.uint8), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
        return np.array([lab[0], lab[1] - 128.0, lab[2] - 128.0])
    return tm.colour_lab(colour) if colour else None


def _game_key(root, game_config):
    text = ' '.join(str(x) for x in (root, game_config) if x).lower()
    if 'game_b' in text:
        return 'game_b'
    if 'team_a_vs_game_a' in text or '/game_a_' in text or text.endswith(' game_a'):
        return 'game_a'
    return None


def load_fixture(cfg, game_config, root):
    """Fixture from the game config, or from the new per-game fixture file beside it or in configs/."""
    if cfg.get('fixture'):
        return cfg['fixture'], game_config
    if game_config:
        side = os.path.join(os.path.dirname(os.path.abspath(game_config)), 'fixture.json')
        if os.path.exists(side):
            data = json.load(open(side))
            return data.get('fixture', data), side
    key = _game_key(root, game_config)
    if key:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(here, 'configs', f'fixture_{key}.json')
        if os.path.exists(path):
            data = json.load(open(path))
            return data.get('fixture', data), path
    return None, None


def _unconfirmed(fixture):
    home = fixture.get('home') or {}
    source = str(fixture.get('source', '')).lower()
    return (not home.get('team')) or 'unconfirmed' in source or str(home.get('team', '')).lower() == 'unconfirmed'


def seed_and_confirm(fixture, team_model):
    if not fixture:
        return dict(seeded=False, reason='no fixture in the game config')
    clusters = (team_model or {}).get('clusters', {})
    team_a_cluster = (team_model or {}).get('team_a_cluster', 'A')
    if _unconfirmed(fixture):
        learned = None
        if team_a_cluster in clusters:
            learned = [round(float(v), 2) for v in clusters[team_a_cluster]['shirt']['lab']]
        return dict(seeded=False, home='unconfirmed, from footage', source=fixture.get('source', 'unconfirmed, from footage'),
                    decision='opening seconds decide the kits; home side not guessed',
                    team_a_cluster=team_a_cluster, opening_team_a_shirt_lab=learned, colour_prior=None,
                    kits=fixture.get('kits'))
    team_a_side = 'home' if str(fixture.get('home', {}).get('team', '')).lower() == 'team_a' else 'away'
    other_side = 'away' if team_a_side == 'home' else 'home'
    team_a = fixture.get(team_a_side, {})
    opp = fixture.get(other_side, {})
    team_a_lab, opp_lab = _lab(team_a.get('shirt')), _lab(opp.get('shirt'))
    out = dict(seeded=True, team_a_side=team_a_side, team_a_seed=team_a, opposition_seed=opp,
               source=fixture.get('source'), team_a_cluster=team_a_cluster, colour_prior=None)
    if team_a_lab is None or team_a_cluster not in clusters:
        out['decision'] = 'seed kept (nothing to confirm against)'
        return out
    learned = np.asarray(clusters[team_a_cluster]['shirt']['lab'], float)
    d_team_a = float(np.linalg.norm(learned - team_a_lab))
    d_opp = float(np.linalg.norm(learned - opp_lab)) if opp_lab is not None else None
    out['opening_distance_to_team_a_seed'] = round(d_team_a, 2)
    out['opening_distance_to_opposition_seed'] = None if d_opp is None else round(d_opp, 2)
    if d_opp is not None and d_opp < d_team_a:
        out['decision'] = 'overridden by opening seconds (clash kit)'
        out['team_a_kit'] = opp
    else:
        out['decision'] = 'seed confirmed by opening seconds'
        out['team_a_kit'] = team_a
    return out


def white_pink_on_a(T, bands_rows, tid_col=1):
    """Drawn team A boxes whose shirt is white and socks pink. Should be empty."""
    rows = {(int(r[0]), int(r[tid_col])): r for r in bands_rows}
    bad = []
    for f in T['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            if t.get('team') != 'A' or t.get('conf', 1) < 0.30 or t.get('staff'):
                continue
            r = rows.get((fi, t['track_id']))
            if r is None:
                continue
            shirt, sock = np.asarray(r[4:7], float), np.asarray(r[10:13], float)
            if not (np.isfinite(shirt).all() and np.isfinite(sock).all()):
                continue
            white = shirt[0] >= 195 and np.hypot(shirt[1], shirt[2]) <= WHITE_CHROMA_MAX
            if white and sock[1] >= PINK_A_MIN:
                bad.append((fi, int(t['track_id'])))
    return bad
