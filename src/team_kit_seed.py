"""Seed the two team kits for one game from the fixture, then confirm or override from the opening.

The fixture names the home and away sides and their kits (shirt, and socks when known). Team A is
Tam, so the seed says which fixture kit Tam wears in this game. Nothing assumes Tam is always blue.

The opening seconds of this game give two learned kit clusters (team model). The seed is kept when
Tam's seeded shirt is closer to Tam's learned cluster than the other side's seeded shirt is;
otherwise the opening footage overrides the seed, as when the sides wear clash kits.

When the fixture does not say which side is home, the seed does not guess. The opening seconds
decide which learned cluster is Tam, and the report records the source as unconfirmed, from footage.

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
    if 'delnorte' in text or 'del_norte' in text:
        return 'dn'
    if 'tam_vs_mc' in text or '/mc_' in text or text.endswith(' mc'):
        return 'mc'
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
    tam_cluster = (team_model or {}).get('tam_cluster', 'A')
    if _unconfirmed(fixture):
        learned = None
        if tam_cluster in clusters:
            learned = [round(float(v), 2) for v in clusters[tam_cluster]['shirt']['lab']]
        return dict(seeded=False, home='unconfirmed, from footage', source=fixture.get('source', 'unconfirmed, from footage'),
                    decision='opening seconds decide the kits; home side not guessed',
                    tam_cluster=tam_cluster, opening_tam_shirt_lab=learned, colour_prior=None,
                    kits=fixture.get('kits'))
    tam_side = 'home' if str(fixture.get('home', {}).get('team', '')).lower() == 'tam' else 'away'
    other_side = 'away' if tam_side == 'home' else 'home'
    tam = fixture.get(tam_side, {})
    opp = fixture.get(other_side, {})
    tam_lab, opp_lab = _lab(tam.get('shirt')), _lab(opp.get('shirt'))
    out = dict(seeded=True, tam_side=tam_side, tam_seed=tam, opposition_seed=opp,
               source=fixture.get('source'), tam_cluster=tam_cluster, colour_prior=None)
    if tam_lab is None or tam_cluster not in clusters:
        out['decision'] = 'seed kept (nothing to confirm against)'
        return out
    learned = np.asarray(clusters[tam_cluster]['shirt']['lab'], float)
    d_tam = float(np.linalg.norm(learned - tam_lab))
    d_opp = float(np.linalg.norm(learned - opp_lab)) if opp_lab is not None else None
    out['opening_distance_to_tam_seed'] = round(d_tam, 2)
    out['opening_distance_to_opposition_seed'] = None if d_opp is None else round(d_opp, 2)
    if d_opp is not None and d_opp < d_tam:
        out['decision'] = 'overridden by opening seconds (clash kit)'
        out['tam_kit'] = opp
    else:
        out['decision'] = 'seed confirmed by opening seconds'
        out['tam_kit'] = tam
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
