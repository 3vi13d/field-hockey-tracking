import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import kit_team_restore as ktr


def tracks(n=40):
    return dict(frames=[dict(win_frame=i, tracks=[dict(track_id=1, conf=0.9, team='A', bbox=[0, 0, 10, 30])]) for i in range(n)])


def entry(score, votes=None):
    f = np.arange(0, 40, 5)
    return {1: dict(votes=votes or {'B': 40}, frames=f, scores=np.full((len(f), 2), score))}


def team(T):
    return {t['team'] for f in T['frames'] for t in f['tracks']}


def test_both_checks_agree():
    T = tracks()
    assert len(ktr.restore(T, dict(drawn={}), entry(-1.0))) == 1
    assert team(T) == {'B'}


def test_one_check_is_not_enough():
    for e in (entry(1.0), entry(-1.0, {'A': 20, 'B': 20})):
        T = tracks()
        assert ktr.restore(T, dict(drawn={}), e) == []
        assert team(T) == {'A'}


def test_named_track_is_kept():
    T = tracks()
    assert ktr.restore(T, dict(drawn={(3, 1): ('4', 'piece_confirmed')}), entry(-1.0)) == []
    assert team(T) == {'A'}
