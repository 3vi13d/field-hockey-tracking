"""Offline fixture seed report for one finished rules and umpire run.

The seed report is not part of the timed pipeline. Run this afterwards on a finished run:
  report_team_kit_seed.py ROOT GAME TRACKS_JSON GAME_CONFIG MODEL_JSON
It writes umpire/team_kit_seed.json into a new team_kit_seed_<timestamp> run folder.
It only reports. It does not change teams.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import team_kit_seed as tks


def main(argv=None):
    root, game, tracks, game_config, model_path = (argv or sys.argv[1:])[:5]
    root = os.path.abspath(root)
    sys.path.insert(0, root)
    import safe_output as wg
    T = json.load(open(tracks))
    cfg = json.load(open(game_config))
    model = json.load(open(model_path))
    fixture, fixture_file = tks.load_fixture(cfg, game_config, root)
    rep = tks.seed_and_confirm(fixture, model.get('report', model))
    rep['fixture_file'] = fixture_file
    bands = cfg.get('bands')
    if bands and os.path.exists(bands):
        bad = tks.white_pink_on_a(T, np.load(bands)['rows'])
        rep['white_shirt_pink_socks_team_a'] = dict(boxes=len(bad), tracks=sorted({t for _, t in bad}))
    run = wg.new_run_dir(root, 'team_kit_seed')
    wg.set_run_dir(run)
    os.mkdir(os.path.join(run, 'umpire'))
    wg.dump_json(rep, os.path.join(run, 'umpire', 'team_kit_seed.json'), indent=1)
    print(run)


if __name__ == '__main__':
    main()
