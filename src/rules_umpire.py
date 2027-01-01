"""Run the rules layer and the umpire kit in one process, handing tracks and drawn names over in memory.

Usage: rules_umpire.py RULES_ARGS --umpire UMPIRE_ARGS
The umpire output goes to the umpire subfolder and is the same as running rules_layer.py and then
umpire_kit.py. The rules subfolder keeps the rules lookup and report. The umpire samples are decoded
while the rules layer runs. Name conservation runs on the dup3sd_b names first. With --ball BALL.json the ball
round-trip filter also runs on the finished tracks and writes ball_round_trip.json into the umpire subfolder. Adding
--ball-candidates LOWCANDS.json runs the full ball-plausibility layer instead and writes ball_plausibility.json.
"""
import gc
import json
import numpy as np
import os
import pickle
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_team_restore as ktr
import team_kit_seed as tks
import name_conservation as nc
import rescue_role_prior as rrp
import rules_layer as rl
import umpire_kit as uk
import drawn_names_to_tracks as dnt


def umpire_groups(T):
    """The umpire boxes of each track, in the same track order as uk.group_tracks."""
    groups = {}
    for f in T['frames']:
        fi = f['win_frame']
        for t in f['tracks']:
            if t.get('team') == 'umpire':
                groups.setdefault(t['track_id'], []).append((fi, t))
    seen = Counter(v[0][0] for v in groups.values())
    tied = {tid for tid, v in groups.items() if seen[v[0][0]] > 1}
    if not tied:
        return groups
    # Ties keep the order in which tracks first appear.
    first = {}
    for f in T['frames']:
        for t in f['tracks']:
            tid = t['track_id']
            if tid in tied:
                tied.remove(tid)
                first[tid] = len(first)
        if not tied:
            break
    return {tid: groups[tid] for tid in sorted(groups, key=lambda k: first.get(k, -1))}


def kit_seed_report(ra, ua, T, root):
    """Fixture seed for the team kits, confirmed or overridden by this game's opening clusters."""
    cfg = json.load(open(ua.game_config)) if getattr(ua, 'game_config', None) else {}
    model = json.load(open(ra.model)) if getattr(ra, 'model', None) else {}
    fixture, fixture_file = tks.load_fixture(cfg, getattr(ua, 'game_config', None), root)
    rep = tks.seed_and_confirm(fixture, model.get('report', model))
    rep['fixture_file'] = fixture_file
    bands = cfg.get('bands')
    if bands and os.path.exists(bands):
        bad = tks.white_pink_on_a(T, np.load(bands)['rows'])
        rep['white_shirt_pink_socks_team_a'] = dict(boxes=len(bad), tracks=sorted({t for _, t in bad}))
    return rep


def main(argv=None, extract_home_kit=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    home_cache_path = None
    if '--home-kit-cache' in argv:
        i = argv.index('--home-kit-cache')
        if i + 1 >= len(argv):
            raise ValueError('--home-kit-cache requires a file')
        home_cache_path = argv[i + 1]
        del argv[i:i + 2]
    kit_lookup = None
    seed_report = '--kit-seed-report' in argv
    if seed_report:
        argv.remove('--kit-seed-report')
    if '--kit-restore' in argv:
        i = argv.index('--kit-restore')
        kit_lookup = argv[i + 1]
        del argv[i:i + 2]
    ball_path = None
    if '--ball' in argv:
        i = argv.index('--ball')
        ball_path = argv[i + 1]
        del argv[i:i + 2]
    cands_path = None
    if '--ball-candidates' in argv:
        i = argv.index('--ball-candidates')
        cands_path = argv[i + 1]
        del argv[i:i + 2]
    vlm_ocr_agree = '--vlm-ocr-agree' in argv
    if vlm_ocr_agree:
        argv.remove('--vlm-ocr-agree')
    vlm_ocr_cache = None
    if '--vlm-ocr-cache' in argv:
        i = argv.index('--vlm-ocr-cache')
        vlm_ocr_cache = argv[i + 1]
        del argv[i:i + 2]
    vlm_ocr_min_reads = 1
    if '--vlm-ocr-min-reads' in argv:
        i = argv.index('--vlm-ocr-min-reads')
        vlm_ocr_min_reads = int(argv[i + 1])
        del argv[i:i + 2]
    vlm_ocr_two_digit_only = '--vlm-ocr-two-digit-only' in argv
    if vlm_ocr_two_digit_only:
        argv.remove('--vlm-ocr-two-digit-only')
    vlm_ocr_high_only = '--vlm-ocr-high-only' in argv
    if vlm_ocr_high_only:
        argv.remove('--vlm-ocr-high-only')
    cut = argv.index('--umpire')
    ra = rl.parse(argv[:cut])
    root = os.path.abspath(ra.root)
    sys.path.insert(0, root)
    import safe_output as wg
    ua = uk.parse(['--tracks', ra.tracks, '--drawn', ra.drawn, *argv[cut + 1:]])
    import home_kit_cache as hkc
    stored_home = None
    if extract_home_kit is None:
        cache_path = hkc.resolve(root, home_cache_path, [getattr(ua, 'game_config', None), getattr(ra, 'game_config', None)])
        stored_home = hkc.Stored(cache_path)
    ball_pool = None
    if ball_path:
        # Read the ball inputs while the rules and umpire layers run.
        def _load_ball():
            with open(ball_path) as f:
                ball = json.load(f)
            low = None
            if cands_path:
                with open(cands_path) as f:
                    low = json.load(f)['frames']
            z = np.load(ra.homography)
            return ball, low, z
        ball_pool = ThreadPoolExecutor(1)
        ball_loading = ball_pool.submit(_load_ball)
    gc_on = gc.isenabled()
    gc.disable()
    try:
        with ThreadPoolExecutor(2) as loader:
            # Read the conservation inputs while the tracks load.
            loading = loader.submit(nc.load_chain, root, ra.drawn, ra.homography)
            extra_loading = loader.submit(rrp.load_extra, root, ra.drawn, ra.homography, shared_homography=ball_pool is not None)
            T = json.load(open(ra.tracks))
            D = pickle.load(open(ra.drawn, 'rb'))
            D_base = D
            loaded = loading.result()
            rrp_extra = extra_loading.result()
        with ThreadPoolExecutor(1) as pool:
            # The rules layer rarely moves the existing umpire boxes, so decode them ahead of time.
            req = {f: [(tid, list(bb)) for tid, bb in v] for f, v in uk.existing_requests(umpire_groups(T)).items()}
            early = (req, pool.submit(uk.read_frames, ua.video, req)) if req else None
            nc_ctx = {}
            D, crep = nc.apply_from_chain(root, ra.drawn, D, T, ra.homography, loaded, ctx=nc_ctx,
                                          frame_size=nc.pipeline_frame_size(ra, ua, T))
            D2, T2, lookup, rep = rl.compute(ra, T, D)
            D3, T3, urep = uk.compute(ua, T2, D2, early)
        restored = ktr.restore(T3, D3, pickle.load(open(kit_lookup, 'rb'))) if kit_lookup else None
        import home_kit_hue as hkh
        video, bands = getattr(ua, 'video', None), getattr(ua, 'bands', None)
        jersey_cache = {}
        capture = {}
        away_seed = None
        gcfg_path = getattr(ua, 'game_config', None) or getattr(ra, 'game_config', None)
        gcfg = json.load(open(gcfg_path)) if gcfg_path and os.path.exists(gcfg_path) else {}
        fixture, _ = tks.load_fixture(gcfg, gcfg_path, root)
        if fixture:
            tmodel = json.load(open(ua.model)) if getattr(ua, 'model', None) and os.path.exists(ua.model) else None
            away_seed = hkh.away_seed_from_fixture(fixture, tmodel)
        if extract_home_kit is not None:
            extraction_before = hkc.extraction_start(video, bands)
            home_restored = hkh.restore_home_kit(T3, video, bands, jersey_cache=jersey_cache, capture=capture, away_seed=away_seed)
        else:
            stored_home.validate(video, bands, ua.name)
            home_restored = hkh.restore_home_kit(T3, video, bands, stored=stored_home, away_seed=away_seed)
        import umpire_labels
        umpire_labels.assign_umpire_labels(T3, ra.homography)
        seed = kit_seed_report(ra, ua, T3, root) if seed_report else None
        if ball_pool is not None:
            # The ball loader already opened this game's homography.
            z_shared = ball_loading.result()[2]
            if 'H_img_to_pitch_yd' in z_shared.files:
                shared_H = np.array(z_shared['H_img_to_pitch_yd'], copy=True)
                rrp_extra['H'] = shared_H
        shared_tracks = {}
        if extract_home_kit is not None:
            reads = hkh.read_restored_jerseys(T3, video, home_restored, jersey_cache=jersey_cache)
            extract_home_kit(hkc.finish(T3, video, bands, ua.name, home_restored, capture, reads, extraction_before))
            return None
        if home_restored:
            extra_reads = stored_home.jersey_reads(T3, home_restored)
            if extra_reads:
                merged = dict(rrp_extra.get('raw_reads') or {})
                for tid, rows in extra_reads.items():
                    merged.setdefault(tid, [])
                    merged[tid] = sorted(list(merged[tid]) + list(rows))
                rrp_extra = dict(rrp_extra)
                rrp_extra['raw_reads'] = merged
        D3, rrp_rep = rrp.rescue_and_role_prior(D3, D_base, T3, loaded[2], rrp_extra, nc_ctx=nc_ctx, shared=shared_tracks)
        import duplicate_box_suppress as dbs
        dup_rep = dbs.suppress(T3, D3, shared=shared_tracks)
        vlm_rep = None
        if vlm_ocr_agree:
            import vlm_ocr_agree as voa
            vlm_rep = voa.apply(
                T3, D3, rrp_extra.get('raw_reads') or {}, video, root,
                cache_path=vlm_ocr_cache, game_name=ua.name,
                bands_path=bands,
                min_ocr_reads=vlm_ocr_min_reads,
                two_digit_only=vlm_ocr_two_digit_only,
                require_high_conf=vlm_ocr_high_only,
            )
        # The renderer reads names from the tracks JSON, so the final drawn names go onto the tracks.
        names_rep = dnt.apply(T3, D3, dnt.roster_names(root))
        import away_sock_team as ast
        away_rows = None
        if bands and os.path.exists(bands):
            with np.load(bands) as bands_file:
                away_rows = bands_file["rows"]
        away_kit = ast.learn_kit_colours(away_rows) if away_rows is not None else None
        away_rep = ast.apply(T3, D3, away_rows, kit=away_kit) if away_rows is not None else dict(applied=False, reason="no stored band samples")
        import team_rejoin as trj
        rejoin_rep = trj.apply(T3, D3, away_rows, away_seed=away_seed, kit=away_kit) if away_rows is not None else dict(applied=False, reason="no stored band samples")
        run = wg.new_run_dir(root, 'rules_umpire')
        wg.set_run_dir(run)
        rdir, udir = os.path.join(run, 'rules'), os.path.join(run, 'umpire')
        os.mkdir(rdir)
        os.mkdir(udir)
        wg.dump_pickle(lookup, os.path.join(rdir, f'{ra.name}_lookup.pkl'))
        wg.dump_json(rep, os.path.join(rdir, 'rules_report.json'), indent=1)
        wg.dump_json(crep, os.path.join(rdir, 'name_conservation.json'), indent=1)
        wg.dump_json(uk.tm.clean_json(urep), os.path.join(udir, 'umpire_report.json'), indent=1)
        if restored is not None:
            wg.dump_json(dict(restored=restored), os.path.join(udir, 'kit_team_restore.json'), indent=1)
        wg.dump_json(dict(restored=home_restored), os.path.join(udir, 'home_kit_hue.json'), indent=1)
        wg.dump_json(rrp_rep, os.path.join(udir, 'rescue_role_prior.json'), indent=1)
        wg.dump_json(dup_rep, os.path.join(udir, 'duplicate_box_suppress.json'), indent=1)
        if vlm_rep is not None:
            wg.dump_json(vlm_rep, os.path.join(udir, 'vlm_ocr_agree.json'), indent=1)
        wg.dump_json(names_rep, os.path.join(udir, 'drawn_names_to_tracks.json'), indent=1)
        wg.dump_json(away_rep, os.path.join(udir, 'away_sock_team.json'), indent=1)
        wg.dump_json(rejoin_rep, os.path.join(udir, 'team_rejoin.json'), indent=1)
        if seed is not None:
            wg.dump_json(uk.tm.clean_json(seed), os.path.join(udir, 'team_kit_seed.json'), indent=1)
        if ball_path:
            import ball_round_trip as brt
            ball, low, z = ball_loading.result()
            if cands_path:
                import ball_plausibility as bp
                fixed, name = bp.smooth(ball, low, T3, rrp_extra['H'], z['valid_mask']), 'ball_plausibility.json'
            else:
                fixed, name = brt.fix_round_trips(ball, T3, rrp_extra['H'], z['valid_mask']), 'ball_round_trip.json'
            with wg.guarded_open(os.path.join(udir, name), 'w') as f:
                f.write(json.dumps(fixed))
        # Restore named boxes after the ball stage so ball output stays based on the original tracks.
        import named_low_confidence as nlc
        low_rep = nlc.keep_named(T3, D3, roster_rules=nlc.load_roster_rules(root))
        import one_player_one_box as opob
        hair_rows = None
        hair_path = os.environ.get('FHT_HAIR_PATH') or os.path.join(root, 'hair_features', f'{ua.name}_hair.npz')
        if os.path.exists(hair_path):
            with np.load(hair_path) as hair_file:
                hair_rows = hair_file['rows']
        opob_rep = opob.resolve(T3, D3, bands=away_rows, hair=hair_rows)
        import sock_shoe_split as sss
        split_rep = sss.apply(root, ua.name, T3, D3, bands)
        # Goalkeeper-only roster players are never
        # names for outfield or non-Tam tracks (#53).
        import gk_only_names as gko
        gk_only_rep = gko.enforce(
            T3, D3, gko.goalkeeper_only_numbers(root))
        wg.dump_json(split_rep, os.path.join(udir, 'sock_shoe_split.json'), indent=1)
        wg.dump_pickle(D3, os.path.join(udir, f'{ua.name}_drawn.pkl'))
        with wg.guarded_open(os.path.join(udir, f'tracks_local_{ua.name}.json'), 'w') as f:
            f.write(json.dumps(T3))
        wg.dump_json(low_rep, os.path.join(udir, 'named_low_confidence.json'), indent=1)
        wg.dump_json(opob_rep, os.path.join(udir, 'one_player_one_box.json'), indent=1)
        wg.dump_json(gk_only_rep,
            os.path.join(udir, 'gk_only_names.json'), indent=1)
    finally:
        if ball_pool is not None:
            ball_pool.shutdown(wait=False)
        if gc_on:
            gc.enable()
    print(run)


if __name__ == '__main__':
    main()
