#!/usr/bin/env python3
"""Zero-retraining post-filters for player detections, applied per frame before tracking.

Detections are lists of per-frame boxes, each box [x1, y1, x2, y2, conf]. Only numpy-free plain Python is
needed, so the filters can run on cached detection files without re-running the detector:

python src/detection_filters.py --dets ff_dets.json --out filtered.json --mode containment --contain 0.75
python src/detection_filters.py --dets ff_dets.json --out filtered.json --mode yband --cuts 560 --band_conf 0.10,0.30 --band_nms 0.50,0.40
python src/detection_filters.py --dets ff_dets.json --base_dets baseline_dets.json --out merged.json --mode hybrid

Detection file format: {"dets": [[[x1, y1, x2, y2, conf], ...], ...]} (one list per frame), as written by
src/track_players.py --dets_out.

Modes:
  containment  drop the lower-confidence box of any pair with intersection / min(area) > --contain.
  yband        split boxes into bands by foot y (y2) at --cuts; each band gets its own minimum confidence
               (--band_conf) and IoU NMS threshold (--band_nms). Band 0 is the far side (smallest y2).
  hybrid       keep every --base_dets box and append a --dets box only if it has IoU < --hybrid_iou and
               containment < --contain with every base box (and IoU < 0.5 with already appended boxes).
"""
import argparse, json


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def iou(a, b):
    i = _inter(a, b)
    return i / max(1e-9, _area(a) + _area(b) - i)


def containment(a, b):
    """intersection / area of the smaller box (1.0 when the smaller box is fully inside the larger)."""
    return _inter(a, b) / max(1e-9, min(_area(a), _area(b)))


def containment_dedup(boxes, thr=0.75):
    keep = []
    for d in sorted(boxes, key=lambda d: -d[4]):
        if any(containment(d, k) > thr for k in keep):
            continue
        keep.append(d)
    return keep


def nms(boxes, thr):
    keep = []
    for d in sorted(boxes, key=lambda d: -d[4]):
        if any(iou(d, k) > thr for k in keep):
            continue
        keep.append(d)
    return keep


def _band(b, cuts):
    return sum(b[3] >= c for c in cuts)


def yband_filter(boxes, cuts, band_conf, band_nms, contain_thr=None):
    """cuts ascending foot-y boundaries; band_conf and band_nms have len(cuts) + 1 entries, far band first."""
    if len(band_conf) != len(cuts) + 1 or len(band_nms) != len(cuts) + 1:
        raise ValueError('band_conf and band_nms need one value per band (len(cuts) + 1)')
    kept = [b for b in boxes if b[4] >= band_conf[_band(b, cuts)]]
    if contain_thr is not None:
        kept = containment_dedup(kept, contain_thr)
    bands = {}
    for b in kept:
        bands.setdefault(_band(b, cuts), []).append(b)
    out = []
    for k in sorted(bands):
        out += nms(bands[k], band_nms[k])
    return out


def hybrid_merge(base, extra, iou_thr=0.30, contain_thr=0.75):
    out = list(base)
    added = []
    for d in sorted(extra, key=lambda d: -d[4]):
        if all(iou(d, b) < iou_thr and containment(d, b) < contain_thr for b in base) and all(iou(d, k) < 0.5 for k in added):
            added.append(d)
    return out + added


def _frames(path):
    d = json.load(open(path))
    return d, (d['dets'] if isinstance(d, dict) else d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dets', required=True)
    ap.add_argument('--base_dets', default=None, help='baseline detections (hybrid mode)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--mode', required=True, choices=['containment', 'yband', 'hybrid'])
    ap.add_argument('--contain', type=float, default=0.75)
    ap.add_argument('--cuts', default='560', help='comma-separated foot-y band boundaries')
    ap.add_argument('--band_conf', default='0.10,0.30')
    ap.add_argument('--band_nms', default='0.50,0.40')
    ap.add_argument('--pre_contain', action='store_true', help='yband: run containment dedup first')
    ap.add_argument('--hybrid_iou', type=float, default=0.30)
    a = ap.parse_args()
    meta, F = _frames(a.dets)
    if a.mode == 'containment':
        out = [containment_dedup(f, a.contain) for f in F]
    elif a.mode == 'yband':
        cuts = [float(x) for x in a.cuts.split(',') if x]
        bc = [float(x) for x in a.band_conf.split(',')]
        bn = [float(x) for x in a.band_nms.split(',')]
        out = [yband_filter(f, cuts, bc, bn, a.contain if a.pre_contain else None) for f in F]
    else:
        if not a.base_dets:
            raise SystemExit('--base_dets is required for hybrid mode')
        _, B = _frames(a.base_dets)
        out = [hybrid_merge(b, f, a.hybrid_iou, a.contain) for b, f in zip(B, F)]
    res = dict(meta) if isinstance(meta, dict) else {}
    res['dets'] = out
    res['filter'] = dict(mode=a.mode, contain=a.contain)
    json.dump(res, open(a.out, 'w'))
    print(f'{a.mode}: {sum(len(f) for f in F)} -> {sum(len(f) for f in out)} boxes over {len(out)} frames')


if __name__ == '__main__':
    main()
