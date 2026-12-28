#!/usr/bin/env python3
"""Local evaluation-set labelling tool (127.0.0.1 only).

Extract cache:
    python tools/label_tool/serve.py --extract --video clip.mp4 \\
        --segments segments.json --ball-frames ball_frames.json --tracks tracks.json
Serve:
    python tools/label_tool/serve.py --segments segments.json --ball-frames ball_frames.json

Labels are written atomically to the labels directory, with a timestamped backup of the
previous version before every overwrite. The manifest sent to the page never contains
pipeline names, OCR guesses or ball positions (ball positions are only in the marker
overlay images, shown on request).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = threading.Lock()

NEIGH = [-30, -20, -10, -5, 0, 5, 10, 20, 30]
BALL_OFFS = list(range(-10, 11))
SEQ_MAX = 48


class Config:
    def __init__(self, root=None, video=None, segments=None, ball_frames=None, tracks=None,
                 ball_dets=None, labels_dir=None, cache_dir=None, backups_dir=None,
                 fps=30000 / 1001, n_frames=None, width=1920, height=1080,
                 team_label="Team A", port=8783):
        self.root = os.path.abspath(root or os.getcwd())
        self.video = video
        self.segments = segments
        self.ball_frames = ball_frames
        self.tracks = tracks
        self.ball_dets = ball_dets
        self.labels_dir = os.path.abspath(labels_dir or os.path.join(self.root, "labels"))
        self.cache_dir = os.path.abspath(cache_dir or os.path.join(HERE, "cache"))
        self.backups_dir = os.path.abspath(backups_dir or os.path.join(HERE, "backups"))
        self.fps = float(fps)
        self.n_frames = n_frames
        self.width = int(width)
        self.height = int(height)
        self.team_label = team_label
        self.port = int(port)
        self.segment_labels = os.path.join(self.labels_dir, "segment_labels.json")
        self.ball_labels = os.path.join(self.labels_dir, "ball_labels.json")

    @property
    def labels(self):
        return {"segment": self.segment_labels, "ball": self.ball_labels}


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_sets(cfg):
    segs = json.load(open(cfg.segments)) if cfg.segments and os.path.exists(cfg.segments) else {"segments": []}
    balls = json.load(open(cfg.ball_frames)) if cfg.ball_frames and os.path.exists(cfg.ball_frames) else {"frames": []}
    return segs, balls


def extract(cfg):
    import cv2

    if not cfg.video or not os.path.exists(cfg.video):
        raise SystemExit("extract requires --video")
    t0 = time.time()
    cv2.setNumThreads(2)
    segdoc, balldoc = load_sets(cfg)
    segs, balls = segdoc.get("segments", []), balldoc.get("frames", [])
    cap_probe = cv2.VideoCapture(cfg.video)
    nfr = cfg.n_frames or int(cap_probe.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH) or cfg.width)
    height = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT) or cfg.height)
    cap_probe.release()

    boxes = {}
    if cfg.tracks and os.path.exists(cfg.tracks):
        tracks = json.load(open(cfg.tracks))
        m = {}
        for f in tracks["frames"]:
            fi = int(f.get("win_frame", f.get("frame", 0)))
            for t in f["tracks"]:
                m.setdefault(t["track_id"], {})[fi] = t["bbox"]
        boxes = m

    def track_boxes(s):
        if "boxes" in s:
            return {int(k): v for k, v in s["boxes"].items()}
        return boxes.get(s.get("track_id"), {})

    def box_at(tb, fi):
        for d in range(0, 45):
            for e in ((0,) if d == 0 else (-d, d)):
                if fi + e in tb:
                    return tb[fi + e], (d != 0)
        return None, True

    jobs = {}

    def add(fi, fn):
        if 0 <= fi < nfr:
            jobs.setdefault(fi, []).append(fn)

    os.makedirs(cfg.cache_dir, exist_ok=True)
    manifest = {
        "fps": cfg.fps, "segments": [], "ball": [],
        "source_video": os.path.basename(cfg.video),
        "width": width, "height": height, "team_label": cfg.team_label,
        "segments_file_sha256": sha_file(cfg.segments) if cfg.segments and os.path.exists(cfg.segments) else None,
        "ball_file_sha256": sha_file(cfg.ball_frames) if cfg.ball_frames and os.path.exists(cfg.ball_frames) else None,
    }

    def save(img, rel, q=90):
        p = os.path.join(cfg.cache_dir, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, q])

    def clamp_rect(cx, cy, w, h):
        w = min(w, width)
        h = min(h, height)
        x0 = int(round(cx - w / 2))
        y0 = int(round(cy - h / 2))
        x0 = max(0, min(width - int(w), x0))
        y0 = max(0, min(height - int(h), y0))
        return x0, y0, x0 + int(w), y0 + int(h)

    def tight(img, b):
        x1, y1, x2, y2 = b
        bw, bh = x2 - x1, y2 - y1
        px, py = max(8, 0.30 * bw), max(8, 0.12 * bh)
        X1, Y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
        X2, Y2 = int(min(width, x2 + px)), int(min(height, y2 + py))
        c = img[Y1:Y2, X1:X2]
        if c.size == 0:
            c = img
        s = 440.0 / c.shape[0]
        s = max(1.0, min(s, 6.0, 760.0 / c.shape[1]))
        if s > 1.0:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
        c = c.copy()
        ax1, ay1, ax2, ay2 = (x1 - X1) * s, (y1 - Y1) * s, (x2 - X1) * s, (y2 - Y1) * s
        L = max(10, int(0.18 * (ay2 - ay1)))
        col, th = (255, 0, 255), max(2, int(round(2 * s / 2)))
        for (cx_, cy_, dx, dy) in ((ax1, ay1, 1, 1), (ax2, ay1, -1, 1), (ax1, ay2, 1, -1), (ax2, ay2, -1, -1)):
            cx_, cy_ = int(round(cx_)), int(round(cy_))
            cv2.line(c, (cx_, cy_), (cx_ + dx * L, cy_), col, th, cv2.LINE_AA)
            cv2.line(c, (cx_, cy_), (cx_, cy_ + dy * L), col, th, cv2.LINE_AA)
        return c

    def wide(img, b, others):
        x1, y1, x2, y2 = b
        bh = y2 - y1
        ch = max(3.0 * bh, 330.0)
        cw = ch * 4 / 3
        X1, Y1, X2, Y2 = clamp_rect((x1 + x2) / 2, (y1 + y2) / 2, cw, ch)
        c = img[Y1:Y2, X1:X2].copy()
        for ob in others:
            cv2.rectangle(c, (int(ob[0] - X1), int(ob[1] - Y1)), (int(ob[2] - X1), int(ob[3] - Y1)), (255, 200, 0), 1, cv2.LINE_AA)
        cv2.rectangle(c, (int(x1 - X1) - 3, int(y1 - Y1) - 3), (int(x2 - X1) + 3, int(y2 - Y1) + 3), (255, 0, 255), 3, cv2.LINE_AA)
        s = 600.0 / c.shape[0]
        if s > 1.0:
            c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
        return c

    def overview(img, b):
        c = img.copy()
        x1, y1, x2, y2 = [int(v) for v in b]
        cv2.rectangle(c, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (255, 0, 255), 4, cv2.LINE_AA)
        cv2.drawMarker(c, ((x1 + x2) // 2, max(8, y1 - 22)), (255, 0, 255), cv2.MARKER_TRIANGLE_DOWN, 26, 4)
        return cv2.resize(c, (1280, 720), interpolation=cv2.INTER_AREA)

    allboxes = {}
    if cfg.tracks and os.path.exists(cfg.tracks):
        tracks = json.load(open(cfg.tracks))
        for f in tracks["frames"]:
            fi = int(f.get("win_frame", f.get("frame", 0)))
            allboxes[fi] = [t["bbox"] for t in f["tracks"]]

    for s in segs:
        sid = s["id"]
        tb = track_boxes(s)
        label_frames = s.get("label_frames") or [s["start"], (s["start"] + s["end"]) // 2, s["end"]]
        keys = []
        for role, fi in zip(("start", "middle", "end"), label_frames):
            k = {"role": role, "frame": fi, "tight": f"seg/{sid}/{role}_tight.jpg",
                 "wide": f"seg/{sid}/{role}_wide.jpg", "neigh": []}
            b, approx = box_at(tb, fi)
            k["box_from_nearby_frame"] = approx
            if b is None:
                b = [0, 0, width, height]

            def job(img, fi=fi, b=b, k=k):
                save(tight(img, b), k["tight"], 92)
                oth = [o for o in allboxes.get(fi, []) if list(o) != list(b)]
                save(wide(img, b, oth), k["wide"], 88)
            add(fi, job)
            for off in NEIGH:
                fj = fi + off
                if fj < 0 or fj >= nfr or off == 0:
                    continue
                rel = f"seg/{sid}/{role}_n{off:+d}.jpg"
                k["neigh"].append({"offset": off, "frame": fj, "src": rel})

                def njob(img, fj=fj, rel=rel, tb=tb):
                    bb, _ = box_at(tb, fj)
                    if bb is None:
                        bb = [0, 0, width, height]
                    oth = [o for o in allboxes.get(fj, []) if list(o) != list(bb)]
                    save(wide(img, bb, oth), rel, 86)
                add(fj, njob)
            keys.append(k)
        mid = label_frames[1]
        bm, _ = box_at(tb, mid)
        if bm is None:
            bm = [0, 0, width, height]
        ov = f"seg/{sid}/overview.jpg"
        add(mid, lambda img, bm=bm, ov=ov: save(overview(img, bm), ov, 85))
        span = s["end"] - s["start"] + 1
        step = max(1, -(-span // SEQ_MAX))
        seqf = sorted(set(list(range(s["start"], s["end"] + 1, step)) + [s["end"]]))
        seq = []
        for fj in seqf:
            rel = f"seg/{sid}/seq_{fj:05d}.jpg"
            seq.append({"frame": fj, "src": rel})
            if fj in label_frames:
                role = ("start", "middle", "end")[label_frames.index(fj)]
                seq[-1]["src"] = f"seg/{sid}/{role}_wide.jpg"
                continue

            def sjob(img, fj=fj, rel=rel, tb=tb):
                bb, _ = box_at(tb, fj)
                if bb is None:
                    bb = [0, 0, width, height]
                oth = [o for o in allboxes.get(fj, []) if list(o) != list(bb)]
                save(wide(img, bb, oth), rel, 84)
            add(fj, sjob)
        manifest["segments"].append({"id": sid, "start": s["start"], "end": s["end"],
                                     "n_frames": span, "keys": keys, "overview": ov,
                                     "overview_frame": mid, "seq": seq, "seq_step": step})

    ball_marks = {}
    if cfg.ball_dets and os.path.exists(cfg.ball_dets):
        ball_marks = {d["frame"]: d for d in json.load(open(cfg.ball_dets)).get("frames", [])}
    for bf in balls:
        fi = bf["frame"]
        item = {"id": bf["id"], "frame": fi, "frames": []}
        for off in BALL_OFFS:
            fj = fi + off
            if fj < 0 or fj >= nfr:
                continue
            clean = f"ball/{bf['id']}/f{fj:05d}.jpg"
            mark = f"ball/{bf['id']}/f{fj:05d}_m.jpg"
            item["frames"].append({"offset": off, "frame": fj, "src": clean, "marker_src": mark})

            def bjob(img, fj=fj, clean=clean, mark=mark):
                save(img, clean, 90)
                m = img.copy()
                d = ball_marks.get(fj)
                if d and d.get("ball"):
                    x, y = int(round(d["ball"][0])), int(round(d["ball"][1]))
                    cv2.circle(m, (x, y), 13, (0, 0, 0), 4, cv2.LINE_AA)
                    cv2.circle(m, (x, y), 13, (0, 255, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(m, "no ball marker on this frame", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5, cv2.LINE_AA)
                    cv2.putText(m, "no ball marker on this frame", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
                save(m, mark, 90)
            add(fj, bjob)
        manifest["ball"].append(item)

    print(f"planned: {len(jobs)} distinct source frames, {sum(len(v) for v in jobs.values())} outputs", flush=True)
    cap = cv2.VideoCapture(cfg.video)
    fi, done = 0, 0
    last = max(jobs) if jobs else -1
    while fi <= last:
        ok, img = cap.read()
        if not ok:
            print("video ended early at", fi)
            break
        for fn in jobs.get(fi, []):
            fn(img)
            done += 1
        fi += 1
    cap.release()
    manifest["extracted_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    manifest["extract_seconds"] = round(time.time() - t0, 1)
    json.dump(manifest, open(os.path.join(cfg.cache_dir, "manifest.json"), "w"))
    print(f"wrote {done} images; extraction took {manifest['extract_seconds']} s", flush=True)


def empty_doc(cfg, kind):
    src = cfg.segments if kind == "segment" else cfg.ball_frames
    sha = sha_file(src) if src and os.path.exists(src) else None
    return {"set": os.path.basename(src) if src else kind, "set_file_sha256": sha, "kind": kind,
            "labels": {}, "last_viewed": None, "updated_at": None}


def read_labels(cfg, kind):
    p = cfg.labels[kind]
    if not os.path.exists(p):
        return empty_doc(cfg, kind)
    return json.load(open(p))


def atomic_write(cfg, kind, doc, backup=True):
    p = cfg.labels[kind]
    os.makedirs(cfg.labels_dir, exist_ok=True)
    os.makedirs(cfg.backups_dir, exist_ok=True)
    if backup and os.path.exists(p):
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        shutil.copy2(p, os.path.join(cfg.backups_dir, f"{os.path.basename(p)[:-5]}.{ts}.json"))
    fd, tmp = tempfile.mkstemp(dir=cfg.labels_dir, prefix="." + os.path.basename(p), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(doc, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, p)


def valid_ids(cfg, kind):
    segdoc, balldoc = load_sets(cfg)
    if kind == "segment":
        return {s["id"] for s in segdoc.get("segments", [])}
    return {b["id"] for b in balldoc.get("frames", [])}


def validate(cfg, kind, lab):
    if kind == "segment":
        unr = bool(lab.get("unreadable"))
        num = lab.get("shirt_number")
        if unr:
            num = None
        else:
            if num is None or not str(num).isdigit() or not (1 <= len(str(num)) <= 3):
                return "shirt number must be 1-3 digits, or mark unreadable"
            num = str(int(str(num)))
        team_flag = lab.get("team_a_outfield", lab.get("home_outfield"))
        if not isinstance(team_flag, bool):
            return "answer team A outfield player yes or no"
        if not isinstance(lab.get("one_person"), bool):
            return "answer one person throughout yes or no"
        return {"shirt_number": num, "unreadable": unr, "team_a_outfield": team_flag,
                "one_person": lab["one_person"], "note": str(lab.get("note") or "")[:1000]}
    st = lab.get("status")
    if st not in ("visible", "not_visible", "occluded", "off_frame"):
        return "click the ball or mark not visible, occluded or off-frame"
    out = {"status": st, "x": None, "y": None, "note": str(lab.get("note") or "")[:1000]}
    if st == "visible":
        try:
            x, y = float(lab["x"]), float(lab["y"])
        except Exception:
            return "visible ball needs a clicked position"
        if not (0 <= x <= cfg.width and 0 <= y <= cfg.height):
            return "position outside the frame"
        out["x"], out["y"] = round(x, 1), round(y, 1)
    return out


def make_handler(cfg):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            sys.stderr.write("%s %s\n" % (self.log_date_time_string(), fmt % a))

        def send(self, code, body, ctype="application/json", cache=False):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path in ("/", "/index.html"):
                return self.send(200, open(os.path.join(HERE, "index.html"), "rb").read(), "text/html; charset=utf-8")
            if path == "/api/manifest":
                mp = os.path.join(cfg.cache_dir, "manifest.json")
                if not os.path.exists(mp):
                    return self.send(500, {"error": "cache missing: run serve.py --extract first"})
                m = json.load(open(mp))
                stale = False
                if cfg.segments and os.path.exists(cfg.segments) and m.get("segments_file_sha256"):
                    stale = stale or m.get("segments_file_sha256") != sha_file(cfg.segments)
                if cfg.ball_frames and os.path.exists(cfg.ball_frames) and m.get("ball_file_sha256"):
                    stale = stale or m.get("ball_file_sha256") != sha_file(cfg.ball_frames)
                m["stale"] = stale
                m.setdefault("team_label", cfg.team_label)
                m.setdefault("width", cfg.width)
                m.setdefault("height", cfg.height)
                return self.send(200, m)
            if path == "/api/labels":
                with LOCK:
                    return self.send(200, {k: read_labels(cfg, k) for k in cfg.labels})
            if path.startswith("/cache/"):
                rel = os.path.normpath(path[len("/cache/"):])
                fp = os.path.join(cfg.cache_dir, rel)
                cache_root = os.path.abspath(cfg.cache_dir)
                if rel.startswith("..") or not os.path.abspath(fp).startswith(cache_root) or not os.path.isfile(fp):
                    return self.send(404, {"error": "not found"})
                return self.send(200, open(fp, "rb").read(), "image/jpeg", cache=True)
            return self.send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self.send(400, {"error": "bad json"})
            kind = body.get("kind")
            if kind not in cfg.labels:
                return self.send(400, {"error": "kind must be segment or ball"})
            with LOCK:
                doc = read_labels(cfg, kind)
                if path == "/api/label":
                    iid = body.get("id")
                    if iid not in valid_ids(cfg, kind):
                        return self.send(400, {"error": "unknown id"})
                    if body.get("delete"):
                        doc["labels"].pop(iid, None)
                    else:
                        v = validate(cfg, kind, body.get("label") or {})
                        if isinstance(v, str):
                            return self.send(400, {"error": v})
                        v["labelled_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                        doc["labels"][iid] = v
                elif path == "/api/position":
                    doc["last_viewed"] = body.get("id")
                else:
                    return self.send(404, {"error": "not found"})
                doc["updated_at"] = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                atomic_write(cfg, kind, doc, backup=(path == "/api/label"))
                return self.send(200, {"ok": True, "doc": doc})

    return Handler


def bind_server(cfg):
    port = cfg.port
    for p in range(cfg.port, cfg.port + 20):
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", p))
            s.close()
            port = p
            break
        except OSError:
            s.close()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(cfg))
    return srv, port


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--video", default=None)
    ap.add_argument("--segments", default=None)
    ap.add_argument("--ball-frames", dest="ball_frames", default=None)
    ap.add_argument("--tracks", default=None)
    ap.add_argument("--ball-dets", dest="ball_dets", default=None)
    ap.add_argument("--labels-dir", dest="labels_dir", default=None)
    ap.add_argument("--cache-dir", dest="cache_dir", default=None)
    ap.add_argument("--backups-dir", dest="backups_dir", default=None)
    ap.add_argument("--fps", type=float, default=30000 / 1001)
    ap.add_argument("--n-frames", dest="n_frames", type=int, default=None)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--team-label", dest="team_label", default="Team A")
    ap.add_argument("--port", type=int, default=8783)
    return ap.parse_args(argv)


def config_from_args(a):
    return Config(
        root=a.root, video=a.video, segments=a.segments, ball_frames=a.ball_frames,
        tracks=a.tracks, ball_dets=a.ball_dets, labels_dir=a.labels_dir, cache_dir=a.cache_dir,
        backups_dir=a.backups_dir, fps=a.fps, n_frames=a.n_frames, width=a.width, height=a.height,
        team_label=a.team_label, port=a.port,
    )


def main(argv=None):
    a = parse_args(argv)
    cfg = config_from_args(a)
    if a.extract:
        return extract(cfg)
    srv, port = bind_server(cfg)
    print(f"Labelling tool: http://localhost:{port}/   (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
