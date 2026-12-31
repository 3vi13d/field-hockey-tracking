"""Extract home-kit colour samples and jersey reads once for a game.

Usage:
  extract_home_kit.py [--run-chain GAME --chain-config CONFIG] RULES_ARGS --umpire UMPIRE_ARGS

RULES_ARGS and UMPIRE_ARGS are the same arguments accepted by rules_umpire.py; --drawn must
be the output of the game's earlier pipeline stages. With --run-chain, this script first runs
the bundled chain for GAME and uses its drawn output. The stored input is written to a new
home_kit_cache_<timestamp> folder. Use the printed game_config.json as the game config, or pass the
.pkl file to rules_umpire.py with --home-kit-cache.
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    opts = {}
    while argv and argv[0] in ("--run-chain", "--chain-config"):
        if len(argv) < 2:
            raise SystemExit(f"{argv[0]} requires a value")
        opts[argv[0]] = argv[1]
        argv = argv[2:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv else 2
    if bool("--run-chain" in opts) != bool("--chain-config" in opts):
        raise SystemExit("--run-chain and --chain-config must be used together")

    root = os.path.abspath(argv[0])
    sys.path.insert(0, root)
    import safe_output as wg
    import rules_umpire as ru
    import pickle

    while True:
        try:
            run = wg.new_run_dir(root, "home_kit_cache")
            break
        except FileExistsError:
            time.sleep(0.2)
    wg.set_run_dir(run)
    start = time.perf_counter()

    if "--run-chain" in opts:
        game = opts["--run-chain"]
        chain = os.path.join(os.path.dirname(HERE), "chain", "run_name_drop_kit.py")
        if not os.path.isfile(chain):
            raise SystemExit(f"bundled chain not found: {chain}. Pass --drawn from the earlier pipeline instead.")
        env = dict(os.environ, FHT_RUN_DIR=run)
        env.pop("FHT_OVERWRITE", None)
        subprocess.run([sys.executable, "-B", chain, root, game, os.path.abspath(opts["--chain-config"])],
                       cwd=root, env=env, check=True)
        drawn = os.path.join(run, f"dup3sd_b_{game}.pkl")
        cut = argv.index("--umpire") if "--umpire" in argv else len(argv)
        if "--drawn" in argv[:cut]:
            argv[argv.index("--drawn") + 1] = drawn
        else:
            argv[cut:cut] = ["--drawn", drawn]

    paths = {}

    def save(data):
        name = data["game"]
        path = os.path.join(run, f"{name}_home_kit_cache.pkl")
        wg.set_run_dir(run)
        wg.dump_pickle(data, path, protocol=pickle.HIGHEST_PROTOCOL)
        configs = [argv[i + 1] for i, a in enumerate(argv[:-1]) if a == "--game-config"]
        if configs:
            with open(os.path.join(root, configs[0])) as f:
                cfg = json.load(f)
            cfg["home_kit_cache"] = path
            cp = os.path.join(run, "game_config.json")
            wg.dump_json(cfg, cp, indent=1)
            paths["config"] = cp
        if "--run-chain" in opts:
            with open(opts["--chain-config"]) as f:
                chain_cfg = json.load(f)
            chain_cfg["home_kit_cache"] = path
            cp = os.path.join(run, "chain_config.json")
            wg.dump_json(chain_cfg, cp, indent=1)
            paths["chain_config"] = cp
        paths["cache"] = path

    os.chdir(root)
    ru.main(argv, extract_home_kit=save)
    if "cache" not in paths:
        raise SystemExit("extraction did not produce a cache")
    print("CACHE", paths["cache"])
    if "config" in paths:
        print("GAME_CONFIG", paths["config"])
    if "chain_config" in paths:
        print("CHAIN_CONFIG", paths["chain_config"])
    print("EXTRACTION_SECONDS", round(time.perf_counter() - start, 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
