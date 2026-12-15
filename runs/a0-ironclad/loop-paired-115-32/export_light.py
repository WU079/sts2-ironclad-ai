"""Re-export the pilot weights with a reduced correction for elite/boss encounters and check all three nets."""
import base64
import gzip
import json
import os
import shlex
import sys
from pathlib import Path

import onnx
import torch

HERE = Path(__file__).resolve().parent
RUN = HERE.parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "spire-zero" / "learn"))
import common
from combat import data, export, report, spec
from combat.net import Net, LoopNet, Batch, loss

PILOT = RUN / "loop-pilot-115"
NAME = "c-loop-light-115"
STRENGTH = 0.25
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ["STS2_GAME_VERSION"] = "v0.115.0"


def load(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def batches(samples, tables):
    index = {k: {token: i for i, token in enumerate(ids)} for k, ids in tables.items()}
    for i in range(0, len(samples), 256):
        part = samples[i:i+256]
        yield part, Batch(part, index, DEVICE)


def compare(nets, samples, tables):
    scores = []
    for part, b in batches(samples, tables):
        args = b.inputs()
        inputs = args[spec.INPUTS.index("context")]
        light = nets["light"]
        mask = (light.boss[inputs] | light.elite[inputs]).any(1)
        assert mask.tolist() == [s["room"] in ("Elite", "Boss") for s in part]
        output = {name: net(*args) for name, net in nets.items()}
        for base, adjusted in zip(output["control"], output["light"], strict=True):
            assert torch.equal(base[~mask], adjusted[~mask])
        errors = {tag: loss(out, b).tolist() for tag, out in output.items()}
        scores.extend((s["room"], {tag: col[i] for tag, col in errors.items()}) for i, s in enumerate(part))
    result = {"runs": len({s["key"] for s in samples}), "loss": {}}
    for room in ("all", "Monster", "Elite", "Boss"):
        rows = [values for r, values in scores if room == "all" or room == r]
        result["loss"][room] = {"round_starts": len(rows), **{
            tag: sum(row[tag] for row in rows) / len(rows) for tag in nets
        }}
    return result


@torch.no_grad()
def main():
    pilot = load(PILOT / "c-loop-115.json.gz")
    control = load(RUN / "deploy-2177/c-ours-2177-reg.json.gz")
    tables = pilot["vocab"]
    assert control["vocab"] == tables and pilot["trained"]["init"] == control["name"]
    sizes = {k: len(v) for k, v in tables.items()}
    nets = {"control": Net(sizes), "loop": LoopNet(tables, 0), "light": LoopNet(tables, 0, hard_strength=STRENGTH)}
    for tag, net in nets.items():
        net.load_state_dict(export.weights(control if tag == "control" else pilot, net))
        net.eval()
    base = dict(nets["control"].named_parameters())
    light = nets["light"]
    assert all(torch.equal(p, base[k]) for k, p in light.named_parameters() if not k.startswith("loop."))
    assert all(torch.equal(p, dict(nets["loop"].named_parameters())[k]) for k,p in light.named_parameters())
    for net in nets.values():
        net.to(DEVICE)
    dotnet = ROOT / ".local/dotnet/dotnet.exe"
    enc = common.Encoder(shlex.join([
        dotnet.as_posix() if dotnet.is_file() else "dotnet",
        (ROOT / "spire-zero/src/Sts2Ai.SimWorker/bin/Release/net9.0/Sts2Ai.SimWorker.dll").as_posix(),
        "encode",
    ]))
    try:
        print("Checking 64 saved runs on", DEVICE, flush=True)
        test, skipped = data.read(*common.lists(str(RUN / "pimc-teacher-115-test")), enc)
        assert not skipped
        check = compare(nets, test, tables)
        assert check["runs"] == 64
        print(check, flush=True)
        print("Recomputing validation metrics and simulator check states", flush=True)
        samples, skipped = data.read(*common.train_lists(str(RUN / "pimc-teacher-115")), enc)
        assert not skipped
    finally:
        enc.close()
    train = [s for s in samples if not data.held_out(s["run"])]
    valid = [s for s in samples if data.held_out(s["run"])]
    assert not ({s["run"] for s in samples} & {s["run"] for s in test})
    assert len(valid) == pilot["fit"]["held_out_samples"]
    kept = [s for s in valid if "obs" in s]
    assert kept
    fit = {k: pilot["fit"][k] for k in ("env", "runs", "held_out_runs", "samples", "held_out_samples", "vocab")}
    fit.update(report.summary(light, valid, (b for _,b in batches(valid,tables)), train))
    fit["held_out_loss_by_env"] = {
        pilot["env"]: sum(loss(light(*b.inputs()), b).sum().item() for _, b in batches(valid, tables)) / len(valid)
    }
    trained = pilot["trained"]
    trained["settings"].update(hard_strength=STRENGTH, ordinary_steps=0, elite_steps=2, boss_steps=4)
    trained.update(reexport_of=pilot["name"], additional_epochs=0)
    result = export.net_file(NAME, pilot["env"], tables, light, kept, fit, trained["seed"], trained)
    onnx.checker.check_model(onnx.load_from_string(base64.b64decode(result["onnx"])))
    stored = export.weights(result, light)
    assert all(torch.equal(p, stored[k]) for k, p in light.named_parameters())
    payload = (json.dumps(result) + "\n").encode()
    compressed = gzip.compress(payload, compresslevel=6, mtime=0)
    assert gzip.decompress(compressed) == payload
    total = len(compressed) + (RUN / "deploy-2177/f-ours-2177.json.gz").stat().st_size + (RUN / "v-ours-r2c-mix2177.json").stat().st_size
    assert total < 30_000_000
    print("total deployment bytes", total, "self tests", len(result["tests"]), "valid loss", fit["held_out_loss_by_env"])
    (HERE / "offline-check.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    (HERE / (NAME + "-rebuild.json")).write_bytes(payload)
    (HERE / (NAME + "-rebuild.json.gz")).write_bytes(compressed)


if __name__ == "__main__":
    main()
