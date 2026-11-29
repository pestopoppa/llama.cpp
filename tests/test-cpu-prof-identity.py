"""Check real model-free ON/OFF, graph publication, and strict EVAL v2 readers."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run_cases(root, binary, expected_dso):
    cases = (
        ("off", 4, None),
        ("on", 4, None),
        ("limited", 2, None),
        ("cap", 4, "TOY_CAP"),
        ("malformed", 4, "TOY_UNTERMINATED"),
        ("solo-off", 4, "TOY_SOLO"),
        ("solo-one", 1, "TOY_SOLO"),
        ("solo-two", 2, "TOY_SOLO"),
        ("solo-four", 4, "TOY_SOLO"),
        ("solo-disabled", 4, "TOY_SOLO"),
    )
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("GGML_CPU_PROF", "GGML_TINY_SOLO", "TOY_"))
    }
    for label, limit, knob in cases:
        env = {
            **environment,
            "OMP_DYNAMIC": "FALSE",
            "OMP_THREAD_LIMIT": str(limit),
            "GGML_CPU_PROF_EVAL_FILE": str(root / f"{label}.eval.tsv"),
            "GGML_CPU_PROF_GRAPH_SPANS": str(root / f"{label}.graph.tsv"),
            "GGML_CPU_PROF_SERVER_SPANS": str(root / f"{label}.server.tsv"),
        }
        if label not in ("off", "solo-off"):
            env["GGML_CPU_PROF"] = "1"
        if label == "solo-disabled":
            env["GGML_TINY_SOLO"] = "0"
        if knob:
            env[knob] = "1"
        run = subprocess.run([binary], env=env, text=True, capture_output=True, timeout=15)
        if run.returncode:
            raise RuntimeError(f"{label} returned {run.returncode}\n{run.stdout}\n{run.stderr}")
        seen = [line.removeprefix("cpu_dso=") for line in run.stderr.splitlines()
                if line.startswith("cpu_dso=")]
        assert len(seen) == 1 and Path(seen[0]).resolve() == expected_dso, (label, seen, expected_dso)
        (root / f"{label}.stdout").write_text(run.stdout)


def rows(path):
    return [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]

def output(root, name):
    return rows(root / f"{name}.stdout")

def evals(root, name, count):
    data = rows(root / f"{name}.eval.tsv")
    assert data[-1] == ["T", "0", str(count)], data[-1]
    evaluations = [line for line in data if line[0] == "E"]
    assert len(evaluations) == count
    assert all(len(rec) == 12 for rec in evaluations)
    return data, evaluations

def spans(root, name, kind):
    data = rows(root / f"{name}.{kind}.tsv")
    assert data[-1] == ["T", "0", "5"]
    assert len(data) == 6
    return data[:-1]

def validate_solo(root):
    baseline, = output(root, "solo-off")
    assert not (root / "solo-off.eval.tsv").exists()
    for label, workers, indexes in (
        ("solo-one", 1, {0, 1, 2}),
        ("solo-two", 2, {0, 2}),
        ("solo-four", 4, {0, 2}),
        ("solo-disabled", 4, {0, 1, 2}),
    ):
        data, (evaluation,) = evals(root, label, 1)
        out, = output(root, label)
        assert out == [str(workers), *baseline[1:]]
        assert evaluation[5] == str(workers)
        delta, = [line for line in data if line[0] == "W"]
        times = [tuple(map(int, entry.split(":"))) for entry in delta[1:]]
        assert {index for index, _, _ in times} == indexes
        assert all(wall >= 100 and wall >= compute for _, wall, compute in times)
        assert [sum(row[i] for row in times) for i in (1, 2)] == list(map(int, evaluation[8:10]))


def validate(root):
    validate_solo(root)
    for name, expected_nth in (("on", 4), ("limited", 2)):
        data, seen = evals(root, name, 5)
        observed = output(root, name)
        graph, server = spans(root, name, "graph"), spans(root, name, "server")
        assert [entry[3] for entry in seen[:2]] == [seen[0][3]] * 2
        assert len({rec[3] for rec in seen}) == 4
        for e, out, g, s in zip(seen, observed, graph, server, strict=True):
            assert e[2] == "1"
            assert e[5] == out[1] == str(expected_nth)
            assert e[11] == "0"  # Executing OMP preparer thread index.
            opened, last, prep = int(e[6]), int(e[7]), int(e[10])
            assert 0 <= prep and opened <= min(map(int, out[5:])) <= last
            assert g[2] == s[2] and int(s[5]) <= int(g[5]) <= opened <= last <= int(g[6]) <= int(s[6])
        assert any(int(e[10]) > 0 for e in seen)
        by_key = {}
        for rec in data:
            if rec[0] == "S":
                current = rec[1]
                by_key[current] = []
            elif rec[0] == "A":
                by_key[current].append(rec)
        assert any(rec[5] == "4" and rec[-1] == "input-view" for rec in by_key[seen[2][3]])
        def bases(records):
            return [rec[4] for rec in records if rec[3] == "1" and rec[-1] == "base"]
        assert len(set(bases(by_key[seen[0][3]]))) == 1
        assert len(set(bases(by_key[seen[3][3]]))) == 2
        assert [out[0:1] + out[2:5] for out in observed] == [out[0:1] + out[2:5] for out in output(root, "off")]
    assert not any((root / f"off.{kind}.tsv").exists() for kind in ("eval", "graph", "server"))
    for name, reason in (("cap", "topology_scratch_cap"), ("malformed", "unterminated_tensor_name")):
        data = rows(root / f"{name}.eval.tsv")
        assert data[-2:] == [["X", reason], ["T", "1", "0"]], data[-2:]
    print(json.dumps({"models": 0, "diagnostic_eval": "pass", "actual_nth": [4, 2],
                      "preparer": 0, "no_worker_before_publication": True,
                      "output_parity": True, "identity": "stable and view-aware",
                      "known_refusals": ["descriptor cap", "unterminated name"]}))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this fixture with assertions enabled")
    with tempfile.TemporaryDirectory(prefix="test-cpu-prof-identity-") as tmp:
        root = Path(tmp)
        run_cases(root, sys.argv[1], Path(sys.argv[2]).resolve())
        validate(root)
