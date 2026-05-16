#!/usr/bin/env python3
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
TEST = ROOT / "test"


def run(*args):
    subprocess.run(args, check=True)


def main():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        orax = tmp / "tiny.orax"
        placement = tmp / "placement.out"
        placed_def = tmp / "placed.def"
        segments = tmp / "segments.txt"
        routed_def = tmp / "routed.def"

        run(
            "python3",
            str(SCRIPTS / "def_to_openroad_gpu.py"),
            "--def",
            str(TEST / "tiny.def"),
            "--lef",
            str(TEST / "tiny.lef"),
            "--out",
            str(orax),
        )
        assert orax.exists() and orax.stat().st_size > 0

        placement.write_text(
            "# cell_id name x y orient\n"
            "0 U0 800 0 N\n"
            "1 U1 1600 800 FS\n",
            encoding="utf-8",
        )
        run(
            "python3",
            str(SCRIPTS / "openroad_gpu_to_def.py"),
            "--input-def",
            str(TEST / "tiny.def"),
            "--placement",
            str(placement),
            "--output-def",
            str(placed_def),
        )
        placed_text = placed_def.read_text(encoding="utf-8")
        assert "+ PLACED ( 800 0 ) N" in placed_text
        assert "+ PLACED ( 1600 800 ) FS" in placed_text

        segments.write_text(
            "net N_OUT\n"
            "wire metal1 1000 1000 1800 1000\n"
            "via M1_M2 1800 1000 metal1 metal2\n"
            "wire metal2 1800 1000 1800 1400\n"
            "endnet\n",
            encoding="utf-8",
        )
        run(
            "python3",
            str(SCRIPTS / "route_segments_to_def.py"),
            "--input-def",
            str(placed_def),
            "--segments",
            str(segments),
            "--output-def",
            str(routed_def),
        )
        routed_text = routed_def.read_text(encoding="utf-8")
        assert "ROUTED metal1" in routed_text
        assert "M1_M2" in routed_text


if __name__ == "__main__":
    main()
