"""Render in a fresh fontconfig process, preserving source bytes and the actual resolved faces."""

from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

from .core import file_hash, require


def pixel_hash(im):
    return hashlib.sha256(f"{im.width}x{im.height}:".encode() + im.convert("RGB").tobytes()).hexdigest()


def edge_margin(im, region):
    pixels = im.convert("L").crop(tuple(region))
    box = pixels.point(lambda v: 255 if v < 150 else 0).getbbox()
    return box[0] if box else None


def render_asset(row, destination):
    from PIL import Image, __version__

    source = Path(row.get("raster") or row["svg"])
    require(file_hash(source) == row["original_sha"], "publisher original digest differs")
    faces = []
    if row.get("raster"):
        with Image.open(source) as src:
            im = src.convert("RGB")
        engine = "Pillow " + __version__
    else:
        require(row.get("fonts"), "SVG requires declared font resolution")
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            fonts = folder / "fonts"
            fonts.mkdir()
            conf = ET.Element("fontconfig")
            ET.SubElement(conf, "dir").text = str(fonts)
            ET.SubElement(conf, "cachedir").text = str(folder / "cache")
            for i, face in enumerate(row["fonts"]):
                path = Path(face["path"]).resolve()
                require(
                    face["class"] in ("publisher", "local_equivalent", "fallback")
                    and file_hash(path) == face["sha256"],
                    "font unavailable or digest differs",
                )
                (fonts / (str(i) + path.suffix)).symlink_to(path)
                alias = ET.SubElement(conf, "alias")
                ET.SubElement(alias, "family").text = face["requested"]
                ET.SubElement(ET.SubElement(alias, "prefer"), "family").text = face["family"]
            config = folder / "fonts.conf"
            ET.ElementTree(conf).write(config, encoding="utf-8")
            env = dict(os.environ, FONTCONFIG_FILE=str(config))
            for face in row["fonts"]:
                fmt = "%{family}\n%{file}"
                match = subprocess.check_output(
                    [
                        "fc-match",
                        "--format",
                        fmt,
                        face["requested"] + ":style=" + face.get("style", "Regular"),
                    ],
                    env=env,
                    text=True,
                )
                family, path = match.split("\n")
                require(file_hash(path) == face["sha256"], "fontconfig did not select the locked face")
                faces.append(
                    dict(
                        requested=face["requested"],
                        resolved=family,
                        sha256=face["sha256"],
                        kind=face["class"],
                        style=face.get("style", "Regular"),
                    )
                )
            temp = folder / "render.png"
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("svg_native.py")),
                    str(source),
                    str(temp),
                ],
                env=env,
                check=True,
            )
            with Image.open(temp) as src:
                im = src.convert("RGB")
        engine = (
            "librsvg "
            + subprocess.check_output(["pkg-config", "--modversion", "librsvg-2.0"], text=True).strip()
            if shutil_which_pkg()
            else "librsvg " + library_id()
        )
    require(list(im.size) == row["viewport"], "viewport mismatch")
    margins = [edge_margin(im, p["box"]) for p in row.get("edge_checks", [])]
    require(
        all(m is not None and m >= p["minimum"] for m, p in zip(margins, row.get("edge_checks", []))),
        "clipped or missing label",
    )
    from tempfile import NamedTemporaryFile

    destination = Path(destination)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as f:
        staged = Path(f.name)
        if row.get("raster"):
            with source.open("rb") as original:
                shutil.copyfileobj(original, f)
        else:
            im.save(f, format="PNG")
        f.flush()
        os.fsync(f.fileno())
    try:
        if row.get("raster"):
            require(file_hash(staged) == row["original_sha"], "publisher raster changed during staging")
        if destination.exists():
            require(file_hash(staged) == file_hash(destination), "published render differs")
        else:
            os.link(staged, destination)
    finally:
        staged.unlink()
    return dict(
        original=str(source),
        image=str(destination),
        image_sha=file_hash(destination),
        pixel_sha=pixel_hash(im),
        viewport=list(im.size),
        original_sha=row["original_sha"],
        revision=row["revision"],
        fonts=faces,
        renderer=engine,
        left_margins=margins,
    )


def shutil_which_pkg():
    return (
        shutil.which("pkg-config")
        and subprocess.run(["pkg-config", "--exists", "librsvg-2.0"]).returncode == 0
    )


def library_id():
    import ctypes as C

    lib = C.CDLL("librsvg-2.so.2")
    return ".".join(
        str(C.c_uint.in_dll(lib, "rsvg_" + k + "_version").value) for k in ("major", "minor", "micro")
    )
