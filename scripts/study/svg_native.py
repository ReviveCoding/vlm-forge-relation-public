"""Rasterize the complete publisher SVG at its natural size in CSS pixels at 96 dpi."""

import ctypes as C
from pathlib import Path

Ptr = C.c_void_p


class Dimensions(C.Structure):
    _fields_ = [("width", C.c_int), ("height", C.c_int), ("em", C.c_double), ("ex", C.c_double)]


def bind(lib, name, args, result):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


rsvg = C.CDLL("librsvg-2.so.2")
cairo = C.CDLL("libcairo.so.2")
gobj = C.CDLL("libgobject-2.0.so.0")
new = bind(rsvg, "rsvg_handle_new_from_data", [C.c_char_p, C.c_size_t, Ptr], Ptr)
dpi = bind(rsvg, "rsvg_handle_set_dpi", [Ptr, C.c_double], None)
dims = bind(rsvg, "rsvg_handle_get_dimensions", [Ptr, C.POINTER(Dimensions)], None)
surface = bind(cairo, "cairo_image_surface_create", [C.c_int, C.c_int, C.c_int], Ptr)
context = bind(cairo, "cairo_create", [Ptr], Ptr)
color = bind(cairo, "cairo_set_source_rgb", [Ptr, C.c_double, C.c_double, C.c_double], None)
paint = bind(cairo, "cairo_paint", [Ptr], None)
draw = bind(rsvg, "rsvg_handle_render_cairo", [Ptr, Ptr], C.c_int)
encode = bind(cairo, "cairo_surface_write_to_png", [Ptr, C.c_char_p], C.c_int)
release = bind(gobj, "g_object_unref", [Ptr], None)
drop_context = bind(cairo, "cairo_destroy", [Ptr], None)
drop_surface = bind(cairo, "cairo_surface_destroy", [Ptr], None)


def convert(src, dst):
    data = src.read_bytes()
    handle = new(data, len(data), None)
    if not handle:
        raise ValueError("SVG parse")
    try:
        dpi(handle, 96.0)
        d = Dimensions()
        dims(handle, C.byref(d))
        if not (0 < d.width <= 4096 and 0 < d.height <= 4096):
            raise ValueError("SVG viewport")
        s = surface(0, d.width, d.height)
        c = context(s)
        try:
            color(c, 1, 1, 1)
            paint(c)
            if not draw(handle, c) or encode(s, str(dst).encode()):
                raise ValueError("SVG draw")
        finally:
            drop_context(c)
            drop_surface(s)
    finally:
        release(handle)
    return d.width, d.height


if __name__ == "__main__":
    import sys

    convert(Path(sys.argv[1]), Path(sys.argv[2]))
