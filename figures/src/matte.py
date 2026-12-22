"""Matte, ChimeraX-like PyMOL render style: soft diffuse lighting
without specular highlights, no shadows, thin dark silhouette outlines, white background, colours slightly desaturated. Shared by
prep_d1.py (S6D), prep_d1_overlay.py (Fig 3C) and prep_pocket.py (Fig 3D)."""
import colorsys

DESAT = 0.18                 # fraction of saturation removed from every palette colour at render time (the palette itself is unchanged)


def desat(hex_, f=DESAT):
    """'#rrggbb' -> [r, g, b] in 0..1 with the HLS saturation reduced by the fraction f."""
    r, g, b = (int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return list(colorsys.hls_to_rgb(h, l, s * (1 - f)))


def apply(cmd, outline_gain=0.10, outline_color="grey15"):
    """Lighting and outline settings; call after cmd.reinitialize() / before loading."""
    cmd.bg_color("white"); cmd.set("ray_opaque_background", 0); cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0); cmd.set("depth_cue", 0); cmd.set("ray_trace_fog", 0)
    cmd.set("specular", 0); cmd.set("spec_reflect", 0); cmd.set("spec_direct", 0); cmd.set("spec_count", 0)
    cmd.set("light_count", 2)                        # one positional light besides the camera light: soft, few gradients
    cmd.set("ambient", 0.62); cmd.set("direct", 0.32); cmd.set("reflect", 0.08)
    cmd.set("ambient_occlusion_mode", 1); cmd.set("ambient_occlusion_scale", 15.0); cmd.set("ambient_occlusion_smooth", 10)
    cmd.set("ray_trace_mode", 1); cmd.set("ray_trace_color", outline_color); cmd.set("ray_trace_gain", outline_gain)
    cmd.set("cartoon_fancy_helices", 1); cmd.set("cartoon_smooth_loops", 1); cmd.set("cartoon_discrete_colors", 1)
