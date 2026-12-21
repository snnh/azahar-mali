// Copyright 2022-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.
//
// EASU implementation adapted from AMD FidelityFX Super Resolution 1.0 (ffx_fsr1.h).
// FidelityFX FSR1 is Copyright (c) 2021 Advanced Micro Devices, Inc. and is
// distributed under the MIT license; see misc/licenses/fidelityfx-fsr1.txt.

#version 450 core
#extension GL_ARB_separate_shader_objects : enable

layout (location = 0) in vec2 frag_tex_coord;
layout (location = 0) out vec4 color;

layout (push_constant, std140) uniform DrawInfo {
    mat4 modelview_matrix;
    vec4 i_resolution;
    vec4 o_resolution;
    int screen_id_l;
    int screen_id_r;
    int layer;
    int reverse_interlaced;
    float upscaling_strength;
    int upscaling_screen;
};

layout (set = 0, binding = 0) uniform sampler2D screen_textures[3];

vec4 LoadScreen(int screen_id, vec2 uv) {
#ifdef ARRAY_DYNAMIC_INDEX
    return texture(screen_textures[screen_id], uv);
#else
    switch (screen_id) {
    case 0:
        return texture(screen_textures[0], uv);
    case 1:
        return texture(screen_textures[1], uv);
    case 2:
        return texture(screen_textures[2], uv);
    default:
        return vec4(0.0);
    }
#endif
}

// EASU tap accumulation (edge adaptive spatial upsampling).
void FsrEasuTapF(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob,
                 float clp, vec3 c) {
    vec2 v = vec2(dot(off, dir), dot(off, vec2(-dir.y, dir.x)));
    v *= len;
    float d2 = min(dot(v, v), clp);

    // Approximation of the Lanczos-2 window without sin()/sqrt().
    float wB = 0.4 * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = 1.5625 * wB - 0.5625;
    float w = wB * wA;

    aC += c * w;
    aW += w;
}

// Accumulate edge direction and length for one bilinear quadrant.
void FsrEasuSetF(inout vec2 dir, inout float len, float w, float lA, float lB, float lC,
                 float lD, float lE) {
    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = lenX > 1.0e-6 ? clamp(abs(dirX) / lenX, 0.0, 1.0) : 0.0;
    lenX *= lenX;
    len += lenX * w;

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = lenY > 1.0e-6 ? clamp(abs(dirY) / lenY, 0.0, 1.0) : 0.0;
    lenY *= lenY;
    len += lenY * w;
}

vec4 FsrEasuScreen(int screen_id, vec2 uv, vec4 i_resolution) {
    vec2 src_size = i_resolution.xy;
    vec2 inv_size = i_resolution.zw;
    ivec2 max_coord = ivec2(int(src_size.x) - 1, int(src_size.y) - 1);

    // Convert the interpolated texture coordinate to full source pixel coordinates.
    // The source viewport may cover the whole texture or a sub-rectangle of it.
    vec2 pp = uv * src_size - 0.5;
    vec2 fp = floor(pp);
    pp -= fp;
    ivec2 base = ivec2(fp);

    // 12-tap kernel, ordered around the centre tap f:
    //     b c
    //   e f g h
    //   i j k l
    //     n o
    // Sample at the center of each source texel through the normal sampler so
    // clamp-to-edge also works when the screen is a 1x1 LCD fill texture.
    vec4 bC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(0, -1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 cC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(1, -1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 eC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(-1, 0), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 fC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(0, 0), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 gC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(1, 0), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 hC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(2, 0), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 iC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(-1, 1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 jC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(0, 1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 kC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(1, 1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 lC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(2, 1), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 nC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(0, 2), ivec2(0), max_coord)) + 0.5) * inv_size);
    vec4 oC4 = LoadScreen(screen_id, (vec2(clamp(base + ivec2(1, 2), ivec2(0), max_coord)) + 0.5) * inv_size);

    vec3 bC = bC4.rgb;
    vec3 cC = cC4.rgb;
    vec3 eC = eC4.rgb;
    vec3 fC = fC4.rgb;
    vec3 gC = gC4.rgb;
    vec3 hC = hC4.rgb;
    vec3 iC = iC4.rgb;
    vec3 jC = jC4.rgb;
    vec3 kC = kC4.rgb;
    vec3 lC = lC4.rgb;
    vec3 nC = nC4.rgb;
    vec3 oC = oC4.rgb;

    // Approximate luma (luma times two), matching the FSR1 reference.
    float bL = bC.g + 0.5 * (bC.r + bC.b);
    float cL = cC.g + 0.5 * (cC.r + cC.b);
    float eL = eC.g + 0.5 * (eC.r + eC.b);
    float fL = fC.g + 0.5 * (fC.r + fC.b);
    float gL = gC.g + 0.5 * (gC.r + gC.b);
    float hL = hC.g + 0.5 * (hC.r + hC.b);
    float iL = iC.g + 0.5 * (iC.r + iC.b);
    float jL = jC.g + 0.5 * (jC.r + jC.b);
    float kL = kC.g + 0.5 * (kC.r + kC.b);
    float lL = lC.g + 0.5 * (lC.r + lC.b);
    float nL = nC.g + 0.5 * (nC.r + nC.b);
    float oL = oC.g + 0.5 * (oC.r + oC.b);

    vec2 dir = vec2(0.0);
    float len = 0.0;
    FsrEasuSetF(dir, len, (1.0 - pp.x) * (1.0 - pp.y), bL, eL, fL, gL, jL);
    FsrEasuSetF(dir, len, pp.x * (1.0 - pp.y), cL, fL, gL, hL, kL);
    FsrEasuSetF(dir, len, (1.0 - pp.x) * pp.y, fL, iL, jL, kL, nL);
    FsrEasuSetF(dir, len, pp.x * pp.y, gL, jL, kL, lL, oL);

    float dirR2 = dot(dir, dir);
    if (dirR2 < (1.0 / 32768.0)) {
        dir = vec2(1.0, 0.0);
    } else {
        dir *= inversesqrt(dirR2);
    }

    len *= 0.5;
    len *= len;

    float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    vec2 len2 = vec2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 - 0.29 * len;
    float clp = 1.0 / lob;

    vec3 min4 = min(min(fC, gC), min(jC, kC));
    vec3 max4 = max(max(fC, gC), max(jC, kC));

    vec3 aC = vec3(0.0);
    float aW = 0.0;
    FsrEasuTapF(aC, aW, vec2(0.0, -1.0) - pp, dir, len2, lob, clp, bC);
    FsrEasuTapF(aC, aW, vec2(1.0, -1.0) - pp, dir, len2, lob, clp, cC);
    FsrEasuTapF(aC, aW, vec2(-1.0, 1.0) - pp, dir, len2, lob, clp, iC);
    FsrEasuTapF(aC, aW, vec2(0.0, 1.0) - pp, dir, len2, lob, clp, jC);
    FsrEasuTapF(aC, aW, vec2(0.0, 0.0) - pp, dir, len2, lob, clp, fC);
    FsrEasuTapF(aC, aW, vec2(-1.0, 0.0) - pp, dir, len2, lob, clp, eC);
    FsrEasuTapF(aC, aW, vec2(1.0, 1.0) - pp, dir, len2, lob, clp, kC);
    FsrEasuTapF(aC, aW, vec2(2.0, 1.0) - pp, dir, len2, lob, clp, lC);
    FsrEasuTapF(aC, aW, vec2(2.0, 0.0) - pp, dir, len2, lob, clp, hC);
    FsrEasuTapF(aC, aW, vec2(1.0, 0.0) - pp, dir, len2, lob, clp, gC);
    FsrEasuTapF(aC, aW, vec2(1.0, 2.0) - pp, dir, len2, lob, clp, oC);
    FsrEasuTapF(aC, aW, vec2(0.0, 2.0) - pp, dir, len2, lob, clp, nC);

    vec3 pix = abs(aW) > 1.0e-6 ? aC / aW : fC;
    vec3 result = min(max4, max(min4, pix));
    return vec4(result, fC4.a);
}

void main() {
    bool is_bottom = (screen_id_l == 2);
    bool apply_upscale = upscaling_screen == 0 ||
                         (upscaling_screen == 1 && !is_bottom) ||
                         (upscaling_screen == 2 && is_bottom);
    float strength = clamp(upscaling_strength, 0.0, 1.0);
    if (!apply_upscale || strength <= 0.0001) {
        color = LoadScreen(screen_id_l, frag_tex_coord);
        return;
    }
    vec4 upscaled = FsrEasuScreen(screen_id_l, frag_tex_coord, i_resolution);
    if (strength >= 0.9999) {
        color = upscaled;
        return;
    }
    vec4 bilinear = LoadScreen(screen_id_l, frag_tex_coord);
    color = vec4(mix(bilinear.rgb, upscaled.rgb, strength), upscaled.a);
}
