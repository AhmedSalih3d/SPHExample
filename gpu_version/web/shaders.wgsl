// SPHExampleGPU Live WebGPU Shaders
// - 3D depth-accurate sphere impostors (analytical normal + @builtin(frag_depth))
// - 2D crisp anti-aliased shaded discs
// - GPU-side Tait/mDBC pressure EOS, velocity, density, elevation, type & group colormaps
// - Axis-aligned 3D/2D slice clipping & Bayer-dithered cutaway walls
// - Wireframe overlays (domain bbox, floor grid, damping zones, floating bodies)
// - Instanced occupied SPH cell-grid wireframes

struct Particle {
    pos: vec3<f32>,
    rho: f32,
    vel: vec3<f32>,
    packedMeta: u32, // bits 0..7 = ParticleType, bits 8..23 = GroupMarker, bits 24..31 = FreeSurface
};

struct Uniforms {
    viewMat: mat4x4<f32>,      // 0..64
    projMat: mat4x4<f32>,      // 64..128
    viewProj: mat4x4<f32>,     // 128..192
    // x = baseRadius, y = wallRadiusScale, z = cellEdge, w = wallDitherLevel (0..1)
    renderParams: vec4<f32>,   // 192..208
    // x = minVal, y = maxVal, z = fluidOpacity, w = pointSharpness
    colorParams: vec4<f32>,    // 208..224
    // x = rho0, y = c0, z = gamma, w = pBg
    eosParams: vec4<f32>,      // 224..240
    // xyz = clipMin, w = pad
    clipMin: vec4<f32>,        // 240..256
    // xyz = clipMax, w = pad
    clipMax: vec4<f32>,        // 256..272
    // x = typeMask, y = colorField, z = colormapId, w = optionBits
    // optionBits: bit0=is3D, bit1=clonedWallP, bit2=shaded2D, bit3=ghostWalls, bit4=clipEnabled, bit5=highlightWallsNeutral, bit6=directPressure
    flags: vec4<u32>,          // 272..288
    // xyz = view-space key light direction, w = ambientBoost
    lightParams: vec4<f32>,    // 288..304
    // x = vectorScale, y = isoMin (0..1), z = isoMax (0..1), w = foamThreshold (0..1)
    extraParams: vec4<f32>,    // 304..320
    // x = shadingMode (0=Studio, 1=Water+Foam, 2=X-Ray), y = vectorStride, z = isoFilterMode (0=Off, 1=Isolate, 2=Ghost), w = vectorColorMode (0=Colormap, 1=Cyan/White)
    extraFlags: vec4<u32>,     // 320..336
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var<storage, read> gridCells: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> particleAcc: array<f32>;
@group(0) @binding(4) var<storage, read> particlePressure: array<f32>;

// -----------------------------------------------------------------------------
// Scientific Colormaps (analytical polynomial / piecewise-smooth fits)
// -----------------------------------------------------------------------------
fn colormap_turbo(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let r = clamp(0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943)))), 0.0, 1.0);
    let g = clamp(0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604)))), 0.0, 1.0);
    let b = clamp(0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
}

fn colormap_ocean(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.03, 0.12, 0.30);
    let c1 = vec3<f32>(0.04, 0.34, 0.58);
    let c2 = vec3<f32>(0.08, 0.64, 0.78);
    let c3 = vec3<f32>(0.55, 0.89, 0.96);
    let c4 = vec3<f32>(0.96, 0.99, 1.00);
    if (t < 0.25) {
        return mix(c0, c1, t * 4.0);
    } else if (t < 0.55) {
        return mix(c1, c2, (t - 0.25) / 0.30);
    } else if (t < 0.85) {
        return mix(c2, c3, (t - 0.55) / 0.30);
    }
    return mix(c3, c4, (t - 0.85) / 0.15);
}

fn colormap_viridis(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.267, 0.005, 0.329);
    let c1 = vec3<f32>(0.254, 0.265, 0.530);
    let c2 = vec3<f32>(0.164, 0.471, 0.558);
    let c3 = vec3<f32>(0.135, 0.659, 0.518);
    let c4 = vec3<f32>(0.478, 0.821, 0.318);
    let c5 = vec3<f32>(0.993, 0.906, 0.144);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn colormap_plasma(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.050, 0.030, 0.528);
    let c1 = vec3<f32>(0.417, 0.001, 0.658);
    let c2 = vec3<f32>(0.693, 0.165, 0.565);
    let c3 = vec3<f32>(0.881, 0.392, 0.383);
    let c4 = vec3<f32>(0.988, 0.653, 0.211);
    let c5 = vec3<f32>(0.940, 0.975, 0.131);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn colormap_coolwarm(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.230, 0.299, 0.754);
    let c1 = vec3<f32>(0.553, 0.690, 0.996);
    let c2 = vec3<f32>(0.865, 0.865, 0.865);
    let c3 = vec3<f32>(0.957, 0.604, 0.482);
    let c4 = vec3<f32>(0.706, 0.016, 0.150);
    let x = t * 4.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    return mix(c3, c4, x - 3.0);
}

fn colormap_inferno(t_in: f32) -> vec3<f32> {
    let t = clamp(t_in, 0.0, 1.0);
    let c0 = vec3<f32>(0.001, 0.000, 0.014);
    let c1 = vec3<f32>(0.258, 0.039, 0.406);
    let c2 = vec3<f32>(0.578, 0.148, 0.404);
    let c3 = vec3<f32>(0.865, 0.317, 0.226);
    let c4 = vec3<f32>(0.988, 0.645, 0.040);
    let c5 = vec3<f32>(0.988, 0.998, 0.645);
    let x = t * 5.0;
    if (x < 1.0) { return mix(c0, c1, x); }
    if (x < 2.0) { return mix(c1, c2, x - 1.0); }
    if (x < 3.0) { return mix(c2, c3, x - 2.0); }
    if (x < 4.0) { return mix(c3, c4, x - 3.0); }
    return mix(c4, c5, x - 4.0);
}

fn sample_colormap(id: u32, t: f32) -> vec3<f32> {
    switch (id) {
        case 0u: { return colormap_turbo(t); }
        case 1u: { return colormap_ocean(t); }
        case 2u: { return colormap_viridis(t); }
        case 3u: { return colormap_plasma(t); }
        case 4u: { return colormap_coolwarm(t); }
        default: { return colormap_inferno(t); }
    }
}

fn categorical_type_color(ptype: u32) -> vec3<f32> {
    switch (ptype) {
        case 1u: { return vec3<f32>(0.15, 0.65, 0.96); } // Fluid (azure)
        case 2u: { return vec3<f32>(0.42, 0.48, 0.57); } // Fixed (slate steel)
        case 3u: { return vec3<f32>(0.98, 0.68, 0.18); } // Moving (amber)
        case 4u: { return vec3<f32>(0.95, 0.38, 0.32); } // Floating (coral)
        case 5u: { return vec3<f32>(0.78, 0.36, 0.92); } // Frozen (violet)
        default: { return vec3<f32>(0.75, 0.75, 0.75); }
    }
}

fn categorical_group_color(group_id: u32) -> vec3<f32> {
    let idx = group_id % 10u;
    switch (idx) {
        case 0u: { return vec3<f32>(0.38, 0.45, 0.56); }
        case 1u: { return vec3<f32>(0.46, 0.53, 0.62); }
        case 2u: { return vec3<f32>(0.13, 0.64, 0.95); }
        case 3u: { return vec3<f32>(0.96, 0.62, 0.16); }
        case 4u: { return vec3<f32>(0.20, 0.80, 0.56); }
        case 5u: { return vec3<f32>(0.95, 0.36, 0.42); }
        case 6u: { return vec3<f32>(0.68, 0.44, 0.96); }
        case 7u: { return vec3<f32>(0.96, 0.82, 0.24); }
        case 8u: { return vec3<f32>(0.18, 0.82, 0.84); }
        default: { return vec3<f32>(0.96, 0.48, 0.74); }
    }
}

fn compute_pressure(rho: f32, ptype: u32, cloned_wall: bool) -> f32 {
    let rho0 = max(u.eosParams.x, 1e-6);
    let c0 = u.eosParams.y;
    let gamma = u.eosParams.z;
    let p_bg = u.eosParams.w;
    let is_pb = (ptype == 2u) || (ptype == 3u) || (ptype == 4u);
    if (cloned_wall && is_pb) {
        return c0 * c0 * (rho - rho0) + p_bg;
    }
    let ratio = max(rho / rho0, 0.01);
    var ratioPow: f32;
    if (abs(gamma - 7.0) < 1e-4) {
        let r2 = ratio * ratio;
        let r4 = r2 * r2;
        ratioPow = r4 * r2 * ratio;
    } else {
        ratioPow = pow(ratio, gamma);
    }
    let p = (c0 * c0 * rho0 / gamma) * (ratioPow - 1.0);
    return p + p_bg;
}

fn eval_particle_field(p: Particle, pid: u32, ptype: u32, colorField: u32, is3D: bool, clonedWallP: bool, directPressure: bool) -> f32 {
    switch (colorField) {
        case 0u: { return length(p.vel); }
        case 1u: {
            if (directPressure) {
                return select(0.0, particlePressure[pid], pid < arrayLength(&particlePressure));
            }
            return compute_pressure(p.rho, ptype, clonedWallP);
        }
        case 2u: { return p.rho; }
        case 3u: { return p.vel.x; }
        case 4u: { return p.vel.y; }
        case 5u: { return p.vel.z; }
        case 6u: { return select(p.pos.y, p.pos.z, is3D); }
        case 9u: { return select(0.0, particleAcc[pid], pid < arrayLength(&particleAcc)); }
        default: { return length(p.vel); }
    }
}

// 4x4 Bayer threshold matrix for smooth MSAA screen-door ghost walls
fn bayer4(px: vec2<f32>) -> f32 {
    let x = u32(px.x) & 3u;
    let y = u32(px.y) & 3u;
    let idx = y * 4u + x;
    var m = array<f32, 16>(
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0
    );
    return (m[idx] + 0.5) / 16.0;
}

// -----------------------------------------------------------------------------
// 0. GPU Compute Indirect Frustum / Clip-Box / TypeMask Culling
// -----------------------------------------------------------------------------
struct DrawIndirectArgs {
    vertexCount: u32,
    instanceCount: atomic<u32>,
    firstVertex: u32,
    firstInstance: u32,
};

struct CullParams {
    particleCount: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(1) @binding(0) var<storage, read_write> visibleIndicesOut: array<u32>;
@group(1) @binding(1) var<storage, read_write> indirectArgs: DrawIndirectArgs;
@group(1) @binding(2) var<uniform> cullParams: CullParams;

var<workgroup> wgCount: atomic<u32>;
var<workgroup> wgBase: u32;

@compute @workgroup_size(256)
fn cs_cull_particles(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    if (lid == 0u) {
        atomicStore(&wgCount, 0u);
    }
    workgroupBarrier();

    let idx = gid.x;
    var visible = false;
    if (idx < cullParams.particleCount) {
        let p = particles[idx];
        let ptype = p.packedMeta & 0xffu;
        let typeMask = u.flags.x;
        let opts = u.flags.w;
        let is3D = (opts & 1u) != 0u;
        let ghostWalls = (opts & 8u) != 0u;
        let clipEnabled = (opts & 16u) != 0u;

        visible = ((typeMask >> ptype) & 1u) != 0u;

        if (visible && clipEnabled) {
            if (p.pos.x < u.clipMin.x || p.pos.x > u.clipMax.x ||
                p.pos.y < u.clipMin.y || p.pos.y > u.clipMax.y ||
                (is3D && (p.pos.z < u.clipMin.z || p.pos.z > u.clipMax.z))) {
                visible = false;
            }
        }

        // Iso-Band Isolate mode: cull out-of-band fluid particles on GPU
        let isoMode = u.extraFlags.z;
        if (visible && isoMode == 1u && ptype == 1u && u.flags.y != 7u && u.flags.y != 8u) {
            let clonedWallP = (opts & 2u) != 0u;
            let directPressure = (opts & 64u) != 0u;
            let val = eval_particle_field(p, idx, ptype, u.flags.y, is3D, clonedWallP, directPressure);
            let denom = max(u.colorParams.y - u.colorParams.x, 1e-12);
            let tNorm = clamp((val - u.colorParams.x) / denom, 0.0, 1.0);
            if (tNorm < u.extraParams.y || tNorm > u.extraParams.z) {
                visible = false;
            }
        }

        if (visible) {
            var r = u.renderParams.x;
            if (ptype == 2u) {
                r *= u.renderParams.y;
                if (ghostWalls) {
                    r *= 0.65;
                }
            }
            let worldPos = select(vec3<f32>(p.pos.x, p.pos.y, 0.0), p.pos, is3D);
            let viewCenter = (u.viewMat * vec4<f32>(worldPos, 1.0)).xyz;
            let isPersp = u.projMat[2][3] != 0.0;
            if (isPersp && (viewCenter.z - r > 0.0)) {
                visible = false;
            } else {
                let clipC = u.projMat * vec4<f32>(viewCenter, 1.0);
                if (!isPersp || clipC.w > 1e-6) {
                    let rx = abs(u.projMat[0][0]) * r * 1.15;
                    let ry = abs(u.projMat[1][1]) * r * 1.15;
                    let rz = abs(u.projMat[2][2]) * r * 1.15;
                    let w = max(clipC.w, 1e-6);
                    if (clipC.x + rx < -w || clipC.x - rx > w ||
                        clipC.y + ry < -w || clipC.y - ry > w ||
                        clipC.z + rz < 0.0 || clipC.z - rz > w) {
                        visible = false;
                    }
                }
            }
        }
    }

    var localSlot = 0u;
    if (visible) {
        localSlot = atomicAdd(&wgCount, 1u);
    }
    workgroupBarrier();

    if (lid == 0u) {
        let total = atomicLoad(&wgCount);
        if (total > 0u) {
            wgBase = atomicAdd(&indirectArgs.instanceCount, total);
        }
    }
    workgroupBarrier();

    if (visible) {
        visibleIndicesOut[wgBase + localSlot] = idx;
    }
}

// -----------------------------------------------------------------------------
// 1. Particle Billboard Sphere / Disc Pipeline (1-Triangle Circumscribing Impostor)
// -----------------------------------------------------------------------------
@group(1) @binding(0) var<storage, read> visibleIndices: array<u32>;

struct ParticleVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) localUV: vec2<f32>,
    @location(1) @interpolate(flat) viewCenterZ: f32,
    @location(2) @interpolate(flat) color: vec3<f32>,
    @location(3) @interpolate(flat) radius: f32,
    @location(4) @interpolate(flat) ptype: u32,
    @location(5) @interpolate(flat) fxData: vec2<f32>, // x = foam (0..1), y = isoGhosted (0 or 1)
};

@vertex
fn vs_particle(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> ParticleVSOut {
    var out: ParticleVSOut;
    let pid = visibleIndices[iid];
    let p = particles[pid];
    let ptype = p.packedMeta & 0xffu;
    let group_id = (p.packedMeta >> 8u) & 0xffffu;

    let colorField = u.flags.y;
    let cmapId = u.flags.z;
    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let clonedWallP = (opts & 2u) != 0u;
    let ghostWalls = (opts & 8u) != 0u;
    let neutralWalls = (opts & 32u) != 0u;
    let directPressure = (opts & 64u) != 0u;

    // 1 equilateral triangle circumscribing the unit circle: (-sqrt(3), -1), (+sqrt(3), -1), (0, 2)
    var corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.7320508, -1.0),
        vec2<f32>( 1.7320508, -1.0),
        vec2<f32>( 0.0,        2.0),
    );
    let corner = corners[vid];

    var radius = u.renderParams.x;
    let isFixedWall = (ptype == 2u);
    if (isFixedWall) {
        radius *= u.renderParams.y;
        if (ghostWalls) {
            radius *= 0.65;
        }
    }

    // Evaluate color directly on GPU
    var col = vec3<f32>(0.2, 0.7, 0.95);
    var tField = 0.0;
    let shadingMode = u.extraFlags.x;
    let isoMode = u.extraFlags.z;
    var isoGhosted = 0.0;
    var foamAmount = 0.0;

    if (colorField == 7u) {
        col = categorical_type_color(ptype);
    } else if (colorField == 8u) {
        col = categorical_group_color(group_id);
    } else if (colorField == 10u) {
        let fs_flag = (p.packedMeta >> 24u) & 0xffu;
        if (ptype != 1u) {
            col = vec3<f32>(0.36, 0.43, 0.52);
        } else if (fs_flag == 1u) {
            col = vec3<f32>(0.15, 0.92, 0.98);
        } else if (fs_flag == 2u) {
            col = vec3<f32>(0.98, 0.68, 0.18);
        } else {
            col = vec3<f32>(0.08, 0.28, 0.58);
        }
    } else if (neutralWalls && isFixedWall) {
        col = vec3<f32>(0.36, 0.43, 0.52);
    } else {
        let val = eval_particle_field(p, pid, ptype, colorField, is3D, clonedWallP, directPressure);
        let denom = max(u.colorParams.y - u.colorParams.x, 1e-12);
        tField = clamp((val - u.colorParams.x) / denom, 0.0, 1.0);
        col = sample_colormap(cmapId, tField);
        if (isoMode == 2u && ptype == 1u) {
            if (tField < u.extraParams.y || tField > u.extraParams.z) {
                isoGhosted = 1.0;
            }
        }
    }

    // Compute whitewater foam factor for Glossy Water + Foam mode (fast splashes & aerated crests)
    if (shadingMode == 1u && ptype == 1u) {
        let spd = length(p.vel);
        let refMax = max(select(u.colorParams.y, 2.5, colorField != 0u), 0.5);
        let spdNorm = clamp(spd / refMax, 0.0, 1.5);
        let rho0 = max(u.eosParams.x, 1e-6);
        let lowRho = clamp((rho0 - p.rho) / max(0.03 * rho0, 1.0), 0.0, 1.0);
        let foamThresh = clamp(u.extraParams.w, 0.05, 0.98);
        let spdFoam = smoothstep(foamThresh, min(foamThresh + 0.38, 1.25), spdNorm);
        foamAmount = clamp(spdFoam * 0.85 + lowRho * 0.45 * smoothstep(0.15, 0.5, spdNorm), 0.0, 1.0);
        // Deep-to-shallow ocean water palette blended with whitewater foam
        let deepWater = vec3<f32>(0.02, 0.22, 0.44);
        let shallowWater = vec3<f32>(0.06, 0.58, 0.76);
        let waterTint = mix(deepWater, shallowWater, clamp(spdNorm * 0.85 + 0.15, 0.0, 1.0));
        col = mix(waterTint, vec3<f32>(0.95, 0.98, 1.0), foamAmount);
    }

    // Subtle distinct tint for Moving/Floating boundaries when neutralWalls is active
    if (neutralWalls && colorField < 7u) {
        if (ptype == 3u) {
            col = vec3<f32>(0.94, 0.66, 0.22);
        } else if (ptype == 4u) {
            col = mix(col, vec3<f32>(0.96, 0.46, 0.34), 0.35);
        } else if (ptype == 5u) {
            col = vec3<f32>(0.78, 0.36, 0.92);
        }
    }

    // Slight layer Z offset in 2D so Fluid/Floating render cleanly over Fixed
    var worldPos = p.pos;
    if (!is3D) {
        var layerZ = 0.0;
        if (ptype == 1u) { layerZ = 0.002 * radius; }
        else if (ptype == 3u) { layerZ = 0.003 * radius; }
        else if (ptype == 4u) { layerZ = 0.004 * radius; }
        worldPos = vec3<f32>(p.pos.x, p.pos.y, layerZ);
    }

    let viewCenter = (u.viewMat * vec4<f32>(worldPos, 1.0)).xyz;
    // Slight padding (1.04x) ensures anti-aliased edge never clips on triangle border
    let pad = 1.04;
    let quadViewPos = vec4<f32>(viewCenter.xy + corner * (radius * pad), viewCenter.z, 1.0);

    out.clipPos = u.projMat * quadViewPos;
    out.localUV = corner * pad;
    out.viewCenterZ = viewCenter.z;
    out.color = col;
    out.radius = radius;
    out.ptype = ptype;
    out.fxData = vec2<f32>(foamAmount, isoGhosted);
    return out;
}

struct ParticleFSOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_particle(in: ParticleVSOut) -> ParticleFSOut {
    let r2 = dot(in.localUV, in.localUV);
    if (r2 > 1.0) {
        discard;
    }

    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let shaded2D = (opts & 4u) != 0u;
    let ghostWalls = (opts & 8u) != 0u;

    // Ordered Bayer transparency for Ghost Walls mode
    if (ghostWalls && in.ptype == 2u) {
        let thresh = bayer4(in.clipPos.xy);
        if (thresh > u.renderParams.w) {
            discard;
        }
    }

    // Iso-Band Ghost mode: screen-door dither & dim out-of-band fluid particles
    if (in.fxData.y > 0.5) {
        let thresh = bayer4(in.clipPos.xy);
        if (thresh > 0.16) {
            discard;
        }
    }

    let shadingMode = u.extraFlags.x;
    // X-Ray mode: subtle screen-door interior transparency on fluid particles
    if (shadingMode == 2u && in.ptype == 1u) {
        let thresh = bayer4(in.clipPos.xy);
        let rimKeep = clamp(0.18 + 0.82 * r2, 0.0, 1.0);
        if (thresh > rimKeep) {
            discard;
        }
    }

    let nz = sqrt(max(0.0, 1.0 - r2));
    let normal = vec3<f32>(in.localUV.x, in.localUV.y, nz);

    var litColor = in.color;
    var outDepth = in.clipPos.z;

    if (is3D) {
        // Exact sphere surface Z projection using 2 FMAs + 1 div (no mat4x4 multiply)
        let surfZ = in.viewCenterZ + nz * in.radius;
        let clipZ = u.projMat[2][2] * surfZ + u.projMat[3][2];
        let clipW = u.projMat[2][3] * surfZ + u.projMat[3][3];
        outDepth = clamp(clipZ / clipW, 0.0, 1.0);

        // Two-light studio shading + subtle rim highlight (pre-normalized light vectors)
        let keyDir = u.lightParams.xyz;
        const fillDir = vec3<f32>(-0.61858957, -0.30929479, 0.72168784);
        let ndlKey = max(dot(normal, keyDir), 0.0);
        let ndlFill = max(dot(normal, fillDir), 0.0);
        let hemi = 0.5 + 0.5 * normal.y;

        if (shadingMode == 1u && in.ptype == 1u) {
            // Glossy Water + Whitewater Foam shading
            let foam = in.fxData.x;
            let omz = 1.0 - nz;
            let fresnel = 0.04 + 0.96 * (omz * omz * omz * omz);
            let skyRefl = mix(vec3<f32>(0.12, 0.34, 0.54), vec3<f32>(0.72, 0.90, 1.0), clamp(0.5 + 0.5 * normal.y, 0.0, 1.0));
            const halfSun = vec3<f32>(0.23073818, 0.34061350, 0.91146128);
            let ndh = max(dot(normal, halfSun), 0.0);
            let s2 = ndh * ndh;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            let s32 = s8 * s8 * s8 * s8;
            let spec = s32 * s32 * mix(0.85, 0.15, foam);
            let waterLit = in.color * (0.32 + 0.58 * ndlKey + 0.18 * ndlFill);
            litColor = mix(waterLit, skyRefl, fresnel * (1.0 - foam * 0.75) * 0.58) + vec3<f32>(spec * 1.15);
            // Boost crispness on aerated foam crests
            litColor = mix(litColor, vec3<f32>(0.96, 0.99, 1.0) * (0.65 + 0.35 * ndlKey), foam * 0.65);
        } else if (shadingMode == 2u && in.ptype == 1u) {
            // Luminous X-Ray Fresnel glow
            let omz = 1.0 - nz;
            let glow = 0.22 + 1.15 * (omz * omz);
            litColor = in.color * glow + vec3<f32>(0.12, 0.22, 0.32) * (omz * omz);
        } else {
            let ambient = mix(0.24, 0.38, hemi) * u.lightParams.w;
            let diffuse = 0.68 * ndlKey + 0.22 * ndlFill;

            // Wet specular on fluid particles; matte on walls (exact ndh^18 / ndh^42 via squaring)
            const halfVec = vec3<f32>(0.23073818, 0.34061350, 0.91146128);
            let ndh = max(dot(normal, halfVec), 0.0);
            let s2 = ndh * ndh;
            let s4 = s2 * s2;
            let s8 = s4 * s4;
            let s16 = s8 * s8;
            let specBase = select(s16 * s2, s16 * s16 * s8 * s2, in.ptype == 1u);
            let specStrength = select(0.06, 0.24, in.ptype == 1u);
            let spec = specBase * specStrength;

            // Subtle fresnel edge lift (omz^2.5 without log2/exp2)
            let omz = 1.0 - nz;
            let rim = omz * omz * sqrt(omz) * select(0.05, 0.14, in.ptype == 1u);

            litColor = in.color * (ambient + diffuse) + vec3<f32>(spec + rim * 0.55);
        }
    } else if (shaded2D) {
        const keyDir2D = vec3<f32>(0.34965070, 0.54945110, 0.75924152);
        let ndl = max(dot(normal, keyDir2D), 0.0);
        let shade = 0.52 + 0.48 * ndl;
        let rimDark = mix(0.86, 1.0, smoothstep(0.0, 0.35, nz));
        if (shadingMode == 1u && in.ptype == 1u) {
            let foam = in.fxData.x;
            let spec = pow(max(dot(normal, keyDir2D), 0.0), 24.0) * (1.0 - foam * 0.7) * 0.55;
            litColor = in.color * (0.62 + 0.42 * ndl) + vec3<f32>(spec);
        } else if (shadingMode == 2u && in.ptype == 1u) {
            let omz = 1.0 - nz;
            litColor = in.color * (0.35 + 1.1 * omz * omz);
        } else {
            litColor = in.color * shade * rimDark;
        }
        // Slight depth convexity so discs layer nicely (2 FMAs + 1 div)
        let surfZ = in.viewCenterZ + nz * in.radius * 0.25;
        let clipZ = u.projMat[2][2] * surfZ + u.projMat[3][2];
        let clipW = u.projMat[2][3] * surfZ + u.projMat[3][3];
        outDepth = clamp(clipZ / clipW, 0.0, 1.0);
    } else {
        // Flat scientific disc with crisp subtle outline
        let edgeFactor = smoothstep(0.0, 0.22, nz);
        litColor = in.color * mix(0.78, 1.0, edgeFactor);
    }

    if (in.fxData.y > 0.5) {
        litColor = mix(litColor, vec3<f32>(0.22, 0.27, 0.35), 0.65);
    }

    // Subtle gamma-safe clamp
    litColor = clamp(litColor, vec3<f32>(0.0), vec3<f32>(1.0));

    var out: ParticleFSOut;
    out.color = vec4<f32>(litColor, 1.0);
    out.depth = outDepth;
    return out;
}

// Hardware Early-Z sphere fragment shader (no @builtin(frag_depth) -> Hi-Z rejects occluded particles)
@fragment
fn fs_particle_fast(in: ParticleVSOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.localUV, in.localUV);
    if (r2 > 1.0) {
        discard;
    }

    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let shaded2D = (opts & 4u) != 0u;
    let ghostWalls = (opts & 8u) != 0u;

    if (ghostWalls && in.ptype == 2u) {
        let thresh = bayer4(in.clipPos.xy);
        if (thresh > u.renderParams.w) {
            discard;
        }
    }

    let nz = sqrt(max(0.0, 1.0 - r2));
    let normal = vec3<f32>(in.localUV.x, in.localUV.y, nz);
    var litColor = in.color;

    if (is3D) {
        let keyDir = u.lightParams.xyz;
        const fillDir = vec3<f32>(-0.61858957, -0.30929479, 0.72168784);
        let ndlKey = max(dot(normal, keyDir), 0.0);
        let ndlFill = max(dot(normal, fillDir), 0.0);
        let hemi = 0.5 + 0.5 * normal.y;

        let ambient = mix(0.24, 0.38, hemi) * u.lightParams.w;
        let diffuse = 0.68 * ndlKey + 0.22 * ndlFill;

        const halfVec = vec3<f32>(0.23073818, 0.34061350, 0.91146128);
        let ndh = max(dot(normal, halfVec), 0.0);
        let s2 = ndh * ndh;
        let s4 = s2 * s2;
        let s8 = s4 * s4;
        let s16 = s8 * s8;
        let specBase = select(s16 * s2, s16 * s16 * s8 * s2, in.ptype == 1u);
        let specStrength = select(0.06, 0.24, in.ptype == 1u);
        let spec = specBase * specStrength;

        let omz = 1.0 - nz;
        let rim = omz * omz * sqrt(omz) * select(0.05, 0.14, in.ptype == 1u);

        litColor = in.color * (ambient + diffuse) + vec3<f32>(spec + rim * 0.55);
    } else if (shaded2D) {
        const keyDir2D = vec3<f32>(0.34965070, 0.54945110, 0.75924152);
        let ndl = max(dot(normal, keyDir2D), 0.0);
        let shade = 0.52 + 0.48 * ndl;
        let rimDark = mix(0.86, 1.0, smoothstep(0.0, 0.35, nz));
        litColor = in.color * shade * rimDark;
    } else {
        let edgeFactor = smoothstep(0.0, 0.22, nz);
        litColor = in.color * mix(0.78, 1.0, edgeFactor);
    }

    return vec4<f32>(clamp(litColor, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// -----------------------------------------------------------------------------
// 2. Wireframe Line Pipeline (domain bbox, floor grid, axes, damping, floating)
// -----------------------------------------------------------------------------
struct LineVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
) -> LineVSOut {
    var out: LineVSOut;
    out.clipPos = u.viewProj * vec4<f32>(pos, 1.0);
    out.color = color;
    return out;
}

@fragment
fn fs_line(in: LineVSOut) -> @location(0) vec4<f32> {
    return in.color;
}

// -----------------------------------------------------------------------------
// 3. Instanced Occupied SPH Cell-Grid Wireframe Pipeline
// -----------------------------------------------------------------------------
@vertex
fn vs_grid_cell(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> LineVSOut {
    let center = gridCells[iid].xyz;
    let h = 0.5 * u.renderParams.z;
    let is3D = (u.flags.w & 1u) != 0u;

    var offset = vec3<f32>(0.0);
    if (is3D) {
        // 12 edges = 24 vertices of unit cube [-1, 1]^3
        var cubeLines = array<vec3<f32>, 24>(
            // Bottom face (z = -1)
            vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>( 1.0, -1.0, -1.0),
            vec3<f32>( 1.0, -1.0, -1.0), vec3<f32>( 1.0,  1.0, -1.0),
            vec3<f32>( 1.0,  1.0, -1.0), vec3<f32>(-1.0,  1.0, -1.0),
            vec3<f32>(-1.0,  1.0, -1.0), vec3<f32>(-1.0, -1.0, -1.0),
            // Top face (z = +1)
            vec3<f32>(-1.0, -1.0,  1.0), vec3<f32>( 1.0, -1.0,  1.0),
            vec3<f32>( 1.0, -1.0,  1.0), vec3<f32>( 1.0,  1.0,  1.0),
            vec3<f32>( 1.0,  1.0,  1.0), vec3<f32>(-1.0,  1.0,  1.0),
            vec3<f32>(-1.0,  1.0,  1.0), vec3<f32>(-1.0, -1.0,  1.0),
            // Vertical edges
            vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0,  1.0),
            vec3<f32>( 1.0, -1.0, -1.0), vec3<f32>( 1.0, -1.0,  1.0),
            vec3<f32>( 1.0,  1.0, -1.0), vec3<f32>( 1.0,  1.0,  1.0),
            vec3<f32>(-1.0,  1.0, -1.0), vec3<f32>(-1.0,  1.0,  1.0),
        );
        offset = cubeLines[vid] * h;
    } else {
        // 4 edges = 8 vertices of unit square in XY plane, slightly above 2D particle layers
        var sqLines = array<vec3<f32>, 8>(
            vec3<f32>(-1.0, -1.0, 0.0), vec3<f32>( 1.0, -1.0, 0.0),
            vec3<f32>( 1.0, -1.0, 0.0), vec3<f32>( 1.0,  1.0, 0.0),
            vec3<f32>( 1.0,  1.0, 0.0), vec3<f32>(-1.0,  1.0, 0.0),
            vec3<f32>(-1.0,  1.0, 0.0), vec3<f32>(-1.0, -1.0, 0.0),
        );
        let z2d = 0.01 * max(u.renderParams.x, 1e-4);
        offset = sqLines[vid % 8u] * h + vec3<f32>(0.0, 0.0, z2d);
    }

    var out: LineVSOut;
    out.clipPos = u.viewProj * vec4<f32>(center + offset, 1.0);
    out.color = vec4<f32>(0.22, 0.74, 0.96, select(0.55, 0.28, is3D));
    return out;
}

@fragment
fn fs_grid_cell(in: LineVSOut) -> @location(0) vec4<f32> {
    return in.color;
}

// -----------------------------------------------------------------------------
// 4. SDF Wall Surface Pipeline (compact shapes + SPH-interpolated fields)
// -----------------------------------------------------------------------------
struct WallSdfVSOut {
    @builtin(position) clipPos: vec4<f32>,
    @location(0) worldPos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) fieldVal: f32,
    @location(3) support: f32,
};

@vertex
fn vs_wall_sdf(
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) fieldVal: f32,
    @location(3) support: f32,
) -> WallSdfVSOut {
    var out: WallSdfVSOut;
    out.clipPos = u.viewProj * vec4<f32>(pos, 1.0);
    out.worldPos = pos;
    out.normal = normal;
    out.fieldVal = fieldVal;
    out.support = support;
    return out;
}

@fragment
fn fs_wall_sdf(in: WallSdfVSOut) -> @location(0) vec4<f32> {
    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let clipEnabled = (opts & 16u) != 0u;

    if (clipEnabled) {
        if (in.worldPos.x < u.clipMin.x || in.worldPos.x > u.clipMax.x ||
            in.worldPos.y < u.clipMin.y || in.worldPos.y > u.clipMax.y ||
            (is3D && (in.worldPos.z < u.clipMin.z || in.worldPos.z > u.clipMax.z))) {
            discard;
        }
    }

    let colorField = u.flags.y;
    let cmapId = u.flags.z;
    let baseSlate = vec3<f32>(0.34, 0.41, 0.50);
    var col = baseSlate;

    if (in.support > 1e-4) {
        var fieldCol = baseSlate;
        if (colorField == 7u) {
            fieldCol = categorical_type_color(u32(round(in.fieldVal)));
        } else if (colorField == 8u) {
            fieldCol = categorical_group_color(u32(max(0.0, round(in.fieldVal))));
        } else {
            let denom = max(u.colorParams.y - u.colorParams.x, 1e-12);
            let t = (in.fieldVal - u.colorParams.x) / denom;
            fieldCol = sample_colormap(cmapId, t);
        }
        col = mix(baseSlate, fieldCol, clamp(in.support, 0.0, 1.0));
    }

    var litColor = col;
    if (is3D) {
        let n = normalize(in.normal);
        let vn = normalize((u.viewMat * vec4<f32>(n, 0.0)).xyz);
        let keyDir = u.lightParams.xyz;
        const fillDir = vec3<f32>(-0.61858957, -0.30929479, 0.72168784);
        let ndlKey = max(abs(dot(vn, keyDir)), 0.0);
        let ndlFill = max(abs(dot(vn, fillDir)), 0.0);
        let hemi = 0.5 + 0.5 * vn.y;
        let ambient = mix(0.28, 0.44, hemi) * u.lightParams.w;
        let diffuse = 0.58 * ndlKey + 0.22 * ndlFill;
        litColor = col * (ambient + diffuse);
    }

    return vec4<f32>(clamp(litColor, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// -----------------------------------------------------------------------------
// 5. GPU-Instanced Velocity Vector Arrows (3 line segments = 6 vertices/instance)
// -----------------------------------------------------------------------------
@vertex
fn vs_vector(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> LineVSOut {
    var out: LineVSOut;
    let stride = max(u.extraFlags.y, 1u);
    let pid = iid * stride;
    let nParticles = arrayLength(&particles);
    if (pid >= nParticles) {
        out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let p = particles[pid];
    let ptype = p.packedMeta & 0xffu;
    let opts = u.flags.w;
    let is3D = (opts & 1u) != 0u;
    let clipEnabled = (opts & 16u) != 0u;

    if (ptype != 1u) {
        out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    if (clipEnabled) {
        if (p.pos.x < u.clipMin.x || p.pos.x > u.clipMax.x ||
            p.pos.y < u.clipMin.y || p.pos.y > u.clipMax.y ||
            (is3D && (p.pos.z < u.clipMin.z || p.pos.z > u.clipMax.z))) {
            out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
            out.color = vec4<f32>(0.0);
            return out;
        }
    }

    let vel = select(vec3<f32>(p.vel.x, p.vel.y, 0.0), p.vel, is3D);
    let spd = length(vel);
    if (spd < 1e-4) {
        out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let dir = vel / spd;
    let arrowLen = spd * max(u.extraParams.x, 1e-4);
    let basePos = select(vec3<f32>(p.pos.x, p.pos.y, 0.02 * max(u.renderParams.x, 1e-4)), p.pos, is3D);
    let tipPos = basePos + dir * arrowLen;

    var perp = vec3<f32>(-dir.y, dir.x, 0.0);
    if (is3D) {
        let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(dir.z) > 0.9);
        perp = normalize(cross(dir, up));
    }
    let headBack = tipPos - dir * (arrowLen * 0.28);
    let finSpan = arrowLen * 0.16;
    let finL = headBack + perp * finSpan;
    let finR = headBack - perp * finSpan;

    var pos = basePos;
    switch (vid) {
        case 0u: { pos = basePos; }
        case 1u: { pos = tipPos; }
        case 2u: { pos = tipPos; }
        case 3u: { pos = finL; }
        case 4u: { pos = tipPos; }
        default: { pos = finR; }
    }

    let denom = max(u.colorParams.y - u.colorParams.x, 1e-12);
    let tSpd = clamp((spd - u.colorParams.x) / denom, 0.0, 1.0);
    var col = vec3<f32>(0.92, 0.98, 1.0);
    if (u.extraFlags.w == 0u) {
        col = sample_colormap(u.flags.z, tSpd);
    } else {
        col = mix(vec3<f32>(0.22, 0.86, 1.0), vec3<f32>(1.0, 1.0, 1.0), tSpd);
    }
    let alpha = select(0.92, 0.55, vid == 0u);

    out.clipPos = u.viewProj * vec4<f32>(pos, 1.0);
    out.color = vec4<f32>(col, alpha);
    return out;
}

@fragment
fn fs_vector(in: LineVSOut) -> @location(0) vec4<f32> {
    return in.color;
}
