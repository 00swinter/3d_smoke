// One step per visual voxel. 448 covers the diagonal of a 256³ volume.
const SIGMA = 16.0;
const MAX_STEPS = 448;
const LIGHT_COLOR = vec3(1.0, 0.94, 0.86);
const AMBIENT_COLOR = vec3(0.02, 0.025, 0.04);
const POWDER = 2.5;

struct Camera {
  pos: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  forward: vec3<f32>,
  prev_pos: vec3<f32>,
  prev_right: vec3<f32>,
  prev_up: vec3<f32>,
  prev_forward: vec3<f32>,
}

struct FrameInfo {
  frame: f32,
  history_mix: f32,
  occ_dim: u32,
  pad: u32,
}

@group(0) @binding(0) var screen: texture_storage_2d<rgba16float, write>;
@group(0) @binding(1) var density_in: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> camera: Camera;
@group(0) @binding(4) var<uniform> frame: FrameInfo;
@group(0) @binding(5) var shadow_in: texture_3d<f32>;
@group(0) @binding(6) var<storage, read> occupancy: array<u32>;

const FLOOR_Y = -0.5;
const TILE = 0.25;
const VIEW_BG = vec3(0.075, 0.078, 0.085);

// Slab test against the unit cube. x is tNear, y is tFar.
fn cube_span(origin: vec3<f32>, dir: vec3<f32>) -> vec2<f32> {
  let inv = 1.0 / dir;
  let t0 = (vec3(-0.5) - origin) * inv;
  let t1 = (vec3(0.5) - origin) * inv;
  let t_min = min(t0, t1);
  let t_max = max(t0, t1);
  let t_near = max(max(t_min.x, t_min.y), t_min.z);
  let t_far = min(min(t_max.x, t_max.y), t_max.z);
  return vec2(t_near, t_far);
}

// Interleaved gradient noise in [0, 1), advanced by a golden-ratio frame so
// temporal accumulation can resolve it.
fn interleaved_gradient(coord: vec2<f32>) -> f32 {
  let base = fract(52.9829189 * fract(dot(coord, vec2(0.06711056, 0.00583715))));
  return fract(base + frame.frame * 0.61803398875);
}

// Henyey-Greenstein without the 1/4π factor, so an isotropic lobe (g = 0) stays 1.
fn henyey_greenstein(g: f32, cos_theta: f32) -> f32 {
  let g2 = g * g;
  let denom = 1.0 + g2 - 2.0 * g * cos_theta;
  return (1.0 - g2) / (denom * sqrt(denom));
}

fn occupancy_at(cell: vec3<i32>, dim: u32) -> u32 {
  if (any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(i32(dim)))) {
    return 0u;
  }
  let c = vec3<u32>(cell);
  return occupancy[c.x + dim * (c.y + dim * c.z)];
}

// Distance to step so the next sample lands in the following 32³ cell.
// 0 means this cell contains smoke and the march should take a fine step.
fn empty_jump(world: vec3<f32>, ray_dir: vec3<f32>) -> f32 {
  let dim = frame.occ_dim;
  if (dim == 0u) {
    return 0.0;
  }
  let uvw = world + vec3(0.5);
  if (any(uvw <= vec3(0.0)) || any(uvw >= vec3(1.0))) {
    return 0.0;
  }
  let cells = f32(dim);
  let coord = uvw * cells;
  let cell = clamp(vec3<i32>(coord), vec3<i32>(0), vec3<i32>(i32(dim) - 1));
  if (occupancy_at(cell, dim) != 0u) {
    return 0.0;
  }
  let local = coord - vec3<f32>(cell);
  let cell_size = 1.0 / cells;
  var t_exit = 1e6;
  if (ray_dir.x > 1e-6) {
    t_exit = min(t_exit, (1.0 - local.x) * cell_size / ray_dir.x);
  } else if (ray_dir.x < -1e-6) {
    t_exit = min(t_exit, local.x * cell_size / -ray_dir.x);
  }
  if (ray_dir.y > 1e-6) {
    t_exit = min(t_exit, (1.0 - local.y) * cell_size / ray_dir.y);
  } else if (ray_dir.y < -1e-6) {
    t_exit = min(t_exit, local.y * cell_size / -ray_dir.y);
  }
  if (ray_dir.z > 1e-6) {
    t_exit = min(t_exit, (1.0 - local.z) * cell_size / ray_dir.z);
  } else if (ray_dir.z < -1e-6) {
    t_exit = min(t_exit, local.z * cell_size / -ray_dir.z);
  }
  return max(t_exit, 1e-5) + 1e-4;
}

fn floor_t(ro: vec3<f32>, rd: vec3<f32>) -> f32 {
  if (abs(rd.y) < 1e-5) {
    return -1.0;
  }
  let t = (FLOOR_Y - ro.y) / rd.y;
  return select(-1.0, t, t > 0.0);
}

fn ground_shadow(origin: vec3<f32>) -> f32 {
  let light_dir = normalize(vec3(0.5, 1.0, 0.3));
  let start = origin + light_dir * 0.012;
  let span = cube_span(start, light_dir);
  let t0 = max(span.x, 0.0);
  let t1 = span.y;
  if (t0 >= t1) {
    return 1.0;
  }
  let step = 0.08;
  var tau = 0.0;
  var t = t0;
  for (var i = 0; i < 16; i++) {
    if (t >= t1) {
      break;
    }
    let uvw = start + light_dir * t + vec3(0.5);
    if (all(uvw > vec3(0.0)) && all(uvw < vec3(1.0))) {
      tau += textureSampleLevel(density_in, linear_sampler, uvw, 0.0).r;
    }
    t += step;
  }
  return exp(-tau * step * 26.0);
}

fn shade_floor(p: vec3<f32>, t: f32, screen_h: f32) -> vec3<f32> {
  let cell = vec2<i32>(floor(p.xz / TILE));
  let dark = vec3(0.15, 0.15, 0.155);
  let light = vec3(0.30, 0.30, 0.31);
  let lit = select(dark, light, ((cell.x ^ cell.y) & 1) == 0);
  let pixel = t * 2.0 / max(screen_h, 1.0);
  let albedo = mix(lit, (dark + light) * 0.5, smoothstep(TILE * 0.35, TILE * 1.6, pixel));
  let color = albedo * mix(0.24, 1.0, ground_shadow(p));
  let fog = 1.0 - exp(-t * 0.04);
  return mix(color, VIEW_BG, fog);
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let size = vec2<f32>(screen_size);
  // Screen UV in [-1, 1], aspect-corrected, with +y up.
  var uv = (vec2<f32>(id.xy) + 0.5) / size * 2.0 - 1.0;
  uv.x *= size.x / size.y;
  uv.y = -uv.y;

  let ray_dir = normalize(camera.forward + camera.right * uv.x + camera.up * uv.y);
  let hit = cube_span(camera.pos, ray_dir);
  let t_near = max(hit.x, 0.0);
  let t_far = hit.y;
  let ground = floor_t(camera.pos, ray_dir);
  let misses = t_near >= t_far;
  if (misses || (ground > 0.0 && ground <= t_near)) {
    var backdrop = VIEW_BG;
    if (ground > 0.0) {
      backdrop = shade_floor(camera.pos + ray_dir * ground, ground, size.y);
    }
    textureStore(screen, vec2<i32>(id.xy), vec4(backdrop, -1.0));
    return;
  }
  let march_far = select(t_far, ground, ground > 0.0 && ground < t_far);

  let light_dir = normalize(vec3(0.5, 1.0, 0.3));
  let cos_theta = dot(ray_dir, light_dir);
  // Forward lobe lights the silver rim when the key is behind the smoke.
  // The back lobe fills the front-lit side.
  let phase = mix(henyey_greenstein(-0.25, cos_theta), henyey_greenstein(0.65, cos_theta), 0.5);

  // Grid index 0 is the bottom, so world Y maps straight into the texture.
  let step_size = 1.0 / f32(textureDimensions(density_in).x);
  var t = t_near + step_size * interleaved_gradient(vec2<f32>(id.xy));
  var transmittance = 1.0;
  var accum = vec3(0.0);
  var depth_w = 0.0;
  var depth_t = 0.0;
  for (var step = 0; step < MAX_STEPS; step++) {
    if (t >= march_far || transmittance < 0.01) {
      break;
    }
    let world = camera.pos + ray_dir * t;
    let jump = empty_jump(world, ray_dir);
    if (jump > 0.0) {
      t += jump;
      continue;
    }
    let uvw = world + vec3(0.5);
    let voxel = textureSampleLevel(density_in, linear_sampler, uvw, 0.0);
    let density = voxel.r;
    let step_transmittance = exp(-density * SIGMA * step_size);
    if (density > 0.001) {
      // gba is density * color, so the ratio is the brush hue after filtering.
      let albedo = clamp(voxel.gba / density, vec3(0.0), vec3(1.0));
      let shadow = textureSampleLevel(shadow_in, linear_sampler, uvw, 0.0).r;
      // Beer-powder: thin edges stay dark, dense folds take the direct light.
      let powder = 1.0 - exp(-density * POWDER);
      let direct = LIGHT_COLOR * shadow * phase * powder;
      let scattering = albedo * (direct + AMBIENT_COLOR);
      let weight = transmittance * (1.0 - step_transmittance);
      accum += weight * scattering;
      depth_w += weight;
      depth_t += weight * t;
    }
    transmittance *= step_transmittance;
    t += step_size;
  }

  if (transmittance > 0.01) {
    if (ground > t_near) {
      accum += transmittance * shade_floor(camera.pos + ray_dir * ground, ground, size.y);
    } else {
      accum += transmittance * VIEW_BG;
    }
  }

  let ray_t = select(-1.0, depth_t / depth_w, depth_w > 1e-4);
  textureStore(screen, vec2<i32>(id.xy), vec4(accum, ray_t));
}
