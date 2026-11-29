// Appended to sparse.wgsl.
// 1) bake_light: indirect pass caching Beer-Lambert shadow optical depth into the sparse 320³ light pool.
// 2) present: page-table volumetric raymarcher, plus a ground plane and small red corner marks
//    on the virtual domain so the viewport stays easy to orient.

const SIGMA: f32 = 56.0;
const FAR_STEP: f32 = 1.35 / VIRTUAL_SIZE_F;
const NEAR_STEP: f32 = 0.35 / VIRTUAL_SIZE_F;
const SHADOW_STEP: f32 = 1.0 / 48.0;
const SHADOW_SIGMA: f32 = 24.0;
const LIGHT_COLOR: vec3<f32> = vec3<f32>(1.14, 1.01, 0.89);
const FLOOR_Y: f32 = -0.5;
const FLOOR_TILE: f32 = 0.25;
const CORNER_TICK: f32 = 0.085;

struct Camera {
  pos: vec3<f32>,
  right: vec3<f32>,
  up: vec3<f32>,
  forward: vec3<f32>,
}

struct DebugView {
  wireframe: u32,
  smoke: u32,
  mode: u32,
  pad0: u32,
}

@group(0) @binding(0) var screen: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var scalars_pool: texture_3d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var<uniform> camera: Camera;
@group(0) @binding(4) var page_table: texture_3d<u32>;
@group(0) @binding(5) var<uniform> debug_view: DebugView;
@group(0) @binding(6) var velocity_pool: texture_3d<f32>;
@group(0) @binding(7) var pressure_pool: texture_3d<f32>;
@group(0) @binding(8) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(9) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(10) var light_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(11) var light_pool: texture_3d<f32>;

fn safe_inv_dir(dir: vec3<f32>) -> vec3<f32> {
  let eps = 1e-7;
  let sx = select(-1.0, 1.0, dir.x >= 0.0);
  let sy = select(-1.0, 1.0, dir.y >= 0.0);
  let sz = select(-1.0, 1.0, dir.z >= 0.0);
  return 1.0 / vec3<f32>(
    select(dir.x, sx * eps, abs(dir.x) < eps),
    select(dir.y, sy * eps, abs(dir.y) < eps),
    select(dir.z, sz * eps, abs(dir.z) < eps),
  );
}

fn cube_span(origin: vec3<f32>, inv_dir: vec3<f32>) -> vec2<f32> {
  let t0 = (vec3<f32>(-0.5) - origin) * inv_dir;
  let t1 = (vec3<f32>(0.5) - origin) * inv_dir;
  let t_min = min(t0, t1);
  let t_max = max(t0, t1);
  let t_near = max(max(t_min.x, t_min.y), t_min.z);
  let t_far = min(min(t_max.x, t_max.y), t_max.z);
  return vec2<f32>(t_near, t_far);
}

fn page_exit_t(origin: vec3<f32>, dir: vec3<f32>, inv_dir: vec3<f32>, page: vec3<i32>) -> f32 {
  let cell_min = vec3<f32>(page) * (1.0 / PAGE_RESOLUTION_F) - vec3<f32>(0.5);
  let cell_max = cell_min + vec3<f32>(1.0 / PAGE_RESOLUTION_F);
  let exit_plane = select(cell_min, cell_max, dir >= vec3<f32>(0.0));
  let t_planes = (exit_plane - origin) * inv_dir;
  return min(min(t_planes.x, t_planes.y), t_planes.z);
}

fn interleaved_gradient(coord: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(coord, vec2<f32>(0.06711056, 0.00583715))));
}

fn sun_dir() -> vec3<f32> {
  return normalize(vec3<f32>(0.48, 1.0, 0.34));
}

@compute @workgroup_size(8, 8, 8)
fn bake_light(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  let world = (vec3<f32>(global_voxel) + vec3<f32>(0.5)) / VIRTUAL_SIZE_F - vec3<f32>(0.5);
  let light_dir = sun_dir();
  let light_inv = safe_inv_dir(light_dir);
  let span = cube_span(world, light_inv);
  let s_far = min(span.y, 1.2);

  var tau_light = 0.0;
  var s = SHADOW_STEP * 0.5;
  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);

  for (var iter = 0; iter < 16; iter++) {
    if (s >= s_far || tau_light * SHADOW_SIGMA > 4.5) {
      break;
    }
    let uvw = world + light_dir * s + vec3<f32>(0.5);
    if (any(uvw <= vec3<f32>(0.0)) || any(uvw >= vec3<f32>(1.0))) {
      break;
    }
    let l_page = clamp(vec3<i32>(floor(uvw * PAGE_RESOLUTION_F)), vec3<i32>(0), max_page);
    let l_brick = textureLoad(page_table, l_page, 0).r;
    if (l_brick == EMPTY_BRICK) {
      let s_exit = page_exit_t(world, light_dir, light_inv, l_page);
      let k_next = floor(max(s_exit, s) / SHADOW_STEP - 0.5) + 1.0;
      s = (k_next + 0.5) * SHADOW_STEP;
      continue;
    }

    let local_f = clamp((uvw * PAGE_RESOLUTION_F - vec3<f32>(l_page)) * 8.0, vec3<f32>(0.0), vec3<f32>(8.0));
    let dens = textureSampleLevel(scalars_pool, linear_sampler, pool_uvw_in_brick(l_brick, local_f), 0.0).r;
    tau_light += max(dens, 0.0) * SHADOW_STEP;
    s += SHADOW_STEP;
  }

  textureStore(light_out, texel, vec4<f32>(tau_light, 0.0, 0.0, 0.0));
}

const WIRE_HULL_ALPHA: f32 = 0.58;
const WIRE_INNER_ALPHA: f32 = 0.16;

fn brick_edge_alpha(ro: vec3<f32>, rd: vec3<f32>, t_hit: f32, screen_h: f32) -> f32 {
  let local = fract((ro + rd * t_hit + vec3<f32>(0.5)) * PAGE_RESOLUTION_F);
  let edge = min(local, vec3<f32>(1.0) - local);
  // Keep ~1.5 screen pixels wide at both far and close zoom so lines stay crisp.
  let reach = clamp((1.65 / screen_h) * max(t_hit, 0.015) * PAGE_RESOLUTION_F, 0.014, 0.32);
  let d_xy = max(edge.x, edge.y);
  let d_xz = max(edge.x, edge.z);
  let d_yz = max(edge.y, edge.z);
  let d_edge = min(min(d_xy, d_xz), d_yz);
  return 1.0 - smoothstep(reach * 0.45, reach, d_edge);
}

fn page_occupied(cell: vec3<i32>) -> bool {
  if (any(cell < vec3<i32>(0)) || any(cell >= vec3<i32>(PAGE_RESOLUTION))) {
    return false;
  }
  return textureLoad(page_table, cell, 0).r != EMPTY_BRICK;
}

fn wire_alpha(ro: vec3<f32>, rd: vec3<f32>, t_enter: f32, t_exit: f32, screen_h: f32) -> f32 {
  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);
  let p = ro + rd * t_enter + vec3<f32>(0.5);
  var cell = clamp(vec3<i32>(floor(min(p, vec3<f32>(0.9999)) * PAGE_RESOLUTION_F)), vec3<i32>(0), max_page);
  var step_x = 0;
  var step_y = 0;
  var step_z = 0;
  var t_max_x = 1e30;
  var t_max_y = 1e30;
  var t_max_z = 1e30;
  var t_delta_x = 1e30;
  var t_delta_y = 1e30;
  var t_delta_z = 1e30;
  let cell_size = 1.0 / PAGE_RESOLUTION_F;
  if (abs(rd.x) >= 1e-8) {
    step_x = select(-1, 1, rd.x > 0.0);
    let next = (f32(cell.x) + select(0.0, 1.0, step_x > 0)) * cell_size;
    t_max_x = t_enter + (next - p.x) / rd.x;
    t_delta_x = abs(cell_size / rd.x);
  }
  if (abs(rd.y) >= 1e-8) {
    step_y = select(-1, 1, rd.y > 0.0);
    let next = (f32(cell.y) + select(0.0, 1.0, step_y > 0)) * cell_size;
    t_max_y = t_enter + (next - p.y) / rd.y;
    t_delta_y = abs(cell_size / rd.y);
  }
  if (abs(rd.z) >= 1e-8) {
    step_z = select(-1, 1, rd.z > 0.0);
    let next = (f32(cell.z) + select(0.0, 1.0, step_z > 0)) * cell_size;
    t_max_z = t_enter + (next - p.z) / rd.z;
    t_delta_z = abs(cell_size / rd.z);
  }

  var alpha = 0.0;
  if (page_occupied(cell)) {
    alpha = max(alpha, brick_edge_alpha(ro, rd, t_enter, screen_h) * WIRE_HULL_ALPHA);
  }

  let max_wire_steps = PAGE_RESOLUTION * 4;
  for (var n = 0; n < max_wire_steps; n++) {
    if (alpha >= WIRE_HULL_ALPHA - 0.002) {
      break;
    }
    var axis = 0;
    var t_cross = t_max_x;
    if (t_max_y < t_cross) {
      axis = 1;
      t_cross = t_max_y;
    }
    if (t_max_z < t_cross) {
      axis = 2;
      t_cross = t_max_z;
    }
    if (t_cross > t_exit) {
      break;
    }
    let occupied = page_occupied(cell);
    var next = cell;
    if (axis == 0) {
      next.x += step_x;
      t_max_x += t_delta_x;
    } else if (axis == 1) {
      next.y += step_y;
      t_max_y += t_delta_y;
    } else {
      next.z += step_z;
      t_max_z += t_delta_z;
    }
    let next_occ = page_occupied(next);
    if (occupied || next_occ) {
      let edge_w = brick_edge_alpha(ro, rd, t_cross, screen_h);
      let weight = select(WIRE_INNER_ALPHA, WIRE_HULL_ALPHA, occupied != next_occ);
      alpha = max(alpha, edge_w * weight);
    }
    if (any(next < vec3<i32>(0)) || any(next > max_page)) {
      break;
    }
    cell = next;
  }
  return alpha;
}

fn backdrop(rd: vec3<f32>) -> vec3<f32> {
  let up = clamp(rd.y * 0.5 + 0.5, 0.0, 1.0);
  return mix(vec3<f32>(0.23, 0.235, 0.245), vec3<f32>(0.12, 0.124, 0.135), smoothstep(0.2, 1.0, up));
}

// Box-filtered checker. p is in tile units; fw is the pixel footprint in those same units.
fn checkers(p: vec2<f32>, fw: f32) -> f32 {
  let w = vec2<f32>(clamp(fw, 1e-3, 1.5));
  let i = 2.0 * (
    abs(fract((p - 0.5 * w) * 0.5) - 0.5) - abs(fract((p + 0.5 * w) * 0.5) - 0.5)
  ) / w;
  return clamp(0.5 - 0.5 * i.x * i.y, 0.0, 1.0);
}

fn floor_shadow(p: vec3<f32>, jitter: f32) -> f32 {
  if (debug_view.smoke == 0u || max(abs(p.x), abs(p.z)) > 1.7) {
    return 1.0;
  }
  let light_dir = sun_dir();
  let inv = safe_inv_dir(light_dir);
  let origin = vec3<f32>(p.x, FLOOR_Y + 2.0 / VIRTUAL_SIZE_F, p.z);
  let span = cube_span(origin, inv);
  let t0 = max(span.x, 0.0);
  let t1 = span.y;
  if (t0 >= t1) {
    return 1.0;
  }
  // Short steps inside occupied bricks, and page skips through empty space,
  // so a small puff still casts a readable shadow.
  let step = 6.0 / VIRTUAL_SIZE_F;
  var s = t0 + step * (0.35 + 0.4 * jitter);
  var tau = 0.0;
  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);
  for (var i = 0; i < 24; i++) {
    if (s >= t1 || tau > 0.14) {
      break;
    }
    let world = origin + light_dir * s;
    let uvw = world + vec3<f32>(0.5);
    if (any(uvw <= vec3<f32>(0.0)) || any(uvw >= vec3<f32>(1.0))) {
      break;
    }
    let page = clamp(vec3<i32>(floor(uvw * PAGE_RESOLUTION_F)), vec3<i32>(0), max_page);
    let brick_id = textureLoad(page_table, page, 0).r;
    if (brick_id == EMPTY_BRICK) {
      let s_exit = page_exit_t(origin, light_dir, inv, page);
      s = max(s_exit, s) + step * 0.35;
      continue;
    }
    let local_f = clamp((uvw * PAGE_RESOLUTION_F - vec3<f32>(page)) * 8.0, vec3<f32>(0.0), vec3<f32>(8.0));
    let dens = max(textureSampleLevel(scalars_pool, linear_sampler, pool_uvw_in_brick(brick_id, local_f), 0.0).r, 0.0);
    tau += dens * step;
    s += step;
  }
  return exp(-tau * 42.0);
}

fn shade_floor(p: vec3<f32>, rd: vec3<f32>, t: f32, screen_h: f32, jitter: f32) -> vec3<f32> {
  let sky = backdrop(rd);
  let ground_dist = length(p.xz);
  if (ground_dist > 36.0) {
    return sky;
  }
  let fw = (t * 2.0 / max(screen_h, 1.0)) / max(abs(rd.y), 0.03);
  let k = checkers(p.xz / FLOOR_TILE, fw / FLOOR_TILE);
  let albedo = mix(vec3<f32>(0.175, 0.18, 0.19), vec3<f32>(0.50, 0.485, 0.46), k);
  var col = albedo * mix(0.32, 1.0, floor_shadow(p, jitter));
  let facing = smoothstep(0.0, 0.18, abs(rd.y));
  let dist_fade = smoothstep(14.0, 32.0, ground_dist);
  return mix(sky, col, facing * (1.0 - dist_fade));
}

// Closest approach of the ray (t > 0) to a segment. Returns (distance, t).
fn ray_segment(ro: vec3<f32>, rd: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec2<f32> {
  let ab = b - a;
  let ao = ro - a;
  let ab_ab = dot(ab, ab);
  let rd_ab = dot(rd, ab);
  let ao_rd = dot(ao, rd);
  let ao_ab = dot(ao, ab);
  let denom = ab_ab - rd_ab * rd_ab;
  var u = 0.0;
  if (abs(denom) > 1e-6) {
    u = clamp((ao_ab - ao_rd * rd_ab) / denom, 0.0, 1.0);
  } else {
    u = clamp(ao_ab / max(ab_ab, 1e-8), 0.0, 1.0);
  }
  let t = dot(rd, a + ab * u - ro);
  if (t <= 0.001) {
    return vec2<f32>(1e9, -1.0);
  }
  return vec2<f32>(length(ro + rd * t - (a + ab * u)), t);
}

fn cover_from_dist(dist: f32, t: f32, screen_h: f32, radius_px: f32) -> vec2<f32> {
  if (t <= 0.001) {
    return vec2<f32>(0.0, 0.0);
  }
  let px = t * (2.0 / max(screen_h, 1.0));
  if (dist > px * (radius_px + 1.6)) {
    return vec2<f32>(0.0, 0.0);
  }
  let inner = 1.0 - smoothstep(px * 0.15, px * radius_px, dist);
  let outer = 1.0 - smoothstep(px * radius_px, px * (radius_px + 1.05), dist);
  return vec2<f32>(inner, outer);
}

// Eight corners of the virtual domain, each a small red joint with three short ticks
// running inward along the box edges.
fn corner_cover(ro: vec3<f32>, rd: vec3<f32>, screen_h: f32) -> vec2<f32> {
  var cover = vec2<f32>(0.0, 0.0);
  for (var i = 0u; i < 8u; i++) {
    let sx = select(-1.0, 1.0, (i & 1u) != 0u);
    let sy = select(-1.0, 1.0, (i & 2u) != 0u);
    let sz = select(-1.0, 1.0, (i & 4u) != 0u);
    let c = vec3<f32>(sx, sy, sz) * 0.5;
    let to_c = c - ro;
    let t_c = dot(to_c, rd);
    if (t_c > 0.001) {
      cover = max(cover, cover_from_dist(length(to_c - rd * t_c), t_c, screen_h, 2.5));
    }
    let ax = vec3<f32>(-sx * CORNER_TICK, 0.0, 0.0);
    let ay = vec3<f32>(0.0, -sy * CORNER_TICK, 0.0);
    let az = vec3<f32>(0.0, 0.0, -sz * CORNER_TICK);
    let hx = ray_segment(ro, rd, c, c + ax);
    let hy = ray_segment(ro, rd, c, c + ay);
    let hz = ray_segment(ro, rd, c, c + az);
    cover = max(cover, cover_from_dist(hx.x, hx.y, screen_h, 1.25));
    cover = max(cover, cover_from_dist(hy.x, hy.y, screen_h, 1.25));
    cover = max(cover, cover_from_dist(hz.x, hz.y, screen_h, 1.25));
  }
  return cover;
}

@compute @workgroup_size(8, 8)
fn present(@builtin(global_invocation_id) id: vec3<u32>) {
  let screen_size = textureDimensions(screen);
  if (id.x >= screen_size.x || id.y >= screen_size.y) {
    return;
  }

  let size = vec2<f32>(screen_size);
  var uv = (vec2<f32>(id.xy) + vec2<f32>(0.5)) / size * 2.0 - vec2<f32>(1.0);
  uv.x *= size.x / size.y;
  uv.y = -uv.y;

  let ray_dir = normalize(camera.forward + camera.right * uv.x + camera.up * uv.y);
  let inv_dir = safe_inv_dir(ray_dir);
  let hit = cube_span(camera.pos, inv_dir);
  let t_near = max(hit.x, 0.0);
  let t_far = hit.y;
  let hits_volume = t_near < t_far;

  var t_floor = 0.0;
  var hits_floor = false;
  if (ray_dir.y < -1e-5) {
    t_floor = (FLOOR_Y - camera.pos.y) / ray_dir.y;
    hits_floor = t_floor > 0.004 && t_floor < 80.0;
  }

  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);
  let jitter = interleaved_gradient(vec2<f32>(id.xy));
  let base_step = clamp(max(t_near, 0.08) * 0.0022, NEAR_STEP, FAR_STEP);
  var t = t_near + base_step * jitter;
  var transmittance = 1.0;
  var accum = vec3<f32>(0.0);

  if (debug_view.smoke != 0u && hits_volume) {
    let max_cell_iters = PAGE_RESOLUTION * 4;
    for (var cell_iter = 0; cell_iter < max_cell_iters; cell_iter++) {
      if (t >= t_far || transmittance < 0.008) {
        break;
      }

      let uvw0 = camera.pos + ray_dir * t + vec3<f32>(0.5);
      let page = clamp(vec3<i32>(floor(uvw0 * PAGE_RESOLUTION_F)), vec3<i32>(0), max_page);
      let t_cell_exit = page_exit_t(camera.pos, ray_dir, inv_dir, page);
      let brick_id = textureLoad(page_table, page, 0).r;

      let step_size = clamp(t * 0.0022, NEAR_STEP, FAR_STEP);

      if (brick_id == EMPTY_BRICK) {
        let k_next = floor((max(t_cell_exit, t) - t_near) / step_size - jitter) + 1.0;
        t = t_near + (k_next + jitter) * step_size;
        continue;
      }

      let t_limit = min(t_cell_exit, t_far);
      for (var sub = 0; sub < 28; sub++) {
        if (t > t_limit || t >= t_far || transmittance < 0.008) {
          break;
        }
        let world = camera.pos + ray_dir * t;
        let uvw = world + vec3<f32>(0.5);
        let local_f = clamp((uvw * PAGE_RESOLUTION_F - vec3<f32>(page)) * 8.0, vec3<f32>(0.0), vec3<f32>(8.0));
        let pool_uvw = pool_uvw_in_brick(brick_id, local_f);

        if (debug_view.mode == 2u) {
          let vel = textureSampleLevel(velocity_pool, linear_sampler, pool_uvw, 0.0).xyz;
          let mag = length(vel) * 0.22;
          if (mag > 0.004) {
            let step_tr = exp(-mag * 18.0 * step_size);
            let col = normalize(abs(vel) + vec3<f32>(1e-4));
            accum += transmittance * (1.0 - step_tr) * col * 1.4;
            transmittance *= step_tr;
          }
        } else if (debug_view.mode == 3u) {
          let p = textureSampleLevel(pressure_pool, linear_sampler, pool_uvw, 0.0).x;
          let mag = abs(p) * 0.35;
          if (mag > 0.003) {
            let step_tr = exp(-mag * 20.0 * step_size);
            let col = select(vec3<f32>(0.2, 0.55, 1.0), vec3<f32>(1.0, 0.42, 0.15), p >= 0.0);
            accum += transmittance * (1.0 - step_tr) * col * 1.5;
            transmittance *= step_tr;
          }
        } else {
          let voxel = textureSampleLevel(scalars_pool, linear_sampler, pool_uvw, 0.0);
          let raw_density = voxel.r;
          if (raw_density > 0.005) {
            // Sharpen soft linear transitions slightly so thin tendrils stay crisp at macro zoom.
            let density = pow(raw_density, 1.12) * 1.08;
            let step_tr = exp(-density * SIGMA * step_size);
            let tau_sun = textureSampleLevel(light_pool, linear_sampler, pool_uvw, 0.0).r;
            let sun_trans = exp(-max(tau_sun, 0.0) * SHADOW_SIGMA);
            let albedo = clamp(voxel.gba / max(raw_density, 1e-4), vec3<f32>(0.0), vec3<f32>(1.0));
            let sky_ambient = mix(
              vec3<f32>(0.08, 0.095, 0.145),
              vec3<f32>(0.19, 0.22, 0.30),
              clamp(uvw.y, 0.0, 1.0),
            );
            let scattering = albedo * (LIGHT_COLOR * 1.48 * sun_trans + sky_ambient);
            accum += transmittance * (1.0 - step_tr) * scattering;
            transmittance *= step_tr;
          }
        }
        t += step_size;
      }

      if (t <= t_cell_exit) {
        let k_next = floor((max(t_cell_exit, t) - t_near) / step_size - jitter) + 1.0;
        t = t_near + (k_next + jitter) * step_size;
      }
    }
  }

  let smoke_t = transmittance;
  if (smoke_t > 0.012) {
    if (hits_floor) {
      let ground = camera.pos + ray_dir * t_floor;
      accum += shade_floor(ground, ray_dir, t_floor, size.y, jitter) * smoke_t;
    } else {
      accum += backdrop(ray_dir) * smoke_t;
    }
  }

  if (debug_view.wireframe != 0u && hits_volume) {
    let w_alpha = wire_alpha(camera.pos, ray_dir, t_near, t_far, size.y);
    let cover = w_alpha * mix(0.5, 1.0, smoke_t);
    accum = mix(accum, vec3<f32>(0.62, 0.88, 1.0), cover);
  }

  let mark = corner_cover(camera.pos, ray_dir, size.y);
  let halo = clamp(mark.y - mark.x, 0.0, 1.0);
  if (halo > 0.001) {
    accum = mix(accum, accum * vec3<f32>(0.14, 0.02, 0.015), halo);
  }
  if (mark.x > 0.001) {
    accum = mix(accum, vec3<f32>(0.98, 0.14, 0.09), mark.x);
  }

  textureStore(screen, vec2<i32>(id.xy), vec4<f32>(accum, 1.0));
}
