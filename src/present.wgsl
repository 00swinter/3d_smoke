// Appended to sparse.wgsl.
// 1) bake_light: indirect pass caching Beer-Lambert shadow optical depth into the sparse 320³ light pool.
// 2) present: 128³ page-table empty-space skipping volumetric raymarcher with adaptive close-up stepping.

const SIGMA: f32 = 56.0;
const FAR_STEP: f32 = 1.35 / VIRTUAL_SIZE_F;
const NEAR_STEP: f32 = 0.35 / VIRTUAL_SIZE_F;
const SHADOW_STEP: f32 = 1.0 / 48.0;
const SHADOW_SIGMA: f32 = 24.0;
const LIGHT_COLOR: vec3<f32> = vec3<f32>(1.14, 1.01, 0.89);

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
  let light_dir = normalize(vec3<f32>(0.48, 1.0, 0.34));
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
  // Keep ~1.5 screen pixels wide at both far and close zoom so lines stay crisp against black.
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
  if (t_near >= t_far) {
    textureStore(screen, vec2<i32>(id.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
    return;
  }

  let max_page = vec3<i32>(PAGE_RESOLUTION - 1);
  let jitter = interleaved_gradient(vec2<f32>(id.xy));
  let base_step = clamp(max(t_near, 0.08) * 0.0022, NEAR_STEP, FAR_STEP);
  var t = t_near + base_step * jitter;
  var transmittance = 1.0;
  var accum = vec3<f32>(0.0);

  if (debug_view.smoke != 0u) {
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

  if (debug_view.wireframe != 0u) {
    let w_alpha = wire_alpha(camera.pos, ray_dir, t_near, t_far, size.y);
    if (w_alpha > 0.0) {
      accum += vec3<f32>(0.62, 0.88, 1.0) * (w_alpha * mix(0.4, 1.0, transmittance));
    }
  }

  textureStore(screen, vec2<i32>(id.xy), vec4<f32>(accum, 1.0));
}
