// Appended to sparse.wgsl. Indirect over active bricks: injects structured filamentary smoke & momentum.

const BRUSH_SIGMA: f32 = 0.42;
const BRUSH_FLOOR: f32 = 0.035;
const VELOCITY_PUSH: f32 = 1.35;
const MAX_EMIT_SPEED: f32 = 14.5;

fn emit_hash13(p: vec3<f32>) -> f32 {
  var p3 = fract(p * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

fn emit_noise3(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let n00 = mix(emit_hash13(i), emit_hash13(i + vec3<f32>(1.0, 0.0, 0.0)), u.x);
  let n10 = mix(emit_hash13(i + vec3<f32>(0.0, 1.0, 0.0)), emit_hash13(i + vec3<f32>(1.0, 1.0, 0.0)), u.x);
  let n01 = mix(emit_hash13(i + vec3<f32>(0.0, 0.0, 1.0)), emit_hash13(i + vec3<f32>(1.0, 0.0, 1.0)), u.x);
  let n11 = mix(emit_hash13(i + vec3<f32>(0.0, 1.0, 1.0)), emit_hash13(i + vec3<f32>(1.0, 1.0, 1.0)), u.x);
  return mix(mix(n00, n10, u.y), mix(n01, n11, u.y), u.z);
}

// 3-octave 3D filamentary FBM at 2..8 voxel scales so 16-voxel emitter puffs have crisp sub-brick structure.
fn filament_fbm(vpos: vec3<f32>, t: f32) -> f32 {
  let shift = vec3<f32>(t * 0.35, -t * 0.55, t * 0.28);
  var q = vpos * 0.125 + shift;
  var sum = 0.0;
  var amp = 0.55;
  for (var i = 0; i < 3; i++) {
    sum += amp * emit_noise3(q);
    q = q * 2.07 + vec3<f32>(11.3, 7.1, 5.7);
    amp *= 0.5;
  }
  return clamp(smoothstep(0.22, 0.78, sum) * 1.35 + 0.15, 0.15, 1.5);
}

fn capsule_dist(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> f32 {
  let ab = b - a;
  let len2 = dot(ab, ab);
  if (len2 < 1e-4) {
    return length(p - b);
  }
  let h = clamp(dot(p - a, ab) / len2, 0.0, 1.0);
  return length(p - (a + ab * h));
}

fn organic_falloff(dist: f32, radius: f32, warp_noise: f32) -> f32 {
  if (dist > radius * 1.15) {
    return 0.0;
  }
  let warped = max(dist + (warp_noise - 0.65) * radius * 0.42, 0.0);
  if (warped > radius) {
    return 0.0;
  }
  let sigma = max(radius * BRUSH_SIGMA, 1e-3);
  let edge_taper = smoothstep(radius, radius * 0.58, warped);
  return exp(-0.5 * warped * warped / (sigma * sigma)) * edge_taper;
}

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var<uniform> emitter: Emitter;
@group(0) @binding(3) var scalars_in: texture_3d<f32>;
@group(0) @binding(4) var scalars_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var velocity_in: texture_3d<f32>;
@group(0) @binding(6) var velocity_out: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(8, 8, 8)
fn emit_scalar(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  var next = textureLoad(scalars_in, texel, 0);

  if (emitter.painting > 0.5 && emitter.dose > 0.0) {
    let d = capsule_dist(vpos, emitter.prev_center, emitter.center);
    if (d <= emitter.radius * 1.15) {
      let detail = filament_fbm(vpos, emitter.time);
      let w = organic_falloff(d, emitter.radius, detail);
      if (w >= BRUSH_FLOOR) {
        let added = w * detail * emitter.dose;
        next = vec4<f32>(next.r + added, next.gba + emitter.color * added);
      }
    }
  }

  if (emitter.burst_dose > 0.0) {
    let bd = length(vpos - emitter.burst_center);
    if (bd <= emitter.burst_radius * 1.15) {
      let detail = filament_fbm(vpos * 1.25 + vec3<f32>(31.0), emitter.time * 1.4);
      let bw = organic_falloff(bd, emitter.burst_radius, detail);
      if (bw >= BRUSH_FLOOR) {
        let added = bw * detail * emitter.burst_dose;
        next = vec4<f32>(next.r + added, next.gba + emitter.burst_color * added);
      }
    }
  }

  textureStore(scalars_out, texel, min(next, vec4<f32>(16.0)));
}

@compute @workgroup_size(8, 8, 8)
fn emit_velocity(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let vpos = vec3<f32>(global_voxel) + vec3<f32>(0.5);
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  var vel = textureLoad(velocity_in, texel, 0).xyz;

  if (emitter.painting > 0.5 && dot(emitter.inject, emitter.inject) > 0.0) {
    let d = capsule_dist(vpos, emitter.prev_center, emitter.center);
    if (d <= emitter.radius) {
      let sigma = max(emitter.radius * BRUSH_SIGMA, 1e-3);
      let w = exp(-0.5 * d * d / (sigma * sigma));
      if (w >= BRUSH_FLOOR) {
        vel += emitter.inject * w * VELOCITY_PUSH;
      }
    }
  }

  let speed = length(vel);
  if (speed > MAX_EMIT_SPEED) {
    vel *= MAX_EMIT_SPEED / speed;
  }

  textureStore(velocity_out, texel, vec4<f32>(vel, 0.0));
}
