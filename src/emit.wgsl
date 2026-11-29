// Appended to sparse.wgsl. Indirect over active bricks: injects brush & burst smoke and brush momentum.

const BRUSH_SIGMA: f32 = 0.38;
const BRUSH_FLOOR: f32 = 0.015;
const VELOCITY_PUSH: f32 = 1.35;
const MAX_EMIT_SPEED: f32 = 14.0;

fn gaussian_sphere(vpos: vec3<f32>, center: vec3<f32>, radius: f32) -> f32 {
  let dist = length(vpos - center);
  if (dist > radius) {
    return 0.0;
  }
  let sigma = max(radius * BRUSH_SIGMA, 1e-3);
  return exp(-0.5 * dist * dist / (sigma * sigma));
}

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var<uniform> emitter: Emitter;
@group(0) @binding(3) var scalars_in: texture_3d<f32>;
@group(0) @binding(4) var scalars_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var velocity_in: texture_3d<f32>;
@group(0) @binding(6) var velocity_out: texture_storage_3d<rgba16float, write>;

// r = density, gba = premultiplied density * color.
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
    let w = gaussian_sphere(vpos, emitter.center, emitter.radius);
    if (w >= BRUSH_FLOOR) {
      let added = w * emitter.dose;
      next = vec4<f32>(next.r + added, next.gba + emitter.color * added);
    }
  }

  if (emitter.burst_dose > 0.0) {
    let bw = gaussian_sphere(vpos, emitter.burst_center, emitter.burst_radius);
    if (bw >= BRUSH_FLOOR) {
      let added = bw * emitter.burst_dose;
      next = vec4<f32>(next.r + added, next.gba + emitter.burst_color * added);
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
    let w = gaussian_sphere(vpos, emitter.center, emitter.radius);
    if (w >= BRUSH_FLOOR) {
      vel += emitter.inject * w * VELOCITY_PUSH;
    }
  }

  let speed = length(vel);
  if (speed > MAX_EMIT_SPEED) {
    vel *= MAX_EMIT_SPEED / speed;
  }

  textureStore(velocity_out, texel, vec4<f32>(vel, 0.0));
}
