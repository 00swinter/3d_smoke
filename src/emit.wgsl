struct SparseInfo {
  enabled: u32,
}

@group(1) @binding(0) var<storage, read> brick_origins: array<u32>;
@group(1) @binding(1) var<uniform> sparse_info: SparseInfo;

fn sparse_id(global_id: vec3<u32>, local_id: vec3<u32>, workgroup_id: vec3<u32>) -> vec3<u32> {
  if (sparse_info.enabled == 0u || workgroup_id.x >= arrayLength(&brick_origins)) {
    return global_id;
  }
  let packed = brick_origins[workgroup_id.x];
  let origin = vec3<u32>(packed & 0x3FFu, (packed >> 10u) & 0x3FFu, (packed >> 20u) & 0x3FFu);
  return origin + vec3<u32>(local_id.x, local_id.y, local_id.z + workgroup_id.y * 4u);
}

struct Emitter {
  center: vec3<f32>,
  radius: f32,
  vel_size: vec3<f32>,
  // 1 while the left button is held and the cursor is moving.
  painting: f32,
  // Cursor velocity on the view plane, in velocity voxels per time unit.
  inject: vec3<f32>,
  // Peak density added this frame, before the Gaussian. 0 when the cursor is still.
  dose: f32,
  // Straight RGB of the brush. Stored premultiplied by density.
  color: vec3<f32>,
}

// Sigma as a fraction of the brush radius. The peak sits on the cursor and the
// stamp is nearly gone at the radius, instead of a flat ball.
const BRUSH_SIGMA = 0.36;
const BRUSH_FLOOR = 0.02;
// Fraction of the cursor velocity added on top of the flow. The rest of the
// cell's velocity is left alone.
const VELOCITY_PUSH = 1.5;

// 1 at the cursor, falling off as a Gaussian, 0 outside the brush radius.
fn brush_weight(id: vec3<u32>, size: vec3<f32>, center: vec3<f32>, radius: f32, vel_size: vec3<f32>) -> f32 {
  let scale = size / vel_size;
  let local = (vec3<f32>(id) - center * scale) / scale;
  let dist = length(local);
  if (dist > radius) {
    return 0.0;
  }
  let sigma = max(radius * BRUSH_SIGMA, 1e-3);
  return exp(-0.5 * dist * dist / (sigma * sigma));
}

@group(0) @binding(0) var scalars_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(1) var<uniform> emitter: Emitter;
@group(0) @binding(2) var scalars_in: texture_3d<f32>;

// Adds a Gaussian dose on top of the advected scalars. r = density, gba = density * color.
@compute @workgroup_size(8, 8, 4)
fn emit_scalar(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size_u = textureDimensions(scalars_out);
  if (any(id >= size_u)) {
    return;
  }

  let coord = vec3<i32>(id);
  let prev = textureLoad(scalars_in, coord, 0);
  var next = prev;
  if (emitter.painting > 0.5 && emitter.dose > 0.0) {
    let weight = brush_weight(id, vec3<f32>(size_u), emitter.center, emitter.radius, emitter.vel_size);
    if (weight >= BRUSH_FLOOR) {
      let added = weight * emitter.dose;
      next = vec4(prev.r + added, prev.gba + emitter.color * added);
    }
  }
  textureStore(scalars_out, coord, next);
}

@group(0) @binding(3) var velocity_out: texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<uniform> velocity_emitter: Emitter;
@group(0) @binding(5) var velocity_in: texture_3d<f32>;

// Adds a push along the cursor motion. A still cursor leaves every cell alone.
@compute @workgroup_size(8, 8, 4)
fn emit_velocity(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size_u = textureDimensions(velocity_out);
  if (any(id >= size_u)) {
    return;
  }

  let coord = vec3<i32>(id);
  let prev = textureLoad(velocity_in, coord, 0);
  var vel = prev.xyz;
  if (velocity_emitter.painting > 0.5 && dot(velocity_emitter.inject, velocity_emitter.inject) > 0.0) {
    let weight = brush_weight(id, vec3<f32>(size_u), velocity_emitter.center, velocity_emitter.radius, velocity_emitter.vel_size);
    if (weight >= BRUSH_FLOOR) {
      vel += velocity_emitter.inject * weight * VELOCITY_PUSH;
    }
  }
  textureStore(velocity_out, coord, vec4(vel, 0.0));
}
