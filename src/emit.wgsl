struct Emitter {
  center: vec3<f32>,
  radius: f32,
  vel_size: vec3<f32>,
  // 1 while the left button is held.
  painting: f32,
  // Cursor velocity on the view plane, in velocity voxels per time unit.
  inject: vec3<f32>,
  pad0: f32,
  // Straight RGB of the brush. Stored premultiplied by density.
  color: vec3<f32>,
}

// Sigma as a fraction of the brush radius. The peak sits on the cursor and the
// stamp is nearly gone at the radius, instead of a flat ball.
const BRUSH_SIGMA = 0.36;
const BRUSH_FLOOR = 0.02;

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

@group(0) @binding(0) var scalars_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(1) var<uniform> emitter: Emitter;

// Stamps the brush on the scalar grid while the button is held. r = density, gba = density * color.
// Advection has already filled the other cells.
@compute @workgroup_size(4, 4, 4)
fn emit_scalar(@builtin(global_invocation_id) id: vec3<u32>) {
  let size_u = textureDimensions(scalars_out);
  if (any(id >= size_u)) {
    return;
  }
  if (emitter.painting < 0.5) {
    return;
  }
  let size = vec3<f32>(size_u);
  let weight = brush_weight(id, size, emitter.center, emitter.radius, emitter.vel_size);
  if (weight < BRUSH_FLOOR) {
    return;
  }
  textureStore(scalars_out, vec3<i32>(id), vec4(weight, emitter.color * weight));
}

@group(0) @binding(2) var velocity_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var<uniform> velocity_emitter: Emitter;

// Same sphere on the velocity grid. A still cursor leaves the flow alone:
// stamping zero would pin the sphere in place.
@compute @workgroup_size(4, 4, 4)
fn emit_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
  let size_u = textureDimensions(velocity_out);
  if (any(id >= size_u)) {
    return;
  }
  if (velocity_emitter.painting < 0.5) {
    return;
  }
  if (dot(velocity_emitter.inject, velocity_emitter.inject) == 0.0) {
    return;
  }

  let size = vec3<f32>(size_u);
  let weight = brush_weight(id, size, velocity_emitter.center, velocity_emitter.radius, velocity_emitter.vel_size);
  if (weight < BRUSH_FLOOR) {
    return;
  }
  textureStore(velocity_out, vec3<i32>(id), vec4(velocity_emitter.inject * weight, 0.0));
}
