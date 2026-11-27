struct Emitter {
  center: vec3<f32>,
  radius: f32,
  vel_size: vec3<f32>,
}

// center and radius are in velocity voxels. Scale them onto whichever grid this dispatch writes.
fn outside_emitter(id: vec3<u32>, size: vec3<f32>, center: vec3<f32>, radius: f32, vel_size: vec3<f32>) -> bool {
  let scale = size / vel_size;
  let local = (vec3<f32>(id) - center * scale) / scale;
  return length(local) > radius;
}

@group(0) @binding(0) var scalars_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(1) var<uniform> emitter: Emitter;

// Stamps the sphere on the scalar grid. r = density, g = temperature, b = fuel.
// Advection has already filled the other cells.
@compute @workgroup_size(4, 4, 4)
fn emit_scalar(@builtin(global_invocation_id) id: vec3<u32>) {
  let size_u = textureDimensions(scalars_out);
  if (any(id >= size_u)) {
    return;
  }
  if (outside_emitter(id, vec3<f32>(size_u), emitter.center, emitter.radius, emitter.vel_size)) {
    return;
  }

  textureStore(scalars_out, vec3<i32>(id), vec4(1.0, 0.0, 0.0, 0.0));
}

@group(0) @binding(2) var velocity_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var<uniform> velocity_emitter: Emitter;

// Same sphere on the velocity grid. Velocity stays in coarse voxels per time unit.
@compute @workgroup_size(4, 4, 4)
fn emit_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
  let size_u = textureDimensions(velocity_out);
  if (any(id >= size_u)) {
    return;
  }
  if (outside_emitter(id, vec3<f32>(size_u), velocity_emitter.center, velocity_emitter.radius, velocity_emitter.vel_size)) {
    return;
  }

  textureStore(velocity_out, vec3<i32>(id), vec4(0.0, 2.0, 0.0, 0.0));
}
