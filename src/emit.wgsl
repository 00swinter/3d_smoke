struct Emitter {
  center: vec3<f32>,
  radius: f32,
}

@group(0) @binding(0) var density: texture_storage_3d<r32float, write>;
@group(0) @binding(1) var velocity: texture_storage_3d<rgba32float, write>;
@group(0) @binding(2) var<uniform> emitter: Emitter;

// Pass A. Stamps the sphere only. Advection has already filled the other cells.
@compute @workgroup_size(4, 4, 4)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = textureDimensions(density);
  if (any(id >= size)) {
    return;
  }
  if (distance(vec3<f32>(id), emitter.center) > emitter.radius) {
    return;
  }

  let coord = vec3<i32>(id);
  textureStore(density, coord, vec4(1.0));
  textureStore(velocity, coord, vec4(0.0, 2.0, 0.0, 0.0));
}
