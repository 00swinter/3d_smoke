@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var pressure_in: texture_3d<f32>;
@group(0) @binding(2) var velocity_out: texture_storage_3d<rgba32float, write>;

fn pressure_at(coord: vec3<i32>, size: vec3<i32>, fallback: f32) -> f32 {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return fallback;
  }
  return textureLoad(pressure_in, coord, 0).x;
}

// Pass C. vel -= grad(p). Normal velocity on the box walls is zero.
@compute @workgroup_size(4, 4, 4)
fn subtract(@builtin(global_invocation_id) id: vec3<u32>) {
  let size_u = textureDimensions(velocity_in);
  let size = vec3<i32>(size_u);
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }

  let center = textureLoad(pressure_in, c, 0).x;
  let grad = vec3(
    pressure_at(c + vec3(1, 0, 0), size, center) - pressure_at(c - vec3(1, 0, 0), size, center),
    pressure_at(c + vec3(0, 1, 0), size, center) - pressure_at(c - vec3(0, 1, 0), size, center),
    pressure_at(c + vec3(0, 0, 1), size, center) - pressure_at(c - vec3(0, 0, 1), size, center),
  );
  var vel = textureLoad(velocity_in, c, 0).xyz - 0.5 * grad;
  if (id.x == 0u || id.x + 1u == size_u.x) { vel.x = 0.0; }
  if (id.y == 0u || id.y + 1u == size_u.y) { vel.y = 0.0; }
  if (id.z == 0u || id.z + 1u == size_u.z) { vel.z = 0.0; }
  textureStore(velocity_out, c, vec4(vel, 0.0));
}
