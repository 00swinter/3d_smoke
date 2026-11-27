@group(0) @binding(0) var pressure_in: texture_3d<f32>;
@group(0) @binding(1) var rhs_in: texture_3d<f32>;
@group(0) @binding(2) var residual_out: texture_storage_3d<r32float, write>;

fn pressure_at(coord: vec3<i32>, size: vec3<i32>, fallback: f32) -> f32 {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return fallback;
  }
  return textureLoad(pressure_in, coord, 0).x;
}

// Pass C. rhs - laplacian(p). Walls copy the center pressure, same as Jacobi.
@compute @workgroup_size(4, 4, 4)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec3<i32>(textureDimensions(pressure_in));
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }

  let center = textureLoad(pressure_in, c, 0).x;
  let sum = pressure_at(c - vec3(1, 0, 0), size, center)
    + pressure_at(c + vec3(1, 0, 0), size, center)
    + pressure_at(c - vec3(0, 1, 0), size, center)
    + pressure_at(c + vec3(0, 1, 0), size, center)
    + pressure_at(c - vec3(0, 0, 1), size, center)
    + pressure_at(c + vec3(0, 0, 1), size, center);
  let rhs = textureLoad(rhs_in, c, 0).x;
  textureStore(residual_out, c, vec4(rhs - (sum - 6.0 * center)));
}
