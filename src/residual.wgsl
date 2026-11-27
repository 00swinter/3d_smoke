@group(0) @binding(0) var pressure_in: texture_3d<f32>;
@group(0) @binding(1) var rhs_in: texture_3d<f32>;
@group(0) @binding(2) var residual_out: texture_storage_3d<r32float, write>;

// Five open faces are ambient atmosphere. The floor (y = 0) is the only solid wall.
// Same stencil as Jacobi, on every V-cycle level.
fn is_open(coord: vec3<i32>, size: vec3<i32>) -> bool {
  return coord.x == 0 || coord.z == 0 || coord.x + 1 == size.x || coord.y + 1 == size.y || coord.z + 1 == size.z;
}

fn pressure_at(coord: vec3<i32>, size: vec3<i32>, center: f32) -> f32 {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    let below_floor = coord.y < 0 && coord.x >= 0 && coord.x < size.x && coord.z >= 0 && coord.z < size.z;
    if (below_floor) {
      return center;
    }
    return 0.0;
  }
  if (is_open(coord, size)) {
    return 0.0;
  }
  return textureLoad(pressure_in, coord, 0).x;
}

// Pass C. rhs - laplacian(p). Same stencil as Jacobi: Dirichlet p = 0 on the open faces, Neumann on the floor.
@compute @workgroup_size(4, 4, 4)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec3<i32>(textureDimensions(pressure_in));
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }
  if (is_open(c, size)) {
    textureStore(residual_out, c, vec4(0.0));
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
