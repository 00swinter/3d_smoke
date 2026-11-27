@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var pressure_in: texture_3d<f32>;
@group(0) @binding(2) var velocity_out: texture_storage_3d<rgba32float, write>;

// Five open faces are ambient atmosphere. The floor (y = 0) is the only solid wall.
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

// Pass C. vel -= grad(p). The floor normal stays zero here.
// The outflow pass then re-extrapolates the five open faces.
@compute @workgroup_size(4, 4, 4)
fn subtract(@builtin(global_invocation_id) id: vec3<u32>) {
  let size = vec3<i32>(textureDimensions(velocity_in));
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
  if (id.y == 0u) { vel.y = 0.0; }
  textureStore(velocity_out, c, vec4(vel, 0.0));
}
