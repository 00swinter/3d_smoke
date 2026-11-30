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

@group(0) @binding(0) var velocity_in: texture_3d<f32>;
@group(0) @binding(1) var pressure_in: texture_3d<f32>;
@group(0) @binding(2) var velocity_out: texture_storage_3d<rgba16float, write>;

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
@compute @workgroup_size(8, 8, 4)
fn subtract(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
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
