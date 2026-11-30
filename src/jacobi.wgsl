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

// 0: rhs is r32float (.x). 1: rhs is velocity alpha, where divergence was packed.
override RHS_ALPHA: f32 = 0.0;

@group(0) @binding(0) var pressure_in: texture_3d<f32>;
@group(0) @binding(1) var divergence_in: texture_3d<f32>;
@group(0) @binding(2) var pressure_out: texture_storage_3d<rgba16float, write>;

// Five open faces are ambient atmosphere. The floor (y = 0) is the only solid wall.
// The same entry point runs on every V-cycle level.
fn is_open(coord: vec3<i32>, size: vec3<i32>) -> bool {
  return coord.x == 0 || coord.z == 0 || coord.x + 1 == size.x || coord.y + 1 == size.y || coord.z + 1 == size.z;
}

fn pressure_at(coord: vec3<i32>, size: vec3<i32>, center: f32) -> f32 {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    // Floor ghost only. A sample that also leaves through an open face is atmosphere.
    let below_floor = coord.y < 0 && coord.x >= 0 && coord.x < size.x && coord.z >= 0 && coord.z < size.z;
    if (below_floor) {
      return center;
    }
    // x < 0, x >= size.x, z < 0, z >= size.z, y >= size.y: Dirichlet p = 0.
    return 0.0;
  }
  if (is_open(coord, size)) {
    return 0.0;
  }
  return textureLoad(pressure_in, coord, 0).x;
}

// Pass C. Weighted Jacobi for laplacian(p) = divergence.
// Open boundaries are Dirichlet p = 0. The floor copies the center pressure.
// omega = 0.8 damps the checkerboard mode that unweighted Jacobi flips every step.
@compute @workgroup_size(8, 8, 4)
fn jacobi(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let id = sparse_id(global_id, local_id, workgroup_id);
  let size = vec3<i32>(textureDimensions(pressure_in));
  let c = vec3<i32>(id);
  if (any(c >= size)) {
    return;
  }
  if (is_open(c, size)) {
    textureStore(pressure_out, c, vec4(0.0));
    return;
  }

  let center = textureLoad(pressure_in, c, 0).x;
  let sum = pressure_at(c - vec3(1, 0, 0), size, center)
    + pressure_at(c + vec3(1, 0, 0), size, center)
    + pressure_at(c - vec3(0, 1, 0), size, center)
    + pressure_at(c + vec3(0, 1, 0), size, center)
    + pressure_at(c - vec3(0, 0, 1), size, center)
    + pressure_at(c + vec3(0, 0, 1), size, center);
  let rhs = textureLoad(divergence_in, c, 0);
  let div = select(rhs.x, rhs.w, RHS_ALPHA > 0.5);
  let p_jacobi = (sum - div) / 6.0;
  textureStore(pressure_out, c, vec4(mix(center, p_jacobi, 0.8)));
}
