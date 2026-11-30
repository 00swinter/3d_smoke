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
@group(0) @binding(1) var velocity_out: texture_storage_3d<rgba16float, write>;

fn velocity_at(coord: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
  if (any(coord < vec3<i32>(0)) || any(coord >= size)) {
    return vec3<f32>(0.0);
  }
  return textureLoad(velocity_in, coord, 0).xyz;
}

fn is_open(coord: vec3<i32>, size: vec3<i32>) -> bool {
  return coord.x == 0 || coord.z == 0 || coord.x + 1 == size.x || coord.y + 1 == size.y || coord.z + 1 == size.z;
}

// Pass C. Central difference, packed into velocity alpha so the Poisson solve
// can read it without a second volume. Open faces are Dirichlet, so their RHS is zero.
// The floor still sees a solid wall outside the grid.
@compute @workgroup_size(8, 8, 4)
fn divergence(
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
  let vel = textureLoad(velocity_in, c, 0).xyz;
  if (is_open(c, size)) {
    textureStore(velocity_out, c, vec4(vel, 0.0));
    return;
  }

  let left = velocity_at(c - vec3(1, 0, 0), size);
  let right = velocity_at(c + vec3(1, 0, 0), size);
  let down = velocity_at(c - vec3(0, 1, 0), size);
  let up = velocity_at(c + vec3(0, 1, 0), size);
  let back = velocity_at(c - vec3(0, 0, 1), size);
  let front = velocity_at(c + vec3(0, 0, 1), size);
  let div = 0.5 * ((right.x - left.x) + (up.y - down.y) + (front.z - back.z));
  textureStore(velocity_out, c, vec4(vel, div));
}
