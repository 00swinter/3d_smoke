// Appended to sparse.wgsl. One workgroup is one active 10³ brick.
// local_id 1..8 is the 8³ core and stays untouched.
// All 488 border threads cover 6 faces (384), 12 edges (96), and 8 corners (8).

@group(0) @binding(0) var page_table: texture_3d<u32>;
@group(0) @binding(1) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(2) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(3) var pool: texture_storage_3d<rgba16float, read_write>;

fn is_interior(local_id: vec3<u32>) -> bool {
  return all(local_id >= vec3<u32>(1u)) && all(local_id <= vec3<u32>(8u));
}

fn load_interior_voxel(global_voxel: vec3<i32>) -> vec4<f32> {
  let neighbor_page = global_voxel >> vec3<u32>(3u);
  let neighbor_local = vec3<u32>(global_voxel & vec3<i32>(7));
  let neighbor_id = textureLoad(page_table, neighbor_page, 0).r;
  if (neighbor_id == EMPTY_BRICK) {
    return vec4<f32>(0.0);
  }
  return textureLoad(pool, vec3<i32>(interior_texel(neighbor_id, neighbor_local)));
}

fn load_clamped_voxel(v: vec3<i32>) -> vec4<f32> {
  let clamped = clamp(v, vec3<i32>(0), vec3<i32>(VIRTUAL_SIZE - 1));
  return load_interior_voxel(clamped);
}

@compute @workgroup_size(10, 10, 10)
fn update_aprons_scalar(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  if (is_interior(local_id)) {
    return;
  }

  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = vec3<i32>(brick_coords.coord[brick_id].xyz);
  let global_voxel = page * 8 + vec3<i32>(local_id) - 1;
  let inside = all(global_voxel >= vec3<i32>(0)) && all(global_voxel < vec3<i32>(VIRTUAL_SIZE));

  var value = vec4<f32>(0.0);
  if (inside) {
    value = load_interior_voxel(global_voxel);
  } else if (
    global_voxel.y < 0 &&
    global_voxel.x >= 0 && global_voxel.x < VIRTUAL_SIZE &&
    global_voxel.z >= 0 && global_voxel.z < VIRTUAL_SIZE
  ) {
    // Solid floor: zero-gradient so trilinear sampling right on y = 0 stays smooth.
    value = load_clamped_voxel(vec3<i32>(global_voxel.x, 0, global_voxel.z));
  }
  textureStore(pool, vec3<i32>(pool_origin(brick_id) + local_id), value);
}

@compute @workgroup_size(10, 10, 10)
fn update_aprons_velocity(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  if (is_interior(local_id)) {
    return;
  }

  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = vec3<i32>(brick_coords.coord[brick_id].xyz);
  let global_voxel = page * 8 + vec3<i32>(local_id) - 1;
  let inside = all(global_voxel >= vec3<i32>(0)) && all(global_voxel < vec3<i32>(VIRTUAL_SIZE));

  var value = vec4<f32>(0.0);
  if (inside) {
    value = load_interior_voxel(global_voxel);
  } else {
    var vel = load_clamped_voxel(global_voxel).xyz;
    // Five open faces: zero-gradient outflow, clamp inward normal velocity to zero.
    if (global_voxel.x < 0) {
      vel.x = min(vel.x, 0.0);
    } else if (global_voxel.x >= VIRTUAL_SIZE) {
      vel.x = max(vel.x, 0.0);
    }
    if (global_voxel.z < 0) {
      vel.z = min(vel.z, 0.0);
    } else if (global_voxel.z >= VIRTUAL_SIZE) {
      vel.z = max(vel.z, 0.0);
    }
    if (global_voxel.y >= VIRTUAL_SIZE) {
      vel.y = max(vel.y, 0.0);
    }
    // Solid floor (y < 0): free-slip wall with zero normal velocity.
    if (global_voxel.y < 0) {
      vel.y = 0.0;
    }
    value = vec4<f32>(vel, 0.0);
  }
  textureStore(pool, vec3<i32>(pool_origin(brick_id) + local_id), value);
}

// Jacobi & gradient only read the 6 orthogonal face aprons (384 texels = 12 warps instead of 32).
@compute @workgroup_size(64, 6, 1)
fn update_aprons_pressure(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) tid: vec3<u32>,
) {
  let u = (tid.x & 7u) + 1u;
  let v = (tid.x >> 3u) + 1u;
  let face = tid.y;
  var local_id = vec3<u32>(0u, u, v);
  if (face == 1u) {
    local_id = vec3<u32>(9u, u, v);
  } else if (face == 2u) {
    local_id = vec3<u32>(u, 0u, v);
  } else if (face == 3u) {
    local_id = vec3<u32>(u, 9u, v);
  } else if (face == 4u) {
    local_id = vec3<u32>(u, v, 0u);
  } else if (face == 5u) {
    local_id = vec3<u32>(u, v, 9u);
  }

  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = vec3<i32>(brick_coords.coord[brick_id].xyz);
  let global_voxel = page * 8 + vec3<i32>(local_id) - 1;
  let inside = all(global_voxel >= vec3<i32>(0)) && all(global_voxel < vec3<i32>(VIRTUAL_SIZE));

  var value = vec4<f32>(0.0);
  if (inside) {
    // EMPTY_BRICK neighbors return 0.0 (Dirichlet ambient pressure).
    value = load_interior_voxel(global_voxel);
  } else if (
    global_voxel.y < 0 &&
    global_voxel.x >= 0 && global_voxel.x < VIRTUAL_SIZE &&
    global_voxel.z >= 0 && global_voxel.z < VIRTUAL_SIZE
  ) {
    // Solid floor external lookup: Neumann dp/dy = 0 copies y = 0 pressure.
    value = load_clamped_voxel(vec3<i32>(global_voxel.x, 0, global_voxel.z));
  }
  // All 5 open external faces remain Dirichlet ambient p = 0.0.
  textureStore(pool, vec3<i32>(pool_origin(brick_id) + local_id), value);
}
