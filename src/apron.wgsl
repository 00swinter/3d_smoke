// Appended to sparse.wgsl. One workgroup is one active 10³ brick.
// local_id 1..8 is the core and stays untouched. The other threads are the apron.

@group(0) @binding(0) var page_table: texture_3d<u32>;
@group(0) @binding(1) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(2) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(3) var pool: texture_storage_3d<rgba16float, read_write>;

@compute @workgroup_size(10, 10, 10)
fn update_aprons(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  if (all(local_id >= vec3<u32>(1u)) && all(local_id <= vec3<u32>(8u))) {
    return;
  }

  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = vec3<i32>(brick_coords.coord[brick_id].xyz);
  // local 0 sits one voxel outside the core, local 9 sits one voxel past it.
  let global_voxel = page * 8 + vec3<i32>(local_id) - 1;
  let neighbor_page = global_voxel >> vec3<u32>(3u);
  let neighbor_local = vec3<u32>(global_voxel & vec3<i32>(7));

  var value = vec4<f32>(0.0);
  let inside = all(neighbor_page >= vec3<i32>(0)) && all(neighbor_page < vec3<i32>(PAGE_RESOLUTION));
  if (inside) {
    let neighbor_id = textureLoad(page_table, neighbor_page, 0).r;
    if (neighbor_id != EMPTY_BRICK) {
      let src = vec3<i32>(pool_origin(neighbor_id) + neighbor_local + vec3<u32>(1u));
      value = textureLoad(pool, src);
    }
  }
  textureStore(pool, vec3<i32>(pool_origin(brick_id) + local_id), value);
}
