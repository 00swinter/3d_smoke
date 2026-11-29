// Appended to sparse.wgsl. Indirect CFD open-air outflow (5 open faces) and solid slip floor (y == 0).

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var velocity_in: texture_3d<f32>;
@group(0) @binding(3) var velocity_out: texture_storage_3d<rgba16float, write>;

// Floor (y == 0): solid slip wall (vel.y = 0.0).
// Open faces (Left, Right, Back, Front, Top): one-way zero-gradient outflow with inward normal clamped to 0.
@compute @workgroup_size(8, 8, 8)
fn boundary(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let c = vec3<i32>(page * 8u + local_pos);
  let max_i = VIRTUAL_SIZE - 1;

  // Interior neighbor on boundary axes always lies inside the same 8³ brick (0->1, 7->6).
  var src_local = local_pos;
  if (c.x == 0) {
    src_local.x = 1u;
  } else if (c.x == max_i) {
    src_local.x = 6u;
  }
  if (c.z == 0) {
    src_local.z = 1u;
  } else if (c.z == max_i) {
    src_local.z = 6u;
  }
  if (c.y == max_i) {
    src_local.y = 6u;
  }

  let src_texel = vec3<i32>(interior_texel(brick_id, src_local));
  var vel = textureLoad(velocity_in, src_texel, 0).xyz;

  if (c.x == 0) {
    vel.x = min(vel.x, 0.0);
  } else if (c.x == max_i) {
    vel.x = max(vel.x, 0.0);
  }
  if (c.z == 0) {
    vel.z = min(vel.z, 0.0);
  } else if (c.z == max_i) {
    vel.z = max(vel.z, 0.0);
  }
  if (c.y == max_i) {
    vel.y = max(vel.y, 0.0);
  }
  if (c.y == 0) {
    vel.y = 0.0;
  }

  let dst_texel = vec3<i32>(interior_texel(brick_id, local_pos));
  textureStore(velocity_out, dst_texel, vec4<f32>(vel, 0.0));
}
