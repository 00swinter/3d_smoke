// Appended to sparse.wgsl. Indirect pressure-gradient subtraction over active bricks.

@group(0) @binding(0) var<storage, read> active_bricks: ActiveBricks;
@group(0) @binding(1) var<storage, read> brick_coords: BrickCoords;
@group(0) @binding(2) var velocity_in: texture_3d<f32>;
@group(0) @binding(3) var pressure_in: texture_3d<f32>;
@group(0) @binding(4) var velocity_out: texture_storage_3d<rgba16float, write>;

const MAX_PROJ_SPEED: f32 = 14.0;

@compute @workgroup_size(8, 8, 8)
fn subtract(
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
  @builtin(local_invocation_id) local_pos: vec3<u32>,
) {
  let brick_id = active_bricks.ids[workgroup_id.x];
  let page = brick_coords.coord[brick_id].xyz;
  let global_voxel = page * 8u + local_pos;
  let texel = vec3<i32>(interior_texel(brick_id, local_pos));

  let grad = vec3<f32>(
    textureLoad(pressure_in, texel + vec3<i32>(1, 0, 0), 0).x - textureLoad(pressure_in, texel - vec3<i32>(1, 0, 0), 0).x,
    textureLoad(pressure_in, texel + vec3<i32>(0, 1, 0), 0).x - textureLoad(pressure_in, texel - vec3<i32>(0, 1, 0), 0).x,
    textureLoad(pressure_in, texel + vec3<i32>(0, 0, 1), 0).x - textureLoad(pressure_in, texel - vec3<i32>(0, 0, 1), 0).x,
  );

  var vel = textureLoad(velocity_in, texel, 0).xyz - 0.5 * grad;
  if (global_voxel.y == 0u) {
    vel.y = 0.0;
  }

  let speed = length(vel);
  if (speed > MAX_PROJ_SPEED) {
    vel *= MAX_PROJ_SPEED / speed;
  }
  textureStore(velocity_out, texel, vec4<f32>(vel, 0.0));
}
